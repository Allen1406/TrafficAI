
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, wilcoxon

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INPUT = RESULTS / "fair_metrics_per_seed.csv"
OUTPUT = RESULTS / "final_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

CONTROLLER_ORDER = ["Fixed", "Adaptive", "ML-Assisted", "RL"]

METRICS = {
    "average_queue": {
        "label": "Average queued vehicles",
        "filename": "average_queue.png",
        "lower_is_better": True,
    },
    "average_waiting": {
        "label": "Average accumulated waiting time (seconds)",
        "filename": "average_waiting.png",
        "lower_is_better": True,
    },
    "vehicles_arrived": {
        "label": "Vehicles arrived during the simulation",
        "filename": "vehicles_arrived.png",
        "lower_is_better": False,
    },
}


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT}")

    df = pd.read_csv(INPUT)
    df.columns = df.columns.str.strip().str.lower()

    # Accept common alternative column names.
    aliases = {
        "controller": ["controller", "algorithm"],
        "seed": ["seed", "random_seed"],
        "average_queue": ["average_queue", "avg_queue"],
        "average_waiting": [
            "average_waiting",
            "average_waiting_seconds",
            "average_accumulated_waiting_seconds",
        ],
        "vehicles_arrived": [
            "vehicles_arrived",
            "average_vehicles_arrived",
            "arrived",
        ],
    }

    rename = {}
    for canonical, options in aliases.items():
        for option in options:
            if option in df.columns:
                rename[option] = canonical
                break

    df = df.rename(columns=rename)

    required = ["controller", "seed", *METRICS.keys()]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Columns found: {df.columns.tolist()}"
        )

    df["controller"] = df["controller"].astype(str).str.strip()
    df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)

    for metric in METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="raise")

    df = df[df["controller"].isin(CONTROLLER_ORDER)].copy()

    # A seed must have at most one result per controller.
    duplicates = df.duplicated(["controller", "seed"], keep=False)
    if duplicates.any():
        raise ValueError(
            "Duplicate controller/seed rows found:\n"
            + df.loc[duplicates, ["controller", "seed"]].to_string(index=False)
        )

    # Keep only seeds available for all four controllers.
    seed_sets = [
        set(df.loc[df["controller"] == c, "seed"])
        for c in CONTROLLER_ORDER
    ]
    common_seeds = sorted(set.intersection(*seed_sets))

    if len(common_seeds) < 2:
        raise ValueError(
            "At least two common seeds across all four controllers are required."
        )

    data = df[df["seed"].isin(common_seeds)].copy()
    data.to_csv(OUTPUT / "analysis_input_per_seed.csv", index=False)

    print(f"Input: {INPUT}")
    print(f"Common seeds ({len(common_seeds)}): {common_seeds}")
    print(f"Runs included: {len(data)}")

    # -----------------------------------------------------
    # Descriptive statistics
    # -----------------------------------------------------
    summary_rows = []

    for controller in CONTROLLER_ORDER:
        part = data[data["controller"] == controller]
        row = {
            "controller": controller,
            "runs": len(part),
            "seeds": ", ".join(map(str, sorted(part["seed"].tolist()))),
        }

        for metric in METRICS:
            row[f"{metric}_mean"] = part[metric].mean()
            row[f"{metric}_std"] = part[metric].std(ddof=1)

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "descriptive_summary.csv", index=False)

    print("\nDESCRIPTIVE SUMMARY")
    print(summary.round(3).to_string(index=False))

    # -----------------------------------------------------
    # Graphs: mean and standard deviation across seeds
    # -----------------------------------------------------
    for metric, info in METRICS.items():
        means = []
        stds = []

        for controller in CONTROLLER_ORDER:
            values = data.loc[
                data["controller"] == controller, metric
            ]
            means.append(values.mean())
            stds.append(values.std(ddof=1))

        fig, ax = plt.subplots(figsize=(9, 5.5))
        bars = ax.bar(
            CONTROLLER_ORDER,
            means,
            yerr=stds,
            capsize=5,
        )

        ax.set_title(info["label"] + "\nMean across common seeds")
        ax.set_ylabel(info["label"])
        ax.set_xlabel("Controller")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

        for bar, mean in zip(bars, means):
            ax.annotate(
                f"{mean:.2f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

        fig.tight_layout()
        fig.savefig(OUTPUT / info["filename"], dpi=200)
        plt.close(fig)

    # -----------------------------------------------------
    # Paired comparisons: RL against each baseline
    # Pair observations by identical seed.
    # -----------------------------------------------------
    test_rows = []

    for baseline in ["Fixed", "Adaptive", "ML-Assisted"]:
        for metric, info in METRICS.items():
            paired = data.pivot(
                index="seed",
                columns="controller",
                values=metric,
            ).dropna(subset=["RL", baseline])

            rl_values = paired["RL"].to_numpy()
            base_values = paired[baseline].to_numpy()

            # Positive improvement means RL is better.
            if info["lower_is_better"]:
                differences = base_values - rl_values
            else:
                differences = rl_values - base_values

            improvement = float(np.mean(differences))
            baseline_mean = float(np.mean(base_values))
            rl_mean = float(np.mean(rl_values))
            percent = (
                100 * improvement / abs(baseline_mean)
                if baseline_mean != 0
                else np.nan
            )

            if len(differences) >= 2:
                t_result = ttest_rel(rl_values, base_values)
                t_stat = float(t_result.statistic)
                t_p = float(t_result.pvalue)
            else:
                t_stat = np.nan
                t_p = np.nan

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    w_result = wilcoxon(
                        differences,
                        alternative="two-sided",
                        method="exact",
                    )
                w_stat = float(w_result.statistic)
                w_p = float(w_result.pvalue)
            except (ValueError, ZeroDivisionError):
                w_stat = np.nan
                w_p = np.nan

            test_rows.append({
                "comparison": f"RL vs {baseline}",
                "metric": metric,
                "paired_seeds": len(differences),
                "baseline_mean": baseline_mean,
                "rl_mean": rl_mean,
                "mean_improvement_favoring_rl": improvement,
                "improvement_percent": percent,
                "mean_paired_difference_sd": (
                    float(np.std(differences, ddof=1))
                    if len(differences) > 1 else np.nan
                ),
                "paired_t_statistic": t_stat,
                "paired_t_p_value": t_p,
                "wilcoxon_statistic": w_stat,
                "wilcoxon_p_value": w_p,
            })

    tests = pd.DataFrame(test_rows)
    tests.to_csv(OUTPUT / "paired_tests.csv", index=False)

    print("\nPAIRED COMPARISONS")
    print(tests.round(4).to_string(index=False))

    # -----------------------------------------------------
    # Reproducibility notes
    # -----------------------------------------------------
    notes = [
        "Final traffic-controller analysis",
        f"Input file: {INPUT}",
        f"Common seeds: {common_seeds}",
        f"Number of common seeds: {len(common_seeds)}",
        "Error bars show sample standard deviation across seeds.",
        "Paired tests compare controllers using matching random-seed values.",
        "Positive mean improvement favors RL for every listed metric.",
        "The paired t-test assumes normally distributed paired differences.",
        "With few seeds, both tests have limited statistical power.",
        "Three metrics and three RL comparisons create multiple-testing concerns.",
        "No test establishes RL convergence or universal superiority.",
    ]

    (OUTPUT / "analysis_notes.txt").write_text(
        "\n".join(notes) + "\n",
        encoding="utf-8",
    )

    print(f"\nAnalysis complete. Outputs saved to: {OUTPUT}")
    print("Files: descriptive_summary.csv, paired_tests.csv,")
    print("       average_queue.png, average_waiting.png,")
    print("       vehicles_arrived.png, analysis_input_per_seed.csv,")
    print("       analysis_notes.txt")


if __name__ == "__main__":
    main()
