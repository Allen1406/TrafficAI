import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

SEEDS = [42, 123, 456, 789, 1011]

BASELINE_FILE = RESULTS / "validation_per_seed.csv"

RL_FILES = {
    seed: RESULTS / "rl_validation_runs" / f"rl_seed_{seed}.csv"
    for seed in SEEDS
}


def load_rl_result(seed, path):
    """Convert one RL simulation's CSV and log into run-level metrics."""

    if not path.exists():
        raise FileNotFoundError(
            f"Missing RL results for seed {seed}: {path}"
        )

    df = pd.read_csv(path)

    required = {
        "time_seconds",
        "total_queued_vehicles",
        "average_accumulated_waiting_seconds",
        "arrived_this_step",
        "rl_action",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: "
            f"{sorted(missing)}"
        )

    if df.empty:
        raise ValueError(f"{path.name} is empty.")

    # Check that the simulation contains the expected 600 time steps.
    if len(df) != 600:
        raise ValueError(
            f"{path.name} contains {len(df)} rows; expected 600."
        )

    # Read the matching log file for the controller's waiting-time metric.
    log_path = path.with_suffix(".log")

    if not log_path.exists():
        raise FileNotFoundError(
            f"Missing RL log for seed {seed}: {log_path}"
        )

    log_text = log_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    waiting_match = re.search(
        r"Average accumulated waiting per vehicle-sample:\s*([0-9]+(?:\.[0-9]+)?)",
        log_text,
    )

    if not waiting_match:
        raise ValueError(
            f"Waiting-time metric not found in {log_path.name}."
        )

    # Count completed vehicles using the per-step arrival counts.
    return {
        "controller": "RL",
        "seed": seed,
        "average_queue": df["total_queued_vehicles"].mean(),
        "average_waiting": float(waiting_match.group(1)),
        "vehicles_arrived": df["arrived_this_step"].sum(),
        "status": "success",
        "decisions": df["rl_action"].isin(["KEEP", "SWITCH"]).sum(),
    }


def main():
    # Load baseline results.
    if not BASELINE_FILE.exists():
        raise FileNotFoundError(
            f"Baseline file not found: {BASELINE_FILE}"
        )

    baseline = pd.read_csv(BASELINE_FILE)

    required_baseline = {
        "controller",
        "seed",
        "average_queue",
        "average_waiting",
        "vehicles_arrived",
        "status",
    }

    missing = required_baseline - set(baseline.columns)

    if missing:
        raise ValueError(
            f"Baseline file is missing columns: {sorted(missing)}"
        )

    baseline["seed"] = pd.to_numeric(
        baseline["seed"],
        errors="raise",
    ).astype(int)

    baseline["controller"] = (
        baseline["controller"].astype(str).str.strip()
    )

    baseline["status"] = (
        baseline["status"].astype(str).str.strip().str.lower()
    )

    # Keep only the selected seeds and successful baseline runs.
    baseline = baseline[
        baseline["seed"].isin(SEEDS)
        & baseline["status"].eq("success")
    ].copy()

    baseline["decisions"] = pd.NA

    # Load all five fresh RL validation runs.
    rl_rows = [
        load_rl_result(seed, RL_FILES[seed])
        for seed in SEEDS
    ]

    rl = pd.DataFrame(rl_rows)

    # Combine baseline and RL results.
    combined = pd.concat(
        [baseline, rl],
        ignore_index=True,
        sort=False,
    )

    numeric_columns = [
        "average_queue",
        "average_waiting",
        "vehicles_arrived",
        "decisions",
    ]

    for column in numeric_columns:
        combined[column] = pd.to_numeric(
            combined[column],
            errors="coerce",
        )

    # Save per-seed results.
    per_seed_path = RESULTS / "all_controllers_per_seed.csv"

    combined.to_csv(per_seed_path, index=False)

    # Calculate average performance for each controller.
    summary = (
        combined.groupby("controller", as_index=False)
        .agg(
            runs=("seed", "nunique"),
            average_queue=("average_queue", "mean"),
            average_waiting=("average_waiting", "mean"),
            average_vehicles_arrived=("vehicles_arrived", "mean"),
            average_decisions=("decisions", "mean"),
        )
        .sort_values("average_queue")
    )

    # Save the summary.
    summary_path = RESULTS / "all_controllers_summary.csv"

    summary.to_csv(summary_path, index=False)

    # Display detailed results.
    print("\n=== ALL CONTROLLERS: PER-SEED RESULTS ===")

    print(
        combined[
            [
                "controller",
                "seed",
                "average_queue",
                "average_waiting",
                "vehicles_arrived",
                "status",
            ]
        ].sort_values(
            ["controller", "seed"]
        ).to_string(index=False)
    )

    print("\n=== CONTROLLER SUMMARY ===")
    print(summary.round(3).to_string(index=False))

    print(f"\nSaved per-seed results: {per_seed_path}")
    print(f"Saved summary:          {summary_path}")

    # Verify that every controller has five successful seed results.
    print("\n=== RUN COUNT CHECK ===")

    all_controllers = sorted(
        set(baseline["controller"].unique()) | {"RL"}
    )

    run_counts = (
        combined.groupby("controller")["seed"]
        .nunique()
        .to_dict()
    )

    all_successful = True

    for controller in all_controllers:
        count = run_counts.get(controller, 0)

        if count != len(SEEDS):
            all_successful = False
            print(
                f"WARNING: {controller} has "
                f"{count}/{len(SEEDS)} successful seed results."
            )
        else:
            print(
                f"OK: {controller} has "
                f"{count}/{len(SEEDS)} seed results."
            )

    if all_successful:
        print("\nAll controllers have five seed results.")

    print("\nComparison finished.")


if __name__ == "__main__":
    main()