
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "validation_runs"

SEEDS = [42, 123, 456, 789, 1011]
BASELINE_CONTROLLERS = ["Fixed", "Adaptive", "ML-Assisted"]


def get_run_files(controller, seed):
    if controller == "RL":
        csv_path = RESULTS / f"rl_seed_{seed}.csv"
        log_path = RESULTS / f"rl_seed_{seed}.log"
    else:
        filename = controller.lower().replace("-", "_")
        csv_path = RUNS / f"{filename}_seed_{seed}.csv"
        log_path = RUNS / f"{filename}_seed_{seed}.log"

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    if not log_path.exists():
        raise FileNotFoundError(f"Missing log: {log_path}")

    return csv_path, log_path


def read_original_waiting(log_path):
    text = log_path.read_text(encoding="utf-8", errors="replace")

    patterns = [
        r"Average accumulated waiting per vehicle-sample:\s*([0-9.]+)",
        r"Average waiting:\s*([0-9.]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))

    raise ValueError(
        f"Could not find original waiting-time summary in {log_path}"
    )


def calculate_metrics(controller, seed):
    csv_path, log_path = get_run_files(controller, seed)
    df = pd.read_csv(csv_path)

    required = {
        "time_seconds",
        "total_queued_vehicles",
        "arrived_this_step",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path.name} is missing columns: {sorted(missing)}"
        )

    if len(df) != 600:
        raise ValueError(
            f"{csv_path.name} has {len(df)} rows; expected 600."
        )

    average_queue = df["total_queued_vehicles"].mean()
    average_waiting = read_original_waiting(log_path)
    vehicles_arrived = df["arrived_this_step"].sum()

    return {
        "controller": controller,
        "seed": seed,
        "rows": len(df),
        "average_queue": average_queue,
        "average_waiting": average_waiting,
        "vehicles_arrived": vehicles_arrived,
    }


def main():
    rows = []

    for controller in BASELINE_CONTROLLERS:
        for seed in SEEDS:
            rows.append(calculate_metrics(controller, seed))

    for seed in SEEDS:
        rows.append(calculate_metrics("RL", seed))

    per_seed = pd.DataFrame(rows)

    summary = (
        per_seed.groupby("controller", as_index=False)
        .agg(
            runs=("seed", "nunique"),
            average_queue=("average_queue", "mean"),
            queue_std=("average_queue", "std"),
            average_waiting=("average_waiting", "mean"),
            waiting_std=("average_waiting", "std"),
            average_vehicles_arrived=("vehicles_arrived", "mean"),
            arrivals_std=("vehicles_arrived", "std"),
        )
        .sort_values("average_queue")
    )

    per_seed.to_csv(RESULTS / "fair_metrics_per_seed.csv", index=False)
    summary.to_csv(RESULTS / "fair_metrics_summary.csv", index=False)

    print("\n=== ORIGINAL-LOG WAITING METRICS ===")
    print(per_seed.round(3).to_string(index=False))

    print("\n=== CONTROLLER SUMMARY ===")
    print(summary.round(3).to_string(index=False))

    print("\nSaved:")
    print(RESULTS / "fair_metrics_per_seed.csv")
    print(RESULTS / "fair_metrics_summary.csv")


if __name__ == "__main__":
    main()
