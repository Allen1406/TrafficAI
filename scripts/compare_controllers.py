
import csv
import os
import re
import sys
import shutil
import subprocess
import statistics
from pathlib import Path

# Project configuration
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "validation_runs"

SEEDS = [42, 123, 456, 789, 1011]

CONTROLLERS = {
    "Fixed": {
        "script": "scripts/fixed_controller.py",
        "csv": "results/fixed_results.csv",
    },
    "Adaptive": {
        "script": "scripts/adaptive_controller.py",
        "csv": "results/adaptive_results.csv",
    },
    "ML-Assisted": {
        "script": "scripts/ml_controller.py",
        "csv": "results/ml_controller_results.csv",
    },
}

METRICS = {
    "average_queue": r"Average queue:\s*([0-9.]+)",
    "average_waiting": (
        r"Average accumulated waiting per vehicle-sample:\s*([0-9.]+)"
    ),
    "vehicles_arrived": r"Vehicles arrived:\s*(\d+)",
}


def extract_metrics(output):
    metrics = {}

    for name, pattern in METRICS.items():
        match = re.search(pattern, output)

        if match:
            metrics[name] = float(match.group(1))
        else:
            raise ValueError(
                f"Could not find '{name}' in controller output."
            )

    metrics["vehicles_arrived"] = int(metrics["vehicles_arrived"])
    return metrics


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    per_seed_results = []
    failures = []

    total_runs = len(SEEDS) * len(CONTROLLERS)
    run_number = 0

    print("\n=== TRAFFIC CONTROLLER VALIDATION ===")
    print("Seeds:", SEEDS)
    print("Controllers:", ", ".join(CONTROLLERS))
    print("Total simulations:", total_runs)

    for controller_name, config in CONTROLLERS.items():
        for seed in SEEDS:
            run_number += 1

            print(
                f"\n[{run_number}/{total_runs}] "
                f"{controller_name} | Seed {seed}"
            )

            env = os.environ.copy()
            env["TRAFFIC_SEED"] = str(seed)

            script_path = ROOT / config["script"]
            output_csv = ROOT / config["csv"]

            try:
                process = subprocess.run(
                    [sys.executable, str(script_path)],
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=900,
                )

                combined_output = (
                    process.stdout + "\n" + process.stderr
                )

                log_path = (
                    RUNS_DIR
                    / f"{controller_name.lower().replace('-', '_')}"
                    f"_seed_{seed}.log"
                )
                log_path.write_text(
                    combined_output,
                    encoding="utf-8",
                )

                if process.returncode != 0:
                    raise RuntimeError(
                        f"Controller exited with code "
                        f"{process.returncode}. See {log_path}"
                    )

                metrics = extract_metrics(process.stdout)

                if not output_csv.exists():
                    raise FileNotFoundError(
                        f"Expected result CSV not found: {output_csv}"
                    )

                saved_csv = (
                    RUNS_DIR
                    / f"{controller_name.lower().replace('-', '_')}"
                    f"_seed_{seed}.csv"
                )
                shutil.copy2(output_csv, saved_csv)

                result = {
                    "controller": controller_name,
                    "seed": seed,
                    **metrics,
                    "status": "success",
                }
                per_seed_results.append(result)

                print(
                    f"Average queue: {metrics['average_queue']:.3f} | "
                    f"Waiting: {metrics['average_waiting']:.3f} | "
                    f"Arrived: {metrics['vehicles_arrived']}"
                )

            except Exception as error:
                failures.append({
                    "controller": controller_name,
                    "seed": seed,
                    "error": str(error),
                })
                print("FAILED:", error)

    # Save results for individual runs.
    detail_path = RESULTS_DIR / "validation_per_seed.csv"

    detail_fields = [
        "controller",
        "seed",
        "average_queue",
        "average_waiting",
        "vehicles_arrived",
        "status",
    ]

    with open(
        detail_path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(per_seed_results)

    # Calculate mean and standard deviation across successful runs.
    summary_path = RESULTS_DIR / "validation_summary.csv"
    summary_fields = [
        "controller",
        "successful_runs",
        "average_queue_mean",
        "average_queue_std",
        "average_waiting_mean",
        "average_waiting_std",
        "vehicles_arrived_mean",
        "vehicles_arrived_std",
    ]

    summary_rows = []

    for name in CONTROLLERS:
        rows = [
            row for row in per_seed_results
            if row["controller"] == name
        ]

        if not rows:
            continue

        def mean_and_std(key):
            values = [float(row[key]) for row in rows]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            return round(mean, 3), round(std, 3)

        queue_mean, queue_std = mean_and_std("average_queue")
        waiting_mean, waiting_std = mean_and_std("average_waiting")
        arrived_mean, arrived_std = mean_and_std("vehicles_arrived")

        summary_rows.append({
            "controller": name,
            "successful_runs": len(rows),
            "average_queue_mean": queue_mean,
            "average_queue_std": queue_std,
            "average_waiting_mean": waiting_mean,
            "average_waiting_std": waiting_std,
            "vehicles_arrived_mean": arrived_mean,
            "vehicles_arrived_std": arrived_std,
        })

    with open(
        summary_path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Report final averages.
    print("\n=== MULTI-SEED SUMMARY ===")
    print(
        f"{'Controller':<15} {'Runs':>5} "
        f"{'Avg Queue':>12} {'Avg Waiting':>14} "
        f"{'Avg Arrived':>13}"
    )
    print("-" * 65)

    for row in summary_rows:
        print(
            f"{row['controller']:<15} "
            f"{row['successful_runs']:>5} "
            f"{row['average_queue_mean']:>12.3f} "
            f"{row['average_waiting_mean']:>14.3f} "
            f"{row['vehicles_arrived_mean']:>13.1f}"
        )

    print("\nPer-seed results:", detail_path)
    print("Summary:", summary_path)
    print("Individual logs and CSVs:", RUNS_DIR)

    if failures:
        print(f"\nWARNING: {len(failures)} run(s) failed.")
        for failure in failures:
            print(
                f"- {failure['controller']}, seed {failure['seed']}: "
                f"{failure['error']}"
            )
        print("Fix failed runs before making final comparisons.")
    else:
        print("\nAll simulations completed successfully.")


if __name__ == "__main__":
    main()
