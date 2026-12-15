
import os
import sys
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "rl_validation_runs"
CONTROLLER = ROOT / "scripts" / "rl_controller.py"

SEEDS = [42, 123, 456, 789, 1011]
SOURCE_CSV = RESULTS / "rl_controller_results.csv"

def main():
    RESULTS.mkdir(exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    failures = []

    print("=== RL MULTI-SEED VALIDATION ===")
    print("Seeds:", SEEDS)

    for index, seed in enumerate(SEEDS, start=1):
        print(f"\n[{index}/{len(SEEDS)}] RL | Seed {seed}")

        env = os.environ.copy()
        env["TRAFFIC_SEED"] = str(seed)

        try:
            process = subprocess.run(
                [sys.executable, str(CONTROLLER)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=900,
            )

            output = process.stdout + "\n" + process.stderr
            log_path = RUNS / f"rl_seed_{seed}.log"
            log_path.write_text(output, encoding="utf-8")
            print(output)

            if process.returncode != 0:
                raise RuntimeError(
                    f"Controller exited with code {process.returncode}. "
                    f"Check {log_path}"
                )

            if not SOURCE_CSV.exists():
                raise FileNotFoundError(
                    f"Expected output missing: {SOURCE_CSV}"
                )

            import pandas as pd
            df = pd.read_csv(SOURCE_CSV)

            if len(df) != 600:
                raise ValueError(
                    f"Seed {seed} produced {len(df)} rows, expected 600."
                )

            if int(df["time_seconds"].iloc[-1]) != 600:
                raise ValueError(
                    f"Seed {seed} did not finish at time 600."
                )

            saved_csv = RUNS / f"rl_seed_{seed}.csv"
            shutil.copy2(SOURCE_CSV, saved_csv)

            print(f"Validated 600 rows; saved: {saved_csv}")

        except Exception as error:
            failures.append((seed, str(error)))
            print(f"FAILED seed {seed}: {error}")

    print("\n=== RL VALIDATION STATUS ===")
    if failures:
        print(f"{len(failures)} run(s) failed:")
        for seed, error in failures:
            print(f"- Seed {seed}: {error}")
        print("Resolve failures before comparing controllers.")
    else:
        print("All five RL simulations completed successfully.")
        print("Seed-specific results:", RUNS)

if __name__ == "__main__":
    main()
