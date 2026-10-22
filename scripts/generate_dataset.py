import csv
import os
import traci
import sumolib

CONFIG = "simulation/traffic.sumocfg"
OUTPUT = "results/traffic_dataset.csv"

SIMULATION_END = 600
SEEDS = [42, 123, 456, 789, 1011]
TLS_ID = "J"


def main():
    os.makedirs("results", exist_ok=True)

    sumo_binary = sumolib.checkBinary("sumo")
    incoming_lanes = None
    total_rows = 0

    with open(OUTPUT, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "time_seconds",
            "seed",
            "phase",
            "north_queue",
            "south_queue",
            "east_queue",
            "west_queue",
            "total_queue",
            "vehicles_in_network",
            "average_waiting_seconds",
            "next_step_queue"
        ])

        for seed in SEEDS:
            print(f"\nCollecting data with seed {seed}...")

            traci.start([
                sumo_binary,
                "-c", CONFIG,
                "--seed", str(seed),
                "--no-step-log", "true",
                "--duration-log.disable", "true"
            ])

            try:
                lanes = traci.lane.getIDList()

                approaches = {
                    "north": [x for x in lanes if x.startswith("N_J_")],
                    "south": [x for x in lanes if x.startswith("S_J_")],
                    "east": [x for x in lanes if x.startswith("E_J_")],
                    "west": [x for x in lanes if x.startswith("W_J_")]
                }

                previous = None

                while (
                    traci.simulation.getTime() < SIMULATION_END
                    and traci.simulation.getMinExpectedNumber() > 0
                ):
                    traci.simulationStep()

                    now = traci.simulation.getTime()
                    phase = traci.trafficlight.getPhase(TLS_ID)

                    queues = {
                        direction: sum(
                            traci.lane.getLastStepHaltingNumber(lane)
                            for lane in approach_lanes
                        )
                        for direction, approach_lanes in approaches.items()
                    }

                    total_queue = sum(queues.values())
                    vehicles = traci.vehicle.getIDList()

                    avg_wait = (
                        sum(
                            traci.vehicle.getWaitingTime(v)
                            for v in vehicles
                        ) / len(vehicles)
                        if vehicles else 0
                    )

                    current = [
                        now,
                        seed,
                        phase,
                        queues["north"],
                        queues["south"],
                        queues["east"],
                        queues["west"],
                        total_queue,
                        len(vehicles),
                        round(avg_wait, 3)
                    ]

                    if previous is not None:
                        writer.writerow(previous + [total_queue])
                        total_rows += 1

                    previous = current

                if previous is not None:
                    writer.writerow(previous + [total_queue])
                    total_rows += 1

            finally:
                traci.close()

    print("\nDataset generation complete.")
    print("Rows:", total_rows)
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()
