import pandas as pd
import csv
import os
import joblib
import traci
import sumolib

CONFIG = "simulation/traffic.sumocfg"
MODEL_PATH = "models/traffic_queue_model.pkl"
RESULTS = "results/ml_controller_results.csv"

SIMULATION_END = 600
SEED = int(os.environ.get("TRAFFIC_SEED", 42))
TLS_ID = "J"

MIN_GREEN = 15
MAX_GREEN = 60
SECONDS_PER_PREDICTED_VEHICLE = 2


def get_incoming_lanes():
    return {
        "north": [
            lane for lane in traci.lane.getIDList()
            if lane.startswith("N_J_")
        ],
        "south": [
            lane for lane in traci.lane.getIDList()
            if lane.startswith("S_J_")
        ],
        "east": [
            lane for lane in traci.lane.getIDList()
            if lane.startswith("E_J_")
        ],
        "west": [
            lane for lane in traci.lane.getIDList()
            if lane.startswith("W_J_")
        ]
    }


def count_queue(lanes):
    return sum(
        traci.lane.getLastStepHaltingNumber(lane)
        for lane in lanes
    )


def main():
    os.makedirs("results", exist_ok=True)

    # Load the trained ML model.
    saved_model = joblib.load(MODEL_PATH)
    model = saved_model["model"]
    features = saved_model["features"]

    sumo_binary = sumolib.checkBinary("sumo")

    traci.start([
        sumo_binary,
        "-c", CONFIG,
        "--seed", str(SEED),
        "--no-step-log", "true",
        "--duration-log.disable", "true"
    ])

    try:
        approaches = get_incoming_lanes()

        last_phase = None
        chosen_green = ""
        queue_sum = 0
        waiting_sum = 0
        vehicle_samples = 0
        arrived_total = 0
        time_samples = 0

        print("\n=== ML-ASSISTED TRAFFIC CONTROLLER ===")
        print("Seed:", SEED)

        with open(
            RESULTS, "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "time_seconds",
                "phase",
                "predicted_next_queue",
                "chosen_green_seconds",
                "vehicles_in_network",
                "total_queued_vehicles",
                "average_accumulated_waiting_seconds",
                "arrived_this_step"
            ])

            while (
                traci.simulation.getTime() < SIMULATION_END
                and traci.simulation.getMinExpectedNumber() > 0
            ):
                traci.simulationStep()

                now = traci.simulation.getTime()
                phase = traci.trafficlight.getPhase(TLS_ID)

                # Calculate queues for each approach.
                queues = {
                    direction: count_queue(lanes)
                    for direction, lanes in approaches.items()
                }

                total_queue = sum(queues.values())

                vehicle_ids = traci.vehicle.getIDList()
                vehicle_count = len(vehicle_ids)

                # Calculate accumulated waiting time.
                waiting = sum(
                    traci.vehicle.getWaitingTime(vehicle_id)
                    for vehicle_id in vehicle_ids
                )

                average_waiting = (
                    waiting / vehicle_count
                    if vehicle_count else 0
                )

                # Prepare features in the same order as model training.
                row = {
                    "time_seconds": now,
                    "phase": phase,
                    "north_queue": queues["north"],
                    "south_queue": queues["south"],
                    "east_queue": queues["east"],
                    "west_queue": queues["west"],
                    "total_queue": total_queue,
                    "vehicles_in_network": vehicle_count,
                    "average_waiting_seconds": average_waiting
                }

                # Use a DataFrame with feature names to avoid warnings.
                input_data = pd.DataFrame(
                    [[row[name] for name in features]],
                    columns=features
                )

                prediction = max(
                    0,
                    float(model.predict(input_data)[0])
                )

                state = traci.trafficlight.getRedYellowGreenState(
                    TLS_ID
                )

                # Adjust green duration when a new phase begins.
                if phase != last_phase:
                    last_phase = phase

                    # Change duration only for green phases.
                    if any(signal in ("G", "g") for signal in state):
                        chosen_green = max(
                            MIN_GREEN,
                            min(
                                MAX_GREEN,
                                MIN_GREEN
                                + prediction
                                * SECONDS_PER_PREDICTED_VEHICLE
                            )
                        )

                        traci.trafficlight.setPhaseDuration(
                            TLS_ID, chosen_green
                        )

                        print(
                            f"Time {now:.0f}s | "
                            f"Phase {phase} | "
                            f"Queue {total_queue} | "
                            f"Predicted {prediction:.2f} | "
                            f"Green {chosen_green:.0f}s"
                        )

                arrived = traci.simulation.getArrivedNumber()

                # Accumulate performance metrics.
                queue_sum += total_queue
                waiting_sum += waiting
                vehicle_samples += vehicle_count
                arrived_total += arrived
                time_samples += 1

                # Save simulation data.
                writer.writerow([
                    now,
                    phase,
                    round(prediction, 3),
                    chosen_green,
                    vehicle_count,
                    total_queue,
                    round(average_waiting, 3),
                    arrived
                ])

        print("\n=== ML CONTROLLER SUMMARY ===")

        print(
            "Average queue:",
            round(queue_sum / max(time_samples, 1), 3)
        )

        print(
            "Average accumulated waiting per vehicle-sample:",
            round(waiting_sum / max(vehicle_samples, 1), 3)
        )

        print("Vehicles arrived:", arrived_total)
        print("Results saved to:", RESULTS)

    finally:
        traci.close()


if __name__ == "__main__":
    main()