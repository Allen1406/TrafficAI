
import os
import csv
import pickle

import sumolib
import traci


CONFIG = "simulation/traffic.sumocfg"
MODEL_PATH = "models/rl_q_table.pkl"
RESULTS = "results/rl_controller_results.csv"

TLS_ID = "J"
SIMULATION_END = 600
SEED = int(os.environ.get("TRAFFIC_SEED") or 42)

MIN_GREEN = 15
DECISION_INTERVAL = 5
GREEN_PHASES = {0, 2}
YELLOW_PHASES = {1, 3}


def get_incoming_lanes():
    lane_ids = traci.lane.getIDList()

    return {
        "north": [x for x in lane_ids if x.startswith("N_J_")],
        "south": [x for x in lane_ids if x.startswith("S_J_")],
        "east": [x for x in lane_ids if x.startswith("E_J_")],
        "west": [x for x in lane_ids if x.startswith("W_J_")],
    }


def get_queues(lanes):
    return {
        direction: sum(
            traci.lane.getLastStepHaltingNumber(lane)
            for lane in direction_lanes
        )
        for direction, direction_lanes in lanes.items()
    }


def queue_bin(value):
    if value <= 2:
        return 0
    if value <= 5:
        return 1
    if value <= 10:
        return 2
    if value <= 20:
        return 3
    return 4


def get_state(queues, phase):
    ns_queue = queues["north"] + queues["south"]
    ew_queue = queues["east"] + queues["west"]

    direction = 0 if phase == 0 else 1

    return (
        queue_bin(ns_queue),
        queue_bin(ew_queue),
        direction,
    )


def main():
    os.makedirs("results", exist_ok=True)

    with open(MODEL_PATH, "rb") as file:
        q_table = pickle.load(file)

    sumo_binary = sumolib.checkBinary("sumo")

    traci.start([
        sumo_binary,
        "-c", CONFIG,
        "--seed", str(SEED),
        "--no-step-log", "true",
        "--duration-log.disable", "true",
    ])

    queue_sum = 0
    waiting_sum = 0
    vehicle_samples = 0
    arrived_total = 0
    time_samples = 0
    decision_count = 0

    current_green_phase = None
    green_started_at = 0
    next_decision_time = 0

    print("\n=== REINFORCEMENT LEARNING CONTROLLER ===")
    print("Seed:", SEED)
    print("Minimum green:", MIN_GREEN, "seconds")
    print("Decision interval:", DECISION_INTERVAL, "seconds")

    try:
        lanes = get_incoming_lanes()

        with open(
            RESULTS, "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)

            writer.writerow([
                "time_seconds",
                "phase",
                "ns_queue",
                "ew_queue",
                "total_queued_vehicles",
                "vehicles_in_network",
                "average_accumulated_waiting_seconds",
                "rl_action",
                "arrived_this_step",
            ])

            while (
                traci.simulation.getTime() < SIMULATION_END
                and traci.simulation.getMinExpectedNumber() > 0
            ):
                traci.simulationStep()

                now = traci.simulation.getTime()
                phase = traci.trafficlight.getPhase(TLS_ID)

                queues = get_queues(lanes)
                ns_queue = queues["north"] + queues["south"]
                ew_queue = queues["east"] + queues["west"]
                total_queue = ns_queue + ew_queue

                vehicle_ids = traci.vehicle.getIDList()
                vehicle_count = len(vehicle_ids)

                waiting = sum(
                    traci.vehicle.getWaitingTime(vehicle_id)
                    for vehicle_id in vehicle_ids
                )

                average_waiting = (
                    waiting / vehicle_count
                    if vehicle_count else 0
                )

                action_text = "WAIT"

                if phase in GREEN_PHASES:
                    # Start a fresh minimum-green timer whenever
                    # a different green phase becomes active.
                    if phase != current_green_phase:
                        current_green_phase = phase
                        green_started_at = now
                        next_decision_time = (
                            green_started_at + MIN_GREEN
                        )

                    green_elapsed = now - green_started_at

                    if (
                        green_elapsed >= MIN_GREEN
                        and now >= next_decision_time
                    ):
                        state = get_state(queues, phase)
                        values = q_table.get(state, [0.0, 0.0])

                        # Deterministic greedy evaluation:
                        # 0 = KEEP, 1 = SWITCH.
                        action = (
                            0 if values[0] >= values[1] else 1
                        )

                        if action == 0:
                            # Keep the current green alive.
                            traci.trafficlight.setPhaseDuration(
                                TLS_ID, MIN_GREEN
                            )

                            next_decision_time = (
                                now + DECISION_INTERVAL
                            )
                            action_text = "KEEP"

                        else:
                            # Enter the correct yellow phase.
                            yellow_phase = 1 if phase == 0 else 3
                            traci.trafficlight.setPhase(
                                TLS_ID, yellow_phase
                            )

                            # The next loop iteration observes yellow.
                            # The opposite green timer starts when
                            # that green phase actually becomes active.
                            current_green_phase = None
                            action_text = "SWITCH"

                        decision_count += 1

                        print(
                            f"Time {now:.0f}s | "
                            f"NS queue {ns_queue} | "
                            f"EW queue {ew_queue} | "
                            f"Action {action_text}"
                        )

                arrived = traci.simulation.getArrivedNumber()

                queue_sum += total_queue
                waiting_sum += waiting
                vehicle_samples += vehicle_count
                arrived_total += arrived
                time_samples += 1

                writer.writerow([
                    now,
                    phase,
                    ns_queue,
                    ew_queue,
                    total_queue,
                    vehicle_count,
                    round(average_waiting, 3),
                    action_text,
                    arrived,
                ])

        print("\n=== RL CONTROLLER SUMMARY ===")
        print(
            "Average queue:",
            round(queue_sum / max(time_samples, 1), 3)
        )
        print(
            "Average accumulated waiting per vehicle-sample:",
            round(waiting_sum / max(vehicle_samples, 1), 3)
        )
        print("Vehicles arrived:", arrived_total)
        print("Decisions made:", decision_count)
        print("Results saved to:", RESULTS)

    finally:
        traci.close()


if __name__ == "__main__":
    main()
