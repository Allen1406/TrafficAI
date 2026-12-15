import csv
import os
import traci
import sumolib

CONFIG = "simulation/traffic.sumocfg"
RESULTS = "results/adaptive_results.csv"

MIN_GREEN = 15
MAX_GREEN = 60
SECONDS_PER_QUEUED_VEHICLE = 2
SIMULATION_END = 600
SEED = int(os.environ.get("TRAFFIC_SEED", 42))
TLS_ID = "J"


def get_incoming_lanes():
    return [
        lane_id for lane_id in traci.lane.getIDList()
        if lane_id.startswith(("N_J_", "S_J_", "E_J_", "W_J_"))
    ]


def get_total_queue(lanes):
    return sum(
        traci.lane.getLastStepHaltingNumber(lane)
        for lane in lanes
    )


def get_phase_queue(tls_id):
    """Measure demand on incoming lanes linked to green signals."""
    phase = traci.trafficlight.getPhase(tls_id)
    logics = traci.trafficlight.getAllProgramLogics(tls_id)
    program_id = traci.trafficlight.getProgram(tls_id)

    logic = next(p for p in logics if p.programID == program_id)
    state = logic.phases[phase].state
    links = traci.trafficlight.getControlledLinks(tls_id)

    lanes = {
        link[0]
        for index, signal in enumerate(state)
        if signal in ("G", "g")
        for link in links[index]
    }

    return sum(
        traci.lane.getLastStepHaltingNumber(lane)
        for lane in lanes
    )


def main():
    os.makedirs("results", exist_ok=True)

    sumo_binary = sumolib.checkBinary("sumo")
    traci.start([
        sumo_binary,
        "-c", CONFIG,
        "--seed", str(SEED),
        "--no-step-log", "true",
        "--duration-log.disable", "true"
    ])

    incoming_lanes = get_incoming_lanes()
    last_phase = None
    chosen_green = ""
    queue_sum = 0
    total_vehicle_samples = 0
    total_waiting_samples = 0
    total_arrived = 0

    print("\n=== ADAPTIVE TRAFFIC CONTROLLER ===")
    print(f"Random seed: {SEED}")

    try:
        with open(RESULTS, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "time_seconds",
                "phase",
                "active_approach_queue",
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
                state = traci.trafficlight.getRedYellowGreenState(TLS_ID)

                if phase != last_phase:
                    last_phase = phase

                    if any(signal in ("G", "g") for signal in state):
                        phase_queue = get_phase_queue(TLS_ID)

                        chosen_green = max(
                            MIN_GREEN,
                            min(
                                MAX_GREEN,
                                MIN_GREEN
                                + phase_queue * SECONDS_PER_QUEUED_VEHICLE
                            )
                        )

                        traci.trafficlight.setPhaseDuration(
                            TLS_ID, chosen_green
                        )

                        print(
                            f"Time {now:.0f}s | Phase {phase} | "
                            f"Active queue {phase_queue} | "
                            f"Green {chosen_green}s"
                        )

                queued = get_total_queue(incoming_lanes)
                vehicle_ids = traci.vehicle.getIDList()
                vehicle_count = len(vehicle_ids)

                # SUMO vehicle waiting time is accumulated waiting
                # since the vehicle last moved, not lifetime total delay.
                waiting = sum(
                    traci.vehicle.getWaitingTime(vehicle_id)
                    for vehicle_id in vehicle_ids
                )

                arrived = traci.simulation.getArrivedNumber()

                queue_sum += queued
                total_vehicle_samples += vehicle_count
                total_waiting_samples += waiting
                total_arrived += arrived

                writer.writerow([
                    now,
                    phase,
                    get_phase_queue(TLS_ID),
                    chosen_green,
                    vehicle_count,
                    queued,
                    round(waiting / vehicle_count, 3)
                    if vehicle_count else 0,
                    arrived
                ])

    finally:
        traci.close()

    print("\n=== ADAPTIVE SUMMARY ===")
    print("Seed:", SEED)
    print("Average queue:", round(
        queue_sum / max(1, int(min(SIMULATION_END, now))), 3
    ))
    print("Average accumulated waiting per vehicle-sample:", round(
        total_waiting_samples / max(1, total_vehicle_samples), 3
    ))
    print("Vehicles arrived:", total_arrived)
    print("Results saved to:", RESULTS)


if __name__ == "__main__":
    main()