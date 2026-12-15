import csv
import os
import traci
import sumolib

CONFIG = "simulation/traffic.sumocfg"
RESULTS = "results/fixed_results.csv"

SIMULATION_END = 600
SEED = int(os.environ.get("TRAFFIC_SEED", 42))
TLS_ID = "J"

os.makedirs("results", exist_ok=True)

sumo_binary = sumolib.checkBinary("sumo")

traci.start([
    sumo_binary,
    "-c", CONFIG,
    "--seed", str(SEED),
    "--no-step-log", "true",
    "--duration-log.disable", "true"
])

incoming_lanes = [
    lane_id for lane_id in traci.lane.getIDList()
    if lane_id.startswith(("N_J_", "S_J_", "E_J_", "W_J_"))
]

queue_sum = 0
vehicle_samples = 0
waiting_sum = 0
arrived_total = 0
time_samples = 0

print("\n=== FIXED-TIME BASELINE ===")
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

        while traci.simulation.getTime() < SIMULATION_END:

            now = traci.simulation.getTime()

            phase = traci.trafficlight.getPhase(TLS_ID)
            state = traci.trafficlight.getRedYellowGreenState(TLS_ID)

            active_lanes = set()
            links = traci.trafficlight.getControlledLinks(TLS_ID)

            for index, signal in enumerate(state):
                if signal in ("G", "g"):
                    for link_group in links[index]:
                        active_lanes.add(link_group[0])

            active_queue = sum(
                traci.lane.getLastStepHaltingNumber(lane_id)
                for lane_id in active_lanes
            )

            total_queue = sum(
                traci.lane.getLastStepHaltingNumber(lane_id)
                for lane_id in incoming_lanes
            )

            vehicle_ids = traci.vehicle.getIDList()
            vehicle_count = len(vehicle_ids)

            waiting = sum(
                traci.vehicle.getWaitingTime(vehicle_id)
                for vehicle_id in vehicle_ids
            )

            arrived = traci.simulation.getArrivedNumber()

            queue_sum += total_queue
            vehicle_samples += vehicle_count
            waiting_sum += waiting
            arrived_total += arrived
            time_samples += 1

            writer.writerow([
                now,
                phase,
                active_queue,
                "",
                vehicle_count,
                total_queue,
                round(waiting / vehicle_count, 3)
                if vehicle_count else 0,
                arrived
            ])

            traci.simulationStep()

finally:
    traci.close()

print("\n=== FIXED-TIME SUMMARY ===")
print("Seed:", SEED)
print("Average queue:", round(queue_sum / max(time_samples, 1), 3))
print(
    "Average accumulated waiting per vehicle-sample:",
    round(waiting_sum / max(vehicle_samples, 1), 3)
)
print("Vehicles arrived:", arrived_total)
print("Results saved to:", RESULTS)