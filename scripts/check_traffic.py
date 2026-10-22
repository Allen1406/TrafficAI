
import traci
import sumolib

SUMO_CONFIG = "simulation/traffic.sumocfg"

sumo_binary = sumolib.checkBinary("sumo")

traci.start([
    sumo_binary,
    "-c", SUMO_CONFIG,
    "--no-step-log", "true",
    "--duration-log.disable", "true"
])

print("\n=== TRAFFIC SYSTEM DIAGNOSTICS ===")
print("Traffic lights:", traci.trafficlight.getIDList())
print("Road lanes:", len(traci.lane.getIDList()))

for tls_id in traci.trafficlight.getIDList():
    print(f"\nTraffic light: {tls_id}")
    print("Current phase:", traci.trafficlight.getPhase(tls_id))
    print("Current signal:", traci.trafficlight.getRedYellowGreenState(tls_id))
    print("Available programs:", traci.trafficlight.getProgram(tls_id))

for _ in range(100):
    traci.simulationStep()

    total_vehicles = traci.vehicle.getIDCount()
    total_waiting = sum(
        traci.lane.getLastStepHaltingNumber(lane_id)
        for lane_id in traci.lane.getIDList()
    )

    if traci.simulation.getTime() % 10 == 0:
        print(
            f"Time: {traci.simulation.getTime():.0f}s | "
            f"Vehicles: {total_vehicles} | "
            f"Queued vehicles: {total_waiting}"
        )

traci.close()
print("\nPython-SUMO connection test completed!")
