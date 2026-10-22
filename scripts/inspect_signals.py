import traci
import sumolib

sumo_binary = sumolib.checkBinary("sumo")

traci.start([
    sumo_binary,
    "-c", "simulation/traffic.sumocfg",
    "--no-step-log", "true",
    "--duration-log.disable", "true"
])

tls_id = "J"

print("\n=== TRAFFIC SIGNAL PHASE INSPECTION ===")

programs = traci.trafficlight.getAllProgramLogics(tls_id)

for program in programs:
    print(f"\nProgram ID: {program.programID}")

    for index, phase in enumerate(program.phases):
        print(
            f"Phase {index}: "
            f"Duration={phase.duration}s | "
            f"Signals={phase.state}"
        )

print("\n=== CONTROLLED CONNECTIONS ===")

connections = traci.trafficlight.getControlledLinks(tls_id)

for index, link_group in enumerate(connections):
    print(f"Signal index {index}: {link_group}")

traci.close()