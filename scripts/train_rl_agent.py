import os
import random
import pickle

import sumolib
import traci


CONFIG = "simulation/traffic.sumocfg"
MODEL_PATH = "models/rl_q_table.pkl"

TLS_ID = "J"
SIMULATION_END = 600

TRAINING_SEEDS = [
    42, 123, 456, 789, 1011,
    202, 303, 404, 505, 606,
    707, 808, 909, 111, 222,
    333, 444, 555, 666, 777,
    888, 999, 121, 232, 343
]

ALPHA = 0.15
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.95

MIN_GREEN = 15
DECISION_INTERVAL = 5
YELLOW_DURATION = 3

YELLOW_PHASES = {1, 3}
GREEN_PHASES = {0, 2}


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


def choose_action(q_table, state, epsilon):
    # Action 0: keep the current direction green.
    # Action 1: switch through the configured yellow phase.
    if random.random() < epsilon:
        return random.choice([0, 1])

    values = q_table.get(state, [0.0, 0.0])

    if values[0] == values[1]:
        return random.choice([0, 1])

    return 0 if values[0] > values[1] else 1


def advance_simulation(seconds):
    for _ in range(seconds):
        if (
            traci.simulation.getTime() >= SIMULATION_END
            or traci.simulation.getMinExpectedNumber() <= 0
        ):
            break

        traci.simulationStep()


def wait_for_next_green(previous_phase):
    # Wait until the yellow transition finishes and the
    # opposite green phase becomes active.
    for _ in range(YELLOW_DURATION + 5):
        if (
            traci.simulation.getTime() >= SIMULATION_END
            or traci.simulation.getMinExpectedNumber() <= 0
        ):
            break

        traci.simulationStep()

        phase = traci.trafficlight.getPhase(TLS_ID)

        if phase in GREEN_PHASES and phase != previous_phase:
            return traci.simulation.getTime()

    return traci.simulation.getTime()


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    sumo_binary = sumolib.checkBinary("sumo")

    q_table = {}
    epsilon = EPSILON_START

    print("=== Q-LEARNING TRAINING ===")
    print("Episodes:", len(TRAINING_SEEDS))

    for episode, seed in enumerate(TRAINING_SEEDS, start=1):
        random.seed(seed + episode)

        traci.start([
            sumo_binary,
            "-c", CONFIG,
            "--seed", str(seed),
            "--no-step-log", "true",
            "--duration-log.disable", "true",
        ])

        episode_reward = 0.0
        decision_count = 0
        current_green_phase = None
        green_started_at = 0
        next_decision_time = 0

        try:
            lanes = get_incoming_lanes()

            while (
                traci.simulation.getTime() < SIMULATION_END
                and traci.simulation.getMinExpectedNumber() > 0
            ):
                traci.simulationStep()

                now = traci.simulation.getTime()
                phase = traci.trafficlight.getPhase(TLS_ID)

                if phase not in GREEN_PHASES:
                    continue

                # Reset the green timer when the direction changes.
                if phase != current_green_phase:
                    current_green_phase = phase
                    green_started_at = now
                    next_decision_time = max(
                        next_decision_time,
                        green_started_at + MIN_GREEN
                    )

                if now < green_started_at + MIN_GREEN:
                    continue

                if now < next_decision_time:
                    continue

                queues = get_queues(lanes)
                state = get_state(queues, phase)
                current_cost = sum(queues.values())

                action = choose_action(q_table, state, epsilon)

                if action == 0:
                    # IMPORTANT:
                    # Keep green alive while making another decision
                    # in five seconds. Do not set the phase duration
                    # to only five seconds.
                    traci.trafficlight.setPhaseDuration(
                        TLS_ID, MIN_GREEN
                    )

                    advance_simulation(DECISION_INTERVAL)

                    next_decision_time = (
                        traci.simulation.getTime()
                        + DECISION_INTERVAL
                    )

                else:
                    # Switch only through the proper yellow phase.
                    yellow_phase = 1 if phase == 0 else 3

                    traci.trafficlight.setPhase(
                        TLS_ID, yellow_phase
                    )

                    new_green_start = wait_for_next_green(phase)

                    # Give the next direction a minimum green period
                    # before sampling the next state.
                    advance_simulation(MIN_GREEN)

                    next_phase = traci.trafficlight.getPhase(TLS_ID)

                    if next_phase in GREEN_PHASES:
                        current_green_phase = next_phase
                        green_started_at = new_green_start
                    else:
                        current_green_phase = None

                    next_decision_time = (
                        traci.simulation.getTime()
                    )

                new_queues = get_queues(lanes)
                new_phase = traci.trafficlight.getPhase(TLS_ID)

                # If sampling lands during yellow, use the intended
                # next direction as the state direction.
                if new_phase in YELLOW_PHASES:
                    next_direction_phase = (
                        2 if new_phase == 1 else 0
                    )
                elif new_phase in GREEN_PHASES:
                    next_direction_phase = new_phase
                else:
                    next_direction_phase = phase

                next_state = get_state(
                    new_queues, next_direction_phase
                )

                next_cost = sum(new_queues.values())

                # Reward queue reductions and penalize remaining queues.
                reward = (
                    current_cost - next_cost
                    - 0.05 * next_cost
                )

                old_values = q_table.setdefault(
                    state, [0.0, 0.0]
                )
                next_values = q_table.get(
                    next_state, [0.0, 0.0]
                )

                old_values[action] += ALPHA * (
                    reward
                    + GAMMA * max(next_values)
                    - old_values[action]
                )

                episode_reward += reward
                decision_count += 1

        finally:
            traci.close()

        epsilon = max(
            EPSILON_MIN,
            epsilon * EPSILON_DECAY
        )

        print(
            f"Episode {episode}/{len(TRAINING_SEEDS)} | "
            f"Seed {seed} | "
            f"Reward {episode_reward:.2f} | "
            f"Decisions {decision_count} | "
            f"Epsilon {epsilon:.3f}"
        )

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(q_table, file)

    print("\nTraining completed.")
    print("Learned states:", len(q_table))
    print("Saved Q-table to:", MODEL_PATH)


if __name__ == "__main__":
    main()