"""Tabular Q-learning: a genuinely learned alternative to the greedy heuristic.

Trained independently of the multi-agent environment, on the single-agent
sub-problem "reach a goal on a grid, minimizing steps." The state is the
goal's position *relative to the agent* (dx, dy) rather than absolute
position, which keeps the state space small (bounded by the grid size,
not the grid size squared per agent) and lets one trained table transfer
to any agent, any start position, and any goal — exactly the same
generalization property that lets ``ReactiveAgent``'s heuristic work for
any agent without per-agent tuning.

This exists to answer a specific methodological question raised while
building this project: does the predictive-vs-reactive communication
trigger comparison depend on agents being *scripted* (the greedy
heuristic), or does the same trade-off hold when agents are *trained*?
Tabular Q-learning is deliberately the simplest possible "real" RL method
that can answer this — see the module docstring discussion in
``experiments/run_comparison.py`` for why a full deep-MARL algorithm
(MAPPO, QMIX, etc.) was judged disproportionate for this question.
"""

import numpy as np

from agents.heuristics import ALL_ACTIONS, manhattan_distance

_DELTAS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0), 4: (0, 0)}
STEP_PENALTY = -0.1
GOAL_REWARD = 20.0


def train_qtable(grid_size=10, alpha=0.1, gamma=0.95, episodes=8000,
                  epsilon_start=1.0, epsilon_end=0.05, max_steps_per_episode=60, seed=0):
    """Trains a tabular Q-table on the single-agent goal-reaching sub-problem.

    Each episode places a fictitious agent and goal at random relative
    offset (bounded by ``grid_size``) and lets it learn, via standard
    epsilon-greedy tabular Q-learning with the same step/goal reward
    structure as ``GridEnv``, how to reach the goal in as few steps as
    possible. There are no other agents in this training loop — avoiding
    collisions is entirely the job of the communication/avoidance layer
    tested in the comparison experiments; this table only ever needs to
    answer "how do I get to my goal."

    Args:
        grid_size: Bounds the relative displacements trained on (states
            range over [-(grid_size-1), grid_size-1] on each axis).
        alpha: Q-learning step size.
        gamma: Discount factor.
        episodes: Number of training episodes.
        epsilon_start, epsilon_end: Exploration rate, linearly annealed
            over the course of training.
        max_steps_per_episode: Truncation horizon during training.
        seed: RNG seed, for reproducible training.

    Returns:
        dict: Q-table mapping (dx, dy) -> list of 5 Q-values (one per
        action in ``ALL_ACTIONS`` order).
    """
    rng = np.random.default_rng(seed)
    bound = grid_size - 1
    q_table = {}

    def get(state):
        if state not in q_table:
            q_table[state] = [0.0] * len(ALL_ACTIONS)
        return q_table[state]

    for episode in range(episodes):
        epsilon = epsilon_start + (epsilon_end - epsilon_start) * (episode / max(1, episodes - 1))
        dx = int(rng.integers(-bound, bound + 1))
        dy = int(rng.integers(-bound, bound + 1))
        state = (dx, dy)

        for _ in range(max_steps_per_episode):
            if state == (0, 0):
                break
            q_values = get(state)
            if rng.random() < epsilon:
                action_index = int(rng.integers(0, len(ALL_ACTIONS)))
            else:
                action_index = max(range(len(q_values)), key=lambda i: q_values[i])

            move_dx, move_dy = _DELTAS[action_index]
            # The goal is fixed; the agent moves, so its relative
            # displacement to the goal shrinks by exactly the move applied.
            next_state = (state[0] - move_dx, state[1] - move_dy)
            next_state = (max(-bound, min(bound, next_state[0])),
                          max(-bound, min(bound, next_state[1])))

            reward = GOAL_REWARD if next_state == (0, 0) else STEP_PENALTY

            next_q = get(next_state)
            td_target = reward + gamma * max(next_q)
            q_values[action_index] += alpha * (td_target - q_values[action_index])

            state = next_state

    return q_table


def evaluate_qtable(q_table, grid_size=10, trials=200, max_steps=60, seed=1):
    """Sanity-checks a trained table: average steps to goal from random offsets.

    Returns:
        dict: {"success_rate": float, "avg_steps": float} over ``trials``
        random (dx, dy) starting offsets.
    """
    from agents.heuristics import qtable_action_toward_goal

    rng = np.random.default_rng(seed)
    bound = grid_size - 1
    successes = 0
    steps_taken = []

    for _ in range(trials):
        position = (0, 0)
        goal = (int(rng.integers(-bound, bound + 1)), int(rng.integers(-bound, bound + 1)))
        for step in range(1, max_steps + 1):
            if position == goal:
                successes += 1
                steps_taken.append(step - 1)
                break
            action = qtable_action_toward_goal(position, goal, q_table)
            dx, dy = _DELTAS[ALL_ACTIONS.index(action)]
            position = (position[0] + dx, position[1] + dy)
        else:
            steps_taken.append(max_steps)

    return {
        "success_rate": successes / trials,
        "avg_steps": float(np.mean(steps_taken)),
    }


if __name__ == "__main__":
    print("Training tabular Q-learning agent...")
    table = train_qtable()
    stats = evaluate_qtable(table)
    print(f"Trained on {len(table)} distinct relative states.")
    print(f"Evaluation: {stats['success_rate']*100:.1f}% reached goal, "
          f"avg {stats['avg_steps']:.2f} steps (200 random trials).")
