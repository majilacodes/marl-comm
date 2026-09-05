"""Movement heuristic shared by every agent variant in the comparison study.

Every agent type in this project — reactive, predictive, no-communication,
always-communication — moves identically: greedy Manhattan-distance
reduction toward its goal, with a small chance of a random move to avoid
deadlocks. Keeping that logic here as one function (rather than a shared
base class) means each agent class stays a small, independent unit whose
only real difference from the others is its communication rule — which is
exactly the thing the comparison experiment is designed to isolate.
"""

import numpy as np

from env.grid_env import ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_STAY

ALL_ACTIONS = (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_STAY)
_MOVE_ACTIONS = (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT)
_DELTAS = {
    ACTION_UP: (0, -1),
    ACTION_DOWN: (0, 1),
    ACTION_LEFT: (-1, 0),
    ACTION_RIGHT: (1, 0),
    ACTION_STAY: (0, 0),
}


def manhattan_distance(pos_a, pos_b):
    """Returns the Manhattan distance between two (x, y) positions."""
    return abs(pos_a[0] - pos_b[0]) + abs(pos_a[1] - pos_b[1])


def greedy_action_toward_goal(position, goal, rng, randomness=0.1):
    """Picks the move that most reduces Manhattan distance to the goal.

    With probability ``randomness``, a uniformly random move action is
    returned instead, to help break deadlocks where two agents would
    otherwise repeatedly block each other. If already at the goal, stays.

    Args:
        position: (x, y) current position.
        goal: (x, y) target position.
        rng: A ``numpy.random.Generator`` to draw from.
        randomness: Probability in [0, 1] of ignoring the heuristic.

    Returns:
        int: One of the ACTION_* constants from ``env.grid_env``.
    """
    position = tuple(position)
    goal = tuple(goal)
    if position == goal:
        return ACTION_STAY

    if rng.random() < randomness:
        return int(rng.choice(_MOVE_ACTIONS))

    best_action = ACTION_STAY
    best_distance = manhattan_distance(position, goal)
    for action in _MOVE_ACTIONS:
        dx, dy = _DELTAS[action]
        candidate = (position[0] + dx, position[1] + dy)
        distance = manhattan_distance(candidate, goal)
        if distance < best_distance:
            best_distance = distance
            best_action = action
    return best_action


def qtable_action_toward_goal(position, goal, q_table):
    """Picks the action with the highest learned Q-value for this (position, goal) pair.

    The Q-table is keyed on *relative* displacement to the goal
    (``goal - position``), not absolute position, so a single table
    trained once generalizes to any start/goal pair on any grid at least
    as large as the one it was trained on — see
    ``agents.qlearning.train_qtable``.

    Args:
        position: (x, y) current position.
        goal: (x, y) target position.
        q_table: dict mapping (dx, dy) -> list of Q-values, one per action
            in ``ALL_ACTIONS`` order.

    Returns:
        int: One of the ACTION_* constants. Falls back to ``ACTION_STAY``
        if the relative state was never seen during training.
    """
    position = tuple(position)
    goal = tuple(goal)
    state = (goal[0] - position[0], goal[1] - position[1])
    if state not in q_table:
        return ACTION_STAY
    q_values = q_table[state]
    best_index = max(range(len(q_values)), key=lambda i: q_values[i])
    return ALL_ACTIONS[best_index]
