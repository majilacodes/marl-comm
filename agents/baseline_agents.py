"""Trivial-trigger baselines: no-communication and always-communication.

These exist purely as endpoints for the comparison experiment — they
bound the trade-off space that the reactive and predictive rules sit
inside. ``NoCommAgent`` shows what happens with zero communication cost
but no early warning (an upper bound on collisions, lower bound on comm
volume). ``AlwaysCommAgent`` shows the reverse (a lower bound on
collisions attributable to missed warnings, upper bound on comm volume).
Movement is identical to every other agent variant in this project.
"""

import numpy as np

from agents.heuristics import greedy_action_toward_goal, qtable_action_toward_goal


class NoCommAgent:
    """Moves toward its goal but never communicates."""

    def __init__(self, agent_id, goal, randomness=0.1, seed=None, q_table=None):
        self.agent_id = agent_id
        self.goal = tuple(goal)
        self.randomness = randomness
        self.rng = np.random.default_rng(seed)
        self.q_table = q_table

    def act(self, position):
        if self.q_table is not None:
            return qtable_action_toward_goal(position, self.goal, self.q_table)
        return greedy_action_toward_goal(position, self.goal, self.rng, self.randomness)

    def should_communicate(self, *args, **kwargs):
        """Never communicates, regardless of any positional/keyword arguments passed."""
        return False


class AlwaysCommAgent:
    """Moves toward its goal and communicates on every single step."""

    def __init__(self, agent_id, goal, randomness=0.1, seed=None, q_table=None):
        self.agent_id = agent_id
        self.goal = tuple(goal)
        self.randomness = randomness
        self.rng = np.random.default_rng(seed)
        self.q_table = q_table

    def act(self, position):
        if self.q_table is not None:
            return qtable_action_toward_goal(position, self.goal, self.q_table)
        return greedy_action_toward_goal(position, self.goal, self.rng, self.randomness)

    def should_communicate(self, *args, **kwargs):
        """Always communicates, regardless of any positional/keyword arguments passed."""
        return True
