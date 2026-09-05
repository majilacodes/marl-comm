"""Reactive baseline agent for the predictive-communication MARL project.

``ReactiveAgent`` is deliberately simple: it is a heuristic (non-learned)
controller that moves greedily toward its goal and decides whether to
communicate purely from *current* proximity to other agents. It exists to
(a) generate realistic multi-agent trajectories and communication events for
the baseline experiment, and (b) serve as the point of comparison for the
predictive (ARIMA-forecast-based) communication trigger built in a later
phase. The agent is intentionally decoupled from ``GridEnv`` — it only reads
observation dicts and returns actions/decisions — so that a
``PredictiveAgent`` can later be swapped in without changing the environment.
"""

import numpy as np

from agents.heuristics import greedy_action_toward_goal, manhattan_distance, qtable_action_toward_goal


class ReactiveAgent:
    """A heuristic agent that moves toward its goal and reacts to nearby agents.

    Attributes:
        agent_id (int): This agent's index within the environment.
        goal (tuple[int, int]): The (x, y) cell this agent is trying to reach.
        comm_radius (int): Manhattan-distance threshold used by the reactive
            communication rule.
        randomness (float): Probability in [0, 1] of taking a random valid
            move instead of the greedy move, used to avoid deadlocks where
            two agents repeatedly block each other.
        q_table: Optional trained Q-table (see ``agents.qlearning``). When
            provided, movement uses this learned policy instead of the
            greedy heuristic — used to check whether the communication
            trigger comparison holds under a trained, not scripted,
            controller.
    """

    def __init__(self, agent_id, goal, comm_radius=2, randomness=0.1, seed=None, q_table=None):
        """Initializes the agent.

        Args:
            agent_id: Index of this agent in the environment.
            goal: (x, y) target cell for this agent.
            comm_radius: Manhattan distance within which the reactive rule
                triggers communication.
            randomness: Chance of ignoring the greedy heuristic and picking
                a random move instead, to reduce the odds of two agents
                getting stuck oscillating against each other. Ignored if
                ``q_table`` is provided.
            seed: Optional seed for this agent's private RNG.
            q_table: Optional trained Q-table; if given, movement is
                learned rather than heuristic (see ``agents.qlearning``).
        """
        self.agent_id = agent_id
        self.goal = tuple(goal)
        self.comm_radius = comm_radius
        self.randomness = randomness
        self.rng = np.random.default_rng(seed)
        self.q_table = q_table

    def act(self, position):
        """Chooses a movement action: learned (if a Q-table was given) or greedy heuristic.

        Args:
            position: (x, y) current position of this agent.

        Returns:
            int: One of the ACTION_* constants from ``env.grid_env``.
        """
        if self.q_table is not None:
            return qtable_action_toward_goal(position, self.goal, self.q_table)
        return greedy_action_toward_goal(position, self.goal, self.rng, self.randomness)

    def should_communicate(self, own_position, other_positions):
        """Reactive communication rule: broadcast if anyone is currently within range.

        This computes proximity itself (rather than trusting a pre-filtered
        list) so the rule is self-contained, independently testable, and a
        direct point of comparison for the predictive rule, which has the
        same signature but checks *forecasted* positions instead (see
        ``agents.predictive_agent.PredictiveAgent``).

        Args:
            own_position: (x, y) current position of this agent.
            other_positions: dict or iterable of other agents' (x, y)
                current positions (unfiltered — may include agents far away).

        Returns:
            bool: True if any other agent is within ``comm_radius`` (Manhattan
            distance) of this agent right now.
        """
        positions = other_positions.values() if isinstance(other_positions, dict) else other_positions
        own_position = tuple(own_position)
        for pos in positions:
            if manhattan_distance(own_position, tuple(pos)) <= self.comm_radius:
                return True
        return False
