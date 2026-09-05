"""Predictive agent: forecast-triggered communication.

This is the core novel mechanism the project investigates. ``PredictiveAgent``
moves identically to ``ReactiveAgent`` (same greedy heuristic), but its
communication rule is different in one deliberate way: instead of asking
"is another agent within comm_radius of me *right now*?", it asks "will
another agent's *forecasted* position be within comm_radius of my own
*forecasted* position a few steps from now?"

The forecaster is injected (dependency injection) rather than hard-coded,
so the exact same agent class works with ``ArimaTrajectoryForecaster`` or
``KalmanTrajectoryForecaster`` — this is what makes the forecaster-choice
ablation possible without duplicating the agent logic.

Design note on observability: the communication *decision* is the thing
being studied and costed, but computing it requires forecasting other
agents' trajectories, which in turn requires seeing their position
*history* — not just their current position filtered by comm_radius (that
would be circular: an agent could never predict a collision with someone
who is currently farther than comm_radius away, which is precisely the
scenario predictive triggering is meant to catch earlier). Experiments
using this agent therefore pass full per-agent history from the
environment directly, treating "sensing" (what an agent can observe to
make its decision) as separate from "communicating" (the costed action
being triggered) — a standard distinction in the communication-efficient
MARL literature.
"""

import numpy as np

from agents.heuristics import greedy_action_toward_goal, manhattan_distance, qtable_action_toward_goal


class PredictiveAgent:
    """A heuristic agent that moves toward its goal and communicates based on forecasted proximity.

    Attributes:
        agent_id (int): This agent's index within the environment.
        goal (tuple[int, int]): The (x, y) cell this agent is trying to reach.
        forecaster: An object exposing ``forecast(history, n_steps) ->
            list[(x, y)]`` — e.g. ``ArimaTrajectoryForecaster`` or
            ``KalmanTrajectoryForecaster``.
        comm_radius (int): Manhattan-distance threshold applied to
            *forecasted* positions.
        horizon (int): How many steps ahead to forecast before checking
            proximity.
        randomness (float): Probability of a random move instead of the
            greedy one, matching ``ReactiveAgent`` so movement dynamics are
            identical between the two and only the trigger differs.
    """

    def __init__(self, agent_id, goal, forecaster, comm_radius=2, horizon=3, randomness=0.1, seed=None,
                 q_table=None):
        """Initializes the agent.

        Args:
            agent_id: Index of this agent in the environment.
            goal: (x, y) target cell for this agent.
            forecaster: Forecaster instance implementing ``forecast``.
            comm_radius: Manhattan distance applied to forecasted positions.
            horizon: Number of steps ahead to forecast.
            randomness: Chance of a random move instead of the greedy one.
                Ignored if ``q_table`` is provided.
            seed: Optional seed for this agent's private RNG.
            q_table: Optional trained Q-table; if given, movement is
                learned rather than heuristic (see ``agents.qlearning``).
        """
        self.agent_id = agent_id
        self.goal = tuple(goal)
        self.forecaster = forecaster
        self.comm_radius = comm_radius
        self.horizon = horizon
        self.randomness = randomness
        self.rng = np.random.default_rng(seed)
        self.q_table = q_table

    def act(self, position):
        """Chooses a movement action: learned (if a Q-table was given) or greedy heuristic.

        Movement is intentionally identical between reactive and
        predictive agents (both use the same controller choice) so that
        any difference in outcomes (collisions, communication volume) can
        be attributed to the communication trigger, not to a difference in
        how agents move.

        Args:
            position: (x, y) current position of this agent.

        Returns:
            int: One of the ACTION_* constants from ``env.grid_env``.
        """
        if self.q_table is not None:
            return qtable_action_toward_goal(position, self.goal, self.q_table)
        return greedy_action_toward_goal(position, self.goal, self.rng, self.randomness)

    def should_communicate(self, own_history, other_histories):
        """Predictive communication rule: broadcast if forecasts converge.

        Forecasts this agent's own position ``horizon`` steps ahead, then
        does the same for every other agent using their logged history. If
        any pair of *forecasted* positions is within ``comm_radius``, this
        agent communicates now — even though the agents' *current*
        positions may still be farther apart than a reactive rule would
        require.

        Args:
            own_history: List of (x, y) tuples — this agent's position
                history so far.
            other_histories: dict mapping other agent index -> that
                agent's position history (list of (x, y) tuples), or an
                iterable of such histories.

        Returns:
            bool: True if any other agent's forecasted position is within
            ``comm_radius`` of this agent's own forecasted position.
        """
        own_forecast = self.forecaster.forecast(list(own_history), n_steps=self.horizon)[-1]

        histories = other_histories.values() if isinstance(other_histories, dict) else other_histories
        for history in histories:
            other_forecast = self.forecaster.forecast(list(history), n_steps=self.horizon)[-1]
            if manhattan_distance(own_forecast, other_forecast) <= self.comm_radius:
                return True
        return False
