"""Tests for agents.predictive_agent.PredictiveAgent."""

from agents.predictive_agent import PredictiveAgent
from forecasting.kalman_forecaster import KalmanTrajectoryForecaster
from env.grid_env import ACTION_DOWN


def _agent(comm_radius=2, horizon=3):
    return PredictiveAgent(
        agent_id=0, goal=(9, 9), forecaster=KalmanTrajectoryForecaster(),
        comm_radius=comm_radius, horizon=horizon, randomness=0.0,
    )


def test_communicates_when_forecasts_converge_while_currently_far_apart():
    """The core claim: predictive triggers earlier than current-proximity would.

    Two agents on a collision course along the x-axis, currently 8 cells
    apart (far outside comm_radius=2) but closing at 1 cell/step each.
    A reactive rule watching only current position would say "no" here;
    the predictive rule, forecasting 3 steps ahead, should say "yes".
    """
    agent = _agent(comm_radius=2, horizon=3)
    own_history = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]      # moving +x
    other_history = [(10.0, 0.0), (9.0, 0.0), (8.0, 0.0)]   # moving -x, closing in

    current_distance = abs(2.0 - 8.0)
    assert current_distance > agent.comm_radius  # confirm reactive rule would say "no" here

    assert agent.should_communicate(own_history, {1: other_history}) is True


def test_does_not_communicate_when_forecasts_stay_apart():
    agent = _agent(comm_radius=2, horizon=3)
    own_history = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]        # moving +x
    other_history = [(20.0, 20.0), (20.0, 21.0), (20.0, 22.0)]  # moving away, unrelated area

    assert agent.should_communicate(own_history, {1: other_history}) is False


def test_action_moves_toward_goal():
    agent = _agent()
    position = (5, 3)
    action = agent.act(position)
    assert action == ACTION_DOWN
