"""Tests for agents.qlearning (tabular Q-learning training and lookup)."""

from agents.qlearning import train_qtable, evaluate_qtable
from agents.heuristics import qtable_action_toward_goal
from env.grid_env import ACTION_STAY


def test_training_produces_high_success_rate():
    table = train_qtable(grid_size=6, episodes=2000, seed=0)
    stats = evaluate_qtable(table, grid_size=6, trials=100, seed=1)
    assert stats["success_rate"] >= 0.9


def test_action_moves_toward_goal_after_training():
    table = train_qtable(grid_size=6, episodes=2000, seed=0)
    action = qtable_action_toward_goal((5, 3), (5, 5), table)
    from env.grid_env import ACTION_DOWN
    assert action == ACTION_DOWN


def test_returns_stay_for_unseen_state():
    empty_table = {}
    assert qtable_action_toward_goal((0, 0), (5, 5), empty_table) == ACTION_STAY
