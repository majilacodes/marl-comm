"""Tests for agents.baseline_agents (NoCommAgent, AlwaysCommAgent)."""

from agents.baseline_agents import NoCommAgent, AlwaysCommAgent
from env.grid_env import ACTION_DOWN


def test_no_comm_agent_never_communicates():
    agent = NoCommAgent(agent_id=0, goal=(9, 9))
    assert agent.should_communicate((0, 0), {1: (0, 1)}) is False
    assert agent.should_communicate([], []) is False


def test_always_comm_agent_always_communicates():
    agent = AlwaysCommAgent(agent_id=0, goal=(9, 9))
    assert agent.should_communicate((0, 0), {}) is True
    assert agent.should_communicate([], []) is True


def test_both_variants_move_toward_goal():
    for cls in (NoCommAgent, AlwaysCommAgent):
        agent = cls(agent_id=0, goal=(5, 5), randomness=0.0, seed=0)
        assert agent.act((5, 3)) == ACTION_DOWN
