"""Multi-condition comparison: does forecasting *when* to communicate help?

This is the experiment that actually tests the project's hypothesis. It
runs five conditions, using matched seeds so environment layout (agent and
goal placement) and each agent's movement-randomness draws are identical
across conditions for a given trial — the only thing that differs between
conditions is the communication/avoidance trigger:

    no_comm             never communicates, never evades — upper bound on
                         collisions, lower bound on communication.
    always_comm         always communicates (max cost); evades using the
                         same *current*-proximity rule as ``reactive`` —
                         isolates communication cost from avoidance
                         effectiveness, since its avoidance timing is
                         identical to ``reactive``.
    reactive            communicates and evades on *current* proximity.
    predictive_kalman   communicates and evades on *forecasted* proximity,
                         forecast via a constant-velocity Kalman filter.
    predictive_arima    communicates and evades on *forecasted* proximity,
                         forecast via per-coordinate ARIMA(1,1,0).

Communication is given a causal effect on outcomes here: whenever an
agent's trigger fires, that agent yields — holds its position for the
step instead of proceeding with its greedy move — rather than being a
purely descriptive count as in ``run_baseline.py``. Without this, no
comparison of collision outcomes between conditions would be meaningful,
since movement would be identical regardless of whether anyone
"communicated."
"""

import argparse
import json
import os

import numpy as np
from scipy import stats

from env.grid_env import GridEnv, ACTION_STAY, ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT
from agents.heuristics import manhattan_distance

_ALL_MOVES = (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT)
_DELTAS = {
    ACTION_UP: (0, -1), ACTION_DOWN: (0, 1), ACTION_LEFT: (-1, 0), ACTION_RIGHT: (1, 0), ACTION_STAY: (0, 0),
}
from agents.reactive_agent import ReactiveAgent
from agents.predictive_agent import PredictiveAgent
from agents.baseline_agents import NoCommAgent, AlwaysCommAgent
from forecasting.kalman_forecaster import KalmanTrajectoryForecaster
from forecasting.arima_forecaster import ArimaTrajectoryForecaster

CONDITIONS = ["no_comm", "always_comm", "reactive", "predictive_kalman", "predictive_arima"]
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _make_agents(condition, goals, comm_radius, horizon, movement_seed_base, q_table=None):
    """Builds one agent per goal, with per-agent RNG seeds fixed across conditions.

    Fixing each agent's movement RNG seed as a deterministic function of
    the trial seed and agent index (independent of which condition is
    being run) means every condition sees the exact same sequence of
    random-move draws — so any difference in outcomes is attributable to
    the communication/avoidance trigger, not to incidental differences in
    movement randomness. This only matters when ``q_table`` is None (the
    heuristic controller); the Q-learning controller is deterministic
    (greedy w.r.t. the trained table), so it ignores movement randomness
    entirely regardless of seed.

    Args:
        q_table: Optional trained Q-table (``agents.qlearning.train_qtable``).
            When given, every agent moves via this learned policy instead
            of the greedy heuristic — used to check whether the
            communication trigger comparison holds under a trained
            controller, not just a scripted one.
    """
    n = len(goals)
    seeds = [movement_seed_base * 1000 + i for i in range(n)]
    if condition == "no_comm":
        return [NoCommAgent(i, goals[i], seed=seeds[i], q_table=q_table) for i in range(n)]
    if condition == "always_comm":
        return [AlwaysCommAgent(i, goals[i], seed=seeds[i], q_table=q_table) for i in range(n)]
    if condition == "reactive":
        return [ReactiveAgent(i, goals[i], comm_radius=comm_radius, seed=seeds[i], q_table=q_table)
                for i in range(n)]
    if condition == "predictive_kalman":
        return [PredictiveAgent(i, goals[i], KalmanTrajectoryForecaster(), comm_radius=comm_radius,
                                 horizon=horizon, seed=seeds[i], q_table=q_table) for i in range(n)]
    if condition == "predictive_arima":
        return [PredictiveAgent(i, goals[i], ArimaTrajectoryForecaster(), comm_radius=comm_radius,
                                 horizon=horizon, seed=seeds[i], q_table=q_table) for i in range(n)]
    raise ValueError(f"Unknown condition: {condition}")


def _triggering_pairs(points, comm_radius):
    """Returns the set of (i, j) index pairs, i < j, within comm_radius of each other."""
    n = len(points)
    pairs = set()
    for i in range(n):
        for j in range(i + 1, n):
            if manhattan_distance(points[i], points[j]) <= comm_radius:
                pairs.add((i, j))
    return pairs


def _current_proximity_pairs(positions, comm_radius):
    """Pairs of agents currently within comm_radius of each other."""
    return _triggering_pairs(positions, comm_radius)


def _predictive_pairs(agents, histories, comm_radius):
    """Pairs of agents whose forecasted positions converge within comm_radius.

    Computes each agent's forecast exactly once per step (O(n) forecaster
    calls) rather than once per (agent, other-agent) pair, which matters
    for the ARIMA condition where each forecast call fits a model from
    scratch. Mathematically equivalent to checking each agent's own
    ``should_communicate`` (same forecaster, radius, and horizon), just
    without redundant recomputation.
    """
    n = len(histories)
    forecasts = [agents[i].forecaster.forecast(histories[i], n_steps=agents[i].horizon)[-1] for i in range(n)]
    return _triggering_pairs(forecasts, comm_radius)


def _resolve_pairs(pairs, n):
    """Converts triggering pairs into per-agent comm/avoid flags with a priority rule.

    ``comm_flags[i]`` is True if agent i is party to any triggering pair
    (it perceived risk and would broadcast, regardless of priority).
    ``avoid_flags[i]`` is True only if agent i is party to a pair with a
    *lower*-indexed partner, so within any mutually-triggering pair the
    lower-indexed agent always proceeds and the higher-indexed agent
    yields. Without this priority rule, two agents that trigger each
    other simultaneously would both freeze every step — a livelock, since
    freezing doesn't change their positions and they'd trigger identically
    on the next step too. Index order forms a strict priority, so no cycle
    of mutual waiting can ever form.
    """
    comm_flags = [False] * n
    avoid_flags = [False] * n
    for i, j in pairs:
        comm_flags[i] = True
        comm_flags[j] = True
        avoid_flags[j] = True  # j is the higher index in every (i, j) pair; j yields to i
    return comm_flags, avoid_flags


def _threats_from_pairs(pairs):
    """Maps each yielding agent to the index(es) of the agent(s) it's yielding to."""
    threats = {}
    for i, j in pairs:
        threats.setdefault(j, []).append(i)
    return threats


def _min_distance(position, others):
    """Smallest Manhattan distance from ``position`` to any point in ``others``."""
    return min((manhattan_distance(position, o) for o in others), default=float("inf"))


def _sidestep_action(position, threat_positions, occupied_positions, grid_size):
    """Picks the move that most increases distance from the nearest threat.

    An alternative to simply freezing when yielding. Freezing can turn a
    yielding agent into a stationary obstacle that other agents' greedy
    movement doesn't know to route around — this instead looks for a move
    that increases the agent's minimum distance to whichever agent(s) it's
    yielding to, skipping any move that would land directly on a cell
    another agent currently occupies. Falls back to holding position if no
    move improves on staying still (e.g. boxed in on all sides).

    Args:
        position: (x, y) current position of the yielding agent.
        threat_positions: list of (x, y) positions of the agent(s) being
            yielded to.
        occupied_positions: set of (x, y) positions currently occupied by
            any agent (including the yielding agent itself).
        grid_size: grid boundary, for clamping candidate moves.

    Returns:
        int: an ACTION_* constant.
    """
    best_action = ACTION_STAY
    best_score = _min_distance(position, threat_positions)
    for action in _ALL_MOVES:
        dx, dy = _DELTAS[action]
        candidate = (max(0, min(grid_size - 1, position[0] + dx)),
                     max(0, min(grid_size - 1, position[1] + dy)))
        if candidate == position or candidate in occupied_positions:
            continue
        score = _min_distance(candidate, threat_positions)
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


def run_episode(condition, grid_size, num_agents, comm_radius, horizon, max_steps, seed, avoidance="sidestep",
                 q_table=None):
    """Runs one episode under one condition and returns its outcome metrics.

    Args:
        condition: One of ``CONDITIONS``.
        grid_size, num_agents, comm_radius, max_steps: GridEnv parameters.
        horizon: Forecast horizon used by predictive conditions.
        seed: Trial seed — determines both the environment layout (agent
            and goal placement) and, combined with agent index, each
            agent's movement RNG.
        avoidance: "sidestep" (default) — a yielding agent looks for a move
            that increases distance from whoever it's yielding to, only
            freezing if no such move exists. "freeze" — the simpler original
            policy, kept for comparison: a yielding agent always just holds
            position. This choice is itself a variable worth reporting,
            since a sensitivity sweep found no trigger method (reactive or
            predictive) produced a significant collision reduction under
            "freeze", raising the question of whether the avoidance
            *response* — not the trigger — was the limiting factor.
        q_table: Optional trained Q-table (``agents.qlearning.train_qtable``).
            When given, every agent's movement is this learned policy
            instead of the greedy heuristic.

    Returns:
        dict: collisions, comm_events, steps_run, agents_reached_goal,
        avg_steps_to_goal (NaN if no agent reached its goal).
    """
    env = GridEnv(grid_size=grid_size, num_agents=num_agents, comm_radius=comm_radius,
                  max_steps=max_steps, seed=seed)
    env.reset()
    goals = [tuple(g) for g in env.goals]
    agents = _make_agents(condition, goals, comm_radius, horizon, movement_seed_base=seed, q_table=q_table)

    total_collisions = 0
    total_comms = 0
    goal_reached_step = [None] * num_agents
    step = 0
    done = False

    while not done:
        positions = [tuple(p) for p in env.positions]
        histories = [list(h) for h in env.history]

        proposed = [agents[i].act(positions[i]) for i in range(num_agents)]

        pairs = set()
        if condition == "no_comm":
            comm_flags = [False] * num_agents
            avoid_flags = [False] * num_agents
        elif condition == "always_comm":
            pairs = _current_proximity_pairs(positions, comm_radius)
            _, avoid_flags = _resolve_pairs(pairs, num_agents)
            comm_flags = [True] * num_agents
        elif condition == "reactive":
            pairs = _current_proximity_pairs(positions, comm_radius)
            comm_flags, avoid_flags = _resolve_pairs(pairs, num_agents)
        else:  # predictive_kalman / predictive_arima
            pairs = _predictive_pairs(agents, histories, comm_radius)
            comm_flags, avoid_flags = _resolve_pairs(pairs, num_agents)

        # Yielding only prevents a *new* collision. If an agent is already
        # co-located with another this step (e.g. it collided last step and
        # hasn't separated yet), any avoidance response would perpetuate
        # that overlap instead of resolving it -- so already-overlapping
        # agents proceed with their proposed move regardless of the
        # avoidance flag, to give them a chance to escape.
        already_overlapping = {positions[i] for i in range(num_agents)
                                if positions.count(positions[i]) > 1}
        threats = _threats_from_pairs(pairs)
        occupied = set(positions)
        final_actions = []
        for i in range(num_agents):
            if avoid_flags[i] and positions[i] not in already_overlapping:
                if avoidance == "sidestep":
                    threat_positions = [positions[t] for t in threats.get(i, [])]
                    final_actions.append(_sidestep_action(positions[i], threat_positions, occupied, grid_size))
                else:
                    final_actions.append(ACTION_STAY)
            else:
                final_actions.append(proposed[i])

        _, _, done, info = env.step(final_actions)
        step += 1
        total_collisions += info["collisions_this_step"]
        total_comms += sum(comm_flags)

        for i in range(num_agents):
            if env.at_goal[i] and goal_reached_step[i] is None:
                goal_reached_step[i] = step

    reached = [s for s in goal_reached_step if s is not None]
    return {
        "collisions": total_collisions,
        "comm_events": total_comms,
        "steps_run": step,
        "agents_reached_goal": len(reached),
        "avg_steps_to_goal": (sum(reached) / len(reached)) if reached else float("nan"),
    }


def run_comparison(num_seeds=30, grid_size=10, num_agents=4, comm_radius=2, horizon=3, max_steps=150,
                    avoidance="sidestep", q_table=None):
    """Runs all conditions across ``num_seeds`` matched trials.

    Args:
        q_table: Optional trained Q-table; when given, every condition uses
            this learned movement policy instead of the greedy heuristic
            (see ``run_episode``).

    Returns:
        dict: {condition: {metric: list of per-seed values}}
    """
    results = {c: {"collisions": [], "comm_events": [], "agents_reached_goal": [], "avg_steps_to_goal": []}
               for c in CONDITIONS}
    for seed in range(num_seeds):
        for condition in CONDITIONS:
            outcome = run_episode(condition, grid_size, num_agents, comm_radius, horizon, max_steps, seed,
                                   avoidance=avoidance, q_table=q_table)
            for key in ("collisions", "comm_events", "agents_reached_goal", "avg_steps_to_goal"):
                results[condition][key].append(outcome[key])
    return results


def summarize(results):
    """Prints a per-condition summary table and paired significance tests."""
    print("=== Per-condition summary (mean ± std across seeds) ===")
    header = f"{'condition':<20}{'collisions':<18}{'comm_events':<18}{'reached_goal':<16}"
    print(header)
    for c in CONDITIONS:
        collisions = np.array(results[c]["collisions"], dtype=float)
        comms = np.array(results[c]["comm_events"], dtype=float)
        reached = np.array(results[c]["agents_reached_goal"], dtype=float)
        print(f"{c:<20}{collisions.mean():.2f} ± {collisions.std():<8.2f}"
              f"{comms.mean():.2f} ± {comms.std():<8.2f}"
              f"{reached.mean():.2f}")

    print()
    print("=== Paired significance tests (Wilcoxon signed-rank, matched seeds) ===")
    pairs = [
        ("reactive", "predictive_kalman", "collisions"),
        ("reactive", "predictive_kalman", "comm_events"),
        ("predictive_kalman", "predictive_arima", "collisions"),
        ("predictive_kalman", "predictive_arima", "comm_events"),
        ("no_comm", "reactive", "collisions"),
        ("reactive", "always_comm", "collisions"),
        ("reactive", "always_comm", "comm_events"),
    ]
    for a, b, metric in pairs:
        xa = np.array(results[a][metric], dtype=float)
        xb = np.array(results[b][metric], dtype=float)
        diff = xa - xb
        if np.allclose(diff, 0):
            print(f"{a} vs {b} [{metric}]: identical across all seeds (no test needed)")
            continue
        stat, p = stats.wilcoxon(xa, xb)
        direction = "lower" if xa.mean() < xb.mean() else "higher"
        print(f"{a} vs {b} [{metric}]: {a} mean {xa.mean():.2f} vs {b} mean {xb.mean():.2f} "
              f"({a} is {direction}), p={p:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Run the 5-condition communication-trigger comparison.")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--comm-radius", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--avoidance", choices=["sidestep", "freeze"], default="sidestep")
    parser.add_argument("--controller", choices=["heuristic", "qlearning"], default="heuristic")
    args = parser.parse_args()

    q_table = None
    if args.controller == "qlearning":
        from agents.qlearning import train_qtable
        print(f"Training Q-table for grid_size={args.grid_size}...")
        q_table = train_qtable(grid_size=args.grid_size, seed=0)
        print(f"Trained on {len(q_table)} states.\n")

    results = run_comparison(
        num_seeds=args.seeds, grid_size=args.grid_size, num_agents=args.num_agents,
        comm_radius=args.comm_radius, horizon=args.horizon, max_steps=args.max_steps,
        avoidance=args.avoidance, q_table=q_table,
    )
    summarize(results)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"comparison_raw_{args.avoidance}_{args.controller}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw per-seed results to {out_path}")


if __name__ == "__main__":
    main()
