"""Sensitivity analysis: does some parameter regime show predictive triggering
actually reducing collisions, not just communication volume?

The 30-seed default-parameter comparison (run_comparison.py) found no
significant collision difference between conditions, but a large,
significant reduction in communication volume for predictive triggering.
This script checks whether that picture changes under different
communication radii, forecast horizons, or agent counts (denser scenes
should, in principle, be where a few extra steps of warning matter most).

One parameter is swept at a time, holding the others at baseline
(grid_size=10, num_agents=4, comm_radius=2, horizon=3), across
``no_comm``, ``reactive``, ``predictive_kalman``, and ``predictive_arima``
(``always_comm`` is omitted here since it's collision-identical to
``reactive`` by construction — see run_comparison.py — and not
informative for this question).
"""

import argparse
import json
import os

import numpy as np
from scipy import stats

from experiments.run_comparison import run_episode

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SWEEP_CONDITIONS = ["no_comm", "reactive", "predictive_kalman", "predictive_arima"]
DEFAULTS = dict(grid_size=10, num_agents=4, comm_radius=2, horizon=3, max_steps=120)


def sweep_parameter(param_name, values, num_seeds=15):
    """Runs all SWEEP_CONDITIONS across ``values`` of one parameter.

    Args:
        param_name: One of "comm_radius", "horizon", "num_agents".
        values: Iterable of values to try for that parameter.
        num_seeds: Number of matched-seed trials per (value, condition).

    Returns:
        dict: {value: {condition: {metric: [per-seed values]}}}
    """
    results = {}
    for value in values:
        params = dict(DEFAULTS)
        params[param_name] = value
        point = {c: {"collisions": [], "comm_events": [], "agents_reached_goal": []} for c in SWEEP_CONDITIONS}
        for seed in range(num_seeds):
            for condition in SWEEP_CONDITIONS:
                outcome = run_episode(
                    condition, params["grid_size"], params["num_agents"],
                    params["comm_radius"], params["horizon"], params["max_steps"], seed,
                )
                for key in ("collisions", "comm_events", "agents_reached_goal"):
                    point[condition][key].append(outcome[key])
        results[str(value)] = point
        means = {c: np.mean(point[c]["collisions"]) for c in SWEEP_CONDITIONS}
        print(f"[{param_name}={value}] mean collisions -> " +
              ", ".join(f"{c}={means[c]:.2f}" for c in SWEEP_CONDITIONS))
    return results


def significance_at_each_point(results, values, condition_a="reactive", condition_b="predictive_kalman"):
    """Paired Wilcoxon test on collisions between two conditions, at each swept value."""
    lines = []
    for value in values:
        point = results[str(value)]
        xa = np.array(point[condition_a]["collisions"], dtype=float)
        xb = np.array(point[condition_b]["collisions"], dtype=float)
        diff = xa - xb
        if np.allclose(diff, 0):
            lines.append(f"value={value}: identical (no test)")
            continue
        stat, p = stats.wilcoxon(xa, xb)
        lines.append(f"value={value}: {condition_a}={xa.mean():.2f} vs {condition_b}={xb.mean():.2f}, p={p:.4f}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--param", choices=["comm_radius", "horizon", "num_agents"], required=True)
    parser.add_argument("--values", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, default=15)
    args = parser.parse_args()

    results = sweep_parameter(args.param, args.values, num_seeds=args.seeds)

    print(f"\n=== Significance (reactive vs predictive_kalman, collisions) over {args.param} ===")
    for line in significance_at_each_point(results, args.values):
        print(line)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"sensitivity_{args.param}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw results to {out_path}")


if __name__ == "__main__":
    main()
