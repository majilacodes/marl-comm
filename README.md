# Predictive State-Aware Communication Triggering in Multi-Agent Reinforcement Learning

## Problem

Existing communication-aware MARL systems trigger inter-agent communication
*reactively*: only after an agent's current state (e.g. proximity to
another agent) crosses a threshold. This project explores a *predictive*
alternative: each agent forecasts its own short-horizon future trajectory
and triggers communication when the *forecast* indicates an impending
collision — earlier than a reactive system would react. ARIMA is the
primary proposed forecaster; a Kalman filter is evaluated as a comparison
point, surfacing a genuine safety/efficiency trade-off between the two.

## Current status

1. A fully working multi-agent grid environment (`env/grid_env.py`) with
   collision detection (same-cell and swap), goal tracking, and per-agent
   position history logging.
2. Two communication triggers: `ReactiveAgent` (current-proximity) and
   `PredictiveAgent` (forecast-based, works with either forecaster via
   dependency injection).
3. Two forecasters: `ArimaTrajectoryForecaster` (per-coordinate ARIMA(1,1,0))
   and `KalmanTrajectoryForecaster` (constant-velocity Kalman filter, joint
   x/y state, incremental updates).
4. Two movement controllers: a greedy heuristic, and a tabular Q-learning
   policy (`agents/qlearning.py`) trained on the single-agent goal-reaching
   sub-problem — used to confirm the trigger comparison holds under a
   genuinely learned policy, not only a scripted one.
5. A comparison experiment (`experiments/run_comparison.py`) across five
   conditions (no-comm / always-comm / reactive / predictive-Kalman /
   predictive-ARIMA), with a priority-based, sidestep avoidance mechanism
   giving communication a real causal effect on collisions, and paired
   Wilcoxon significance testing across matched seeds.
6. Sensitivity sweeps (`experiments/run_sensitivity.py`) over communication
   radius, forecast horizon, and agent density.
7. A full manuscript draft (`paper/main.tex`, IEEE format) reporting all of
   the above.

## Project structure

```
predictive-marl-comm/
├── env/grid_env.py                  # multi-agent grid environment
├── agents/
│   ├── heuristics.py                # shared greedy + Q-table movement logic
│   ├── reactive_agent.py            # current-proximity communication trigger
│   ├── predictive_agent.py          # forecast-based communication trigger
│   ├── baseline_agents.py           # no-comm / always-comm endpoints
│   └── qlearning.py                 # tabular Q-learning training + lookup
├── forecasting/
│   ├── arima_forecaster.py          # ARIMA(1,1,0), primary forecaster
│   └── kalman_forecaster.py         # constant-velocity Kalman filter
├── experiments/
│   ├── run_baseline.py              # original single-condition baseline run
│   ├── run_comparison.py            # 5-condition statistical comparison
│   └── run_sensitivity.py           # radius / horizon / density sweeps
├── tests/                           # pytest suite (28 tests, all passing)
├── results/                         # plots + raw JSON from every experiment
├── paper/main.tex                   # IEEE-format manuscript draft
├── presentation.html                # standalone slide-deck explainer + live sim
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
# Core 5-condition comparison (heuristic controller, sidestep avoidance)
python -m experiments.run_comparison --seeds 30

# Same, but under the trained Q-learning controller
python -m experiments.run_comparison --seeds 30 --controller qlearning

# Sensitivity sweep (radius / horizon / num_agents)
python -m experiments.run_sensitivity --param num_agents --values 4 6 8 10 --seeds 20

# Original single-condition baseline (legacy, kept for the DA1 record)
python -m experiments.run_baseline

# Forecaster demos (standalone, synthetic trajectory)
python -m forecasting.arima_forecaster
python -m forecasting.kalman_forecaster

# Train + sanity-check the Q-learning controller standalone
python -m agents.qlearning

# Test suite
pytest tests/ -v
```

## Key findings

- **Communication is causally effective, but only with the right avoidance
  response.** A naive "freeze in place when triggered" policy produced no
  significant collision reduction under *any* trigger, due to livelock and
  permanent-overlap failure modes. Replacing it with "sidestep" (move to
  increase distance from the threat, falling back to freeze only if
  boxed in) was necessary before communication showed any measurable
  safety benefit at all — this ended up being a bigger lever than the
  choice of trigger itself.
- **Predictive triggering saves real communication volume**: 55–74% fewer
  messages than reactive, depending on forecaster and density.
- **That saving is not safety-neutral, and the deficit grows with density**
  — the opposite of the intuition that earlier warning should help most
  in crowded scenes. Denser scenes force more frequent direction changes,
  which is exactly where short-horizon linear forecasts are least reliable.
- **ARIMA is consistently safer than Kalman** despite being less accurate
  in isolated trajectory tracking — a precision/recall trade-off. ARIMA's
  10-point cold-start fallback (behaves exactly like reactive below that
  threshold) and slower adaptation to direction changes make it trigger
  more liberally, closer to reactive's near-perfect safety record.
- **The trade-off holds under a trained (tabular Q-learning) controller**,
  not only the scripted heuristic — see `results/comparison_raw_sidestep_qlearning.json`.

All statistical claims above are paired Wilcoxon signed-rank tests over
matched-seed trials (same environment layout and movement randomness
across conditions); see `paper/main.tex` for exact p-values and full
tables.

## Test coverage

28 tests across every module — environment, both agents, both forecasters,
baseline agents, and Q-learning — all passing (`pytest tests/ -v`).

## Limitations / future work

See the Limitations section of `paper/main.tex`: this is a discrete grid
of up to 10 agents, the learned-controller check uses tabular (not deep)
RL, and both forecasters are linear/near-linear. A nonlinear forecaster
(e.g. LSTM), a density-adaptive forecast horizon, and validation at larger
scale or in continuous space are the natural next steps.
