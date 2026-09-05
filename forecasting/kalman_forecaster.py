"""Kalman-filter-based trajectory forecaster.

An alternative to ``ArimaTrajectoryForecaster`` built around a
constant-velocity Kalman filter — the standard tool for short-horizon
motion prediction in robotics and multi-agent collision-avoidance
literature (unlike ARIMA, which is a general-purpose time-series method
borrowed from econometrics).

Two structural differences from the ARIMA forecaster, both deliberate:

1. **Joint, not split.** The filter's state is a single 4D vector
   ``[x, y, vx, vy]``, so x and y are modeled together instead of as two
   independent univariate series.
2. **Incremental, not refit-from-scratch.** Each new observation updates
   the existing state estimate in one cheap matrix operation, instead of
   re-fitting an entire model on the full history every call.

Both forecasters share the same public interface
(``forecast(history, n_steps) -> list[(x, y)]``) so either can be used
interchangeably behind ``PredictiveAgent``.
"""

import numpy as np

# Below this many observations there isn't enough information to estimate
# a velocity at all (need at least two points to see a displacement), so
# we fall back to repeating the last known position.
MIN_HISTORY_FOR_VELOCITY = 2


class KalmanTrajectoryForecaster:
    """Forecasts an agent's future (x, y) position with a constant-velocity Kalman filter.

    The filter assumes an agent moves with (roughly) constant velocity
    between observations, and treats deviations from that assumption as
    process noise. Position is the only quantity actually observed each
    timestep; velocity is inferred by the filter itself from consecutive
    position differences.

    Attributes:
        q (float): Process noise variance — how much unmodeled
            acceleration (e.g. a sudden turn) we expect between steps.
            Higher values let the filter adapt faster to direction changes
            at the cost of noisier estimates.
        r (float): Measurement noise variance — how much noise we expect
            in the observed positions themselves.
    """

    def __init__(self, process_noise=1e-2, measurement_noise=1e-1):
        """Initializes the filter's noise parameters.

        Args:
            process_noise: Variance assumed for unmodeled acceleration
                between steps.
            measurement_noise: Variance assumed in observed positions.
        """
        self.q = process_noise
        self.r = measurement_noise

    def forecast(self, history, n_steps=3):
        """Forecasts an agent's position ``n_steps`` into the future.

        The filter processes the full history once (predict + update per
        observation) to obtain a current state estimate, then rolls the
        state-transition model forward ``n_steps`` times with no further
        measurement updates to produce the forecast.

        Args:
            history: List of (x, y) tuples, in chronological order.
            n_steps: Number of future steps to forecast.

        Returns:
            list[tuple[float, float]]: Exactly ``n_steps`` predicted (x, y)
            positions. Falls back to repeating the last known position if
            there are fewer than ``MIN_HISTORY_FOR_VELOCITY`` observations
            (not enough to estimate a velocity), or the origin if history
            is empty.
        """
        if not history:
            return [(0.0, 0.0)] * n_steps
        if len(history) < MIN_HISTORY_FOR_VELOCITY:
            last = tuple(history[-1])
            return [last] * n_steps

        F = np.array([
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ])
        Q = np.eye(4) * self.q
        R = np.eye(2) * self.r

        (x0, y0), (x1, y1) = history[0], history[1]
        state = np.array([x1, y1, x1 - x0, y1 - y0], dtype=float)
        P = np.eye(4)

        for (x, y) in history[2:]:
            state, P = self._predict(state, P, F, Q)
            state, P = self._update(state, P, np.array([x, y], dtype=float), H, R)

        forecasts = []
        rollout = state.copy()
        for _ in range(n_steps):
            rollout = F @ rollout
            forecasts.append((float(rollout[0]), float(rollout[1])))
        return forecasts

    @staticmethod
    def _predict(state, P, F, Q):
        """Kalman predict step: projects state and covariance forward one tick."""
        state = F @ state
        P = F @ P @ F.T + Q
        return state, P

    @staticmethod
    def _update(state, P, measurement, H, R):
        """Kalman update step: corrects the prediction using a new observation."""
        innovation = measurement - H @ state
        innovation_cov = H @ P @ H.T + R
        kalman_gain = P @ H.T @ np.linalg.inv(innovation_cov)
        state = state + kalman_gain @ innovation
        P = (np.eye(P.shape[0]) - kalman_gain @ H) @ P
        return state, P


if __name__ == "__main__":
    # Demo: same synthetic diagonal trajectory used in the ARIMA demo, so
    # the two forecasters' outputs can be compared directly.
    rng = np.random.default_rng(42)
    steps = 20
    true_traj = [(1.0 * t, 0.5 * t) for t in range(steps)]
    noisy_traj = [(x + rng.normal(0, 0.05), y + rng.normal(0, 0.05)) for x, y in true_traj]

    forecaster = KalmanTrajectoryForecaster()
    n_steps = 3
    predicted = forecaster.forecast(noisy_traj, n_steps=n_steps)
    actual_future = [(1.0 * t, 0.5 * t) for t in range(steps, steps + n_steps)]

    print("Logged trajectory (last 5 points):", [tuple(round(v, 2) for v in p) for p in noisy_traj[-5:]])
    print()
    for i in range(n_steps):
        px, py = predicted[i]
        ax, ay = actual_future[i]
        print(f"Step +{i + 1}: predicted=({px:.2f}, {py:.2f})  actual_if_pattern_continued=({ax:.2f}, {ay:.2f})")
