"""Tests for forecasting.kalman_forecaster.KalmanTrajectoryForecaster.

Mirrors tests/test_arima_forecaster.py so the two forecasters are held to
the same standard and can be compared directly.
"""

from forecasting.kalman_forecaster import KalmanTrajectoryForecaster


def test_forecast_returns_correct_shape():
    history = [(float(t), 0.0) for t in range(20)]
    forecaster = KalmanTrajectoryForecaster()
    result = forecaster.forecast(history, n_steps=3)
    assert len(result) == 3
    for point in result:
        assert len(point) == 2


def test_forecast_reasonable_on_linear_trajectory():
    history = [(float(t), 0.0) for t in range(20)]
    forecaster = KalmanTrajectoryForecaster()
    result = forecaster.forecast(history, n_steps=1)
    predicted_x, predicted_y = result[0]
    assert abs(predicted_x - 20.0) <= 1.5
    assert abs(predicted_y - 0.0) <= 1.5


def test_handles_short_history_gracefully():
    forecaster = KalmanTrajectoryForecaster()

    result_empty = forecaster.forecast([], n_steps=3)
    assert len(result_empty) == 3
    for point in result_empty:
        assert point == (0.0, 0.0)

    result_single = forecaster.forecast([(4.0, 4.0)], n_steps=3)
    assert len(result_single) == 3
    for point in result_single:
        assert point == (4.0, 4.0)


def test_handles_constant_trajectory():
    history = [(5.0, 5.0) for _ in range(15)]
    forecaster = KalmanTrajectoryForecaster()
    result = forecaster.forecast(history, n_steps=3)
    assert len(result) == 3
    for px, py in result:
        assert abs(px - 5.0) < 1e-6
        assert abs(py - 5.0) < 1e-6


def test_faster_than_refit_style_forecaster_on_repeated_calls():
    """Sanity check that the incremental filter runs comfortably fast at scale.

    Not a strict benchmark, just a smoke test that forecasting a modest
    history many times (as happens once this is called every timestep for
    every agent pair) completes quickly.
    """
    import time

    history = [(float(t) * 0.7, float(t) * 0.3) for t in range(30)]
    forecaster = KalmanTrajectoryForecaster()

    start = time.perf_counter()
    for _ in range(200):
        forecaster.forecast(history, n_steps=3)
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0
