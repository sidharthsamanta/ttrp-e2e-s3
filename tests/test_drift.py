import pandas as pd

from src.drift import NUMERIC, report


def test_drift_detects_shift_without_flagging_equal_means():
    training = pd.DataFrame({field: [0, 1, 2, 3] for field in NUMERIC})
    future = training.copy()
    future[NUMERIC[0]] += 10
    data = report(training, future)
    assert data[NUMERIC[0]] == {"train_mean": 1.5, "month_mean": 11.5, "flag": True}
    assert not data[NUMERIC[1]]["flag"]
