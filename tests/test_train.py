import pandas as pd
import pytest

from src.train import FEATURES, fit


def test_repeatable_training_and_unseen_validation_month():
    data = pd.DataFrame({key: list(range(10)) for key in FEATURES[:-1]})
    data["month_of_year"] = "01"
    data["buys_next_month"] = [0, 1] * 5
    valid = data.assign(month_of_year="02")
    first, metrics1, p1 = fit(data, valid, "logreg", {})
    second, metrics2, p2 = fit(data, valid, "logreg", {})
    assert list(p1) == pytest.approx(p2)
    assert metrics1 == metrics2
    assert first[0].named_transformers_["month"].categories_[0].tolist() == ["01"]


def test_fit_never_receives_validation_rows(monkeypatch):
    from sklearn.pipeline import Pipeline

    train = pd.DataFrame({key: list(range(10)) for key in FEATURES[:-1]})
    train["month_of_year"] = "01"
    train["buys_next_month"] = [0, 1] * 5
    valid = train.assign(month_of_year="02").set_axis(range(100, 110))
    original = Pipeline.fit
    calls = []

    def guarded_fit(self, frame, labels, **kwargs):
        assert set(frame.index).isdisjoint(valid.index)
        calls.append(frame.index.tolist())
        return original(self, frame, labels, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", guarded_fit)
    fit(train, valid, "logreg", {})
    assert calls == [train.index.tolist()]


def test_calibration_counts_and_averages_known_probabilities():
    from src.train import calibration, metrics
    y = pd.Series([0, 1, 0, 1])
    result = calibration(y, [0.0, 0.1, 0.45, 1.0])
    assert result["rows"].tolist() == [2, 0, 1, 0, 1]
    assert result.iloc[0]["mean_prediction"] == pytest.approx(0.05)
    assert result.iloc[0]["actual_share"] == pytest.approx(0.5)
    assert metrics(y, [0.0, 0.1, 0.45, 1.0])["log_loss"] > 0


def test_repeatable_model_has_identical_serialized_hash(tmp_path):
    import hashlib
    import joblib
    data = pd.DataFrame({key: list(range(12)) for key in FEATURES[:-1]})
    data["month_of_year"] = "01"
    data["buys_next_month"] = [0, 1] * 6
    valid = data.assign(month_of_year="02")
    hashes, reports = [], []
    for run in range(2):
        pipeline, report, _ = fit(data, valid, "tree", {"random_state": 7, "max_depth": 3})
        file = tmp_path / f"model-{run}.joblib"
        joblib.dump(pipeline, file)
        hashes.append(hashlib.sha256(file.read_bytes()).hexdigest())
        reports.append(report)
    assert hashes[0] == hashes[1]
    assert reports[0] == reports[1]
