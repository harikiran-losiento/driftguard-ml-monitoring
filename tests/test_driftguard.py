import numpy as np
import pandas as pd
import pytest

from driftguard import drift_report, psi


def test_detects_shift():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 1000)})
    cur = pd.DataFrame({"x": rng.normal(2, 1, 1000)})
    assert drift_report(ref, cur)["recommended_action"] == "RETRAIN"


def test_same_distribution_is_stable():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 3000)})
    cur = pd.DataFrame({"x": rng.normal(0, 1, 3000)})
    report = drift_report(ref, cur)
    assert report["features"]["x"]["severity"] == "stable"
    assert report["recommended_action"] == "NO_ACTION"


def test_constant_feature_that_changes_is_critical():
    # Regression: quantile bins collapse for a constant reference, so this
    # used to report PSI 0.0 / stable even though every value changed.
    ref = pd.DataFrame({"flag": np.ones(500)})
    cur = pd.DataFrame({"flag": np.full(500, 2.0)})
    report = drift_report(ref, cur)
    assert report["features"]["flag"]["severity"] == "critical"
    assert report["recommended_action"] == "RETRAIN"


def test_constant_feature_unchanged_is_stable():
    ref = pd.DataFrame({"flag": np.ones(500)})
    cur = pd.DataFrame({"flag": np.ones(500)})
    assert psi(ref["flag"], cur["flag"]) == 0.0
    assert drift_report(ref, cur)["recommended_action"] == "NO_ACTION"


def test_binary_feature_shift_is_detected():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"flag": rng.binomial(1, 0.1, 3000).astype(float)})
    cur = pd.DataFrame({"flag": rng.binomial(1, 0.6, 3000).astype(float)})
    assert drift_report(ref, cur)["features"]["flag"]["severity"] == "critical"


def test_missingness_surge_escalates_even_if_values_look_fine():
    rng = np.random.default_rng(4)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 1000)})
    cur = ref.copy()
    cur.loc[:199, "x"] = np.nan  # 20% of the feature stopped arriving
    report = drift_report(ref, cur)
    feature = report["features"]["x"]
    assert feature["missing_rate_current"] == 0.2
    assert feature["severity"] == "critical"
    assert report["recommended_action"] == "RETRAIN"


def test_feature_entirely_missing_in_current_is_critical_not_a_crash():
    ref = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    cur = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
    feature = drift_report(ref, cur)["features"]["x"]
    assert feature["psi"] is None
    assert feature["severity"] == "critical"


def test_dropped_column_is_critical_and_other_features_still_scored():
    # Regression: a dropped column used to raise and abort the whole
    # report, hiding drift in every surviving feature.
    rng = np.random.default_rng(5)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 2000), "y": rng.normal(0, 1, 2000)})
    cur = pd.DataFrame({"x": rng.normal(2, 1, 2000)})  # y dropped, x drifted
    report = drift_report(ref, cur)
    assert report["missing_columns"] == ["y"]
    assert report["features"]["y"]["severity"] == "critical"
    assert report["features"]["y"]["psi"] is None
    assert report["features"]["y"]["missing_rate_current"] == 1.0
    assert report["features"]["x"]["severity"] == "critical"
    assert report["recommended_action"] == "RETRAIN"


def test_extra_column_is_reported_and_escalates_to_monitor():
    # Regression: a new upstream column used to be silently ignored and
    # the report said NO_ACTION.
    rng = np.random.default_rng(6)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 3000)})
    cur = ref.copy()
    cur["new_signal"] = rng.normal(0, 1, 3000)
    report = drift_report(ref, cur)
    assert report["extra_columns"] == ["new_signal"]
    assert report["missing_columns"] == []
    assert report["features"]["x"]["severity"] == "stable"
    assert report["recommended_action"] == "MONITOR"


def test_renamed_column_shows_as_missing_plus_extra():
    rng = np.random.default_rng(7)
    ref = pd.DataFrame({"income": rng.normal(60000, 15000, 2000)})
    cur = ref.rename(columns={"income": "income_usd"})
    report = drift_report(ref, cur)
    assert report["missing_columns"] == ["income"]
    assert report["extra_columns"] == ["income_usd"]
    assert report["recommended_action"] == "RETRAIN"


def test_empty_and_non_numeric_inputs_raise_clear_errors():
    with pytest.raises(ValueError, match="at least one row"):
        drift_report(pd.DataFrame({"x": []}), pd.DataFrame({"x": []}))
    with pytest.raises(ValueError, match="not numeric"):
        drift_report(
            pd.DataFrame({"c": ["a", "b"]}), pd.DataFrame({"c": ["a", "a"]})
        )
