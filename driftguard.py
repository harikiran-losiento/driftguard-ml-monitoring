"""Drift detection for numeric features: PSI + KS + missingness + schema.

PSI (Population Stability Index) compares how a feature is distributed now
against a reference window. KS (Kolmogorov-Smirnov) is reported alongside as
a second, binning-free signal. Missingness is tracked separately because a
feature that suddenly arrives 20% null is drift too, even if the values that
do arrive look unchanged. Schema changes are reported too: a dropped column
is critical drift, and a new column means the upstream pipeline changed.
"""

import numpy as np
from scipy.stats import ks_2samp

# Conventional PSI bands: <0.1 stable, 0.1-0.25 warning, >0.25 critical.
PSI_WARNING = 0.1
PSI_CRITICAL = 0.25
# Absolute change in missing rate that escalates severity on its own.
MISSING_WARNING = 0.05
MISSING_CRITICAL = 0.15

_SEVERITY_ORDER = {"stable": 0, "warning": 1, "critical": 2}


def _finite(values):
    """Return values as a float array with NaN/inf removed."""
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _psi_from_proportions(expected_props, actual_props):
    e = np.clip(expected_props, 1e-6, None)
    a = np.clip(actual_props, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi(expected, actual, bins=10):
    """Population Stability Index of `actual` against reference `expected`.

    Non-finite values are ignored here; drift_report() scores missingness
    separately. Raises ValueError if either side has no finite values.
    """
    if bins < 2:
        raise ValueError("bins must be at least 2")
    expected = _finite(expected)
    actual = _finite(actual)
    if expected.size == 0 or actual.size == 0:
        raise ValueError("PSI needs at least one finite value on each side")

    distinct = np.unique(expected)
    if distinct.size <= bins:
        # Low-cardinality feature (constant, binary flag, small counts):
        # quantile edges collapse onto the few distinct values, which used
        # to report PSI 0 even if the mix changed completely (a flag going
        # from always-1 to always-2, or 10% ones to 60% ones). Score the
        # proportion of each distinct value instead, plus an "other" bucket
        # for values in `actual` that never appeared in the reference.
        e = [float(np.mean(expected == v)) for v in distinct] + [0.0]
        a = [float(np.mean(actual == v)) for v in distinct]
        a.append(1.0 - sum(a))
        return _psi_from_proportions(e, a)

    # np.unique collapses duplicate quantile edges, which otherwise create
    # zero-width bins for features with many repeated values.
    breakpoints = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    e = np.histogram(expected, breakpoints)[0] / len(expected)
    a = np.histogram(actual, breakpoints)[0] / len(actual)
    return _psi_from_proportions(e, a)


def severity(score):
    """Severity band for a PSI score."""
    if score < PSI_WARNING:
        return "stable"
    if score < PSI_CRITICAL:
        return "warning"
    return "critical"


def _missing_severity(delta):
    if delta < MISSING_WARNING:
        return "stable"
    if delta < MISSING_CRITICAL:
        return "warning"
    return "critical"


def _worse(first, second):
    return first if _SEVERITY_ORDER[first] >= _SEVERITY_ORDER[second] else second


def _as_float_column(frame, col, label):
    try:
        return np.asarray(frame[col], dtype=float).ravel()
    except (TypeError, ValueError):
        raise ValueError(
            f"Column {col!r} in {label} is not numeric; "
            "DriftGuard currently supports numeric features only"
        ) from None


def drift_report(reference, current):
    """Compare every reference column against the same column in `current`.

    Returns per-feature PSI, KS statistic, missing rates and severity, the
    schema changes (`missing_columns` dropped from `current`, `extra_columns`
    new in `current`), plus an overall recommended action: RETRAIN if any
    feature is critical, MONITOR if any is warning or the schema gained a
    column, otherwise NO_ACTION.

    A dropped column does not abort the report: it is scored critical (the
    model can no longer be fed that feature) while the surviving features
    are still checked, so one upstream break cannot hide drift elsewhere.
    """
    if len(reference.columns) == 0 or len(reference) == 0:
        raise ValueError("reference must have at least one row and one column")
    if len(current) == 0:
        raise ValueError("current must have at least one row")
    missing_cols = [c for c in reference.columns if c not in current.columns]
    extra_cols = [c for c in current.columns if c not in reference.columns]

    report = {}
    for col in reference.columns:
        ref_raw = _as_float_column(reference, col, "reference")
        if col in missing_cols:
            report[col] = {
                "psi": None,
                "ks": None,
                "severity": "critical",
                "missing_rate_reference": round(
                    float(np.mean(~np.isfinite(ref_raw))), 4
                ),
                "missing_rate_current": 1.0,
            }
            continue
        cur_raw = _as_float_column(current, col, "current")
        ref_missing = float(np.mean(~np.isfinite(ref_raw)))
        cur_missing = float(np.mean(~np.isfinite(cur_raw)))
        ref, cur = _finite(ref_raw), _finite(cur_raw)
        if ref.size == 0:
            raise ValueError(f"reference column {col!r} has no finite values")

        if cur.size == 0:
            # Feature stopped arriving entirely: worst-case drift, not a crash.
            score, ks, level = None, None, "critical"
        else:
            score = psi(ref, cur)
            ks = float(ks_2samp(ref, cur).statistic)
            level = _worse(
                severity(score), _missing_severity(abs(cur_missing - ref_missing))
            )

        report[col] = {
            "psi": round(score, 4) if score is not None else None,
            "ks": round(ks, 4) if ks is not None else None,
            "severity": level,
            "missing_rate_reference": round(ref_missing, 4),
            "missing_rate_current": round(cur_missing, 4),
        }

    critical = [c for c, v in report.items() if v["severity"] == "critical"]
    warning = [c for c, v in report.items() if v["severity"] == "warning"]
    # A new column alone is not a reason to retrain (the model's features
    # are unchanged), but the pipeline changed, so it is worth a look. A
    # renamed column shows up as one missing + one extra and is critical
    # through the missing side.
    if critical:
        action = "RETRAIN"
    elif warning or extra_cols:
        action = "MONITOR"
    else:
        action = "NO_ACTION"
    return {
        "features": report,
        "critical_features": critical,
        "warning_features": warning,
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "recommended_action": action,
    }
