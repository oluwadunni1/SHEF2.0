"""80% prediction intervals: hourly empirical quantiles, point in time."""
import numpy as np
import pandas as pd
import pytest

from shef.monitoring import intervals as iv

ISSUE = pd.Timestamp("2026-12-08 16:00", tz="UTC")      # 10:00 CST on 8 Dec


def scored(rel=lambda ts: 0.0, days=400):
    ts = pd.date_range(ISSUE - pd.Timedelta(days=days), ISSUE + pd.Timedelta(hours=40), freq="h", tz="UTC")
    p = np.full(len(ts), 10_000.0)
    return pd.DataFrame({"ts_utc": ts, "p": p, "y": [10_000.0 * (1 + rel(t)) for t in ts]})


def champion():
    ts = pd.date_range("2026-12-09 06:00", periods=24, freq="h", tz="UTC")   # 9 Dec, Central
    return pd.DataFrame({"ts_utc": ts, "p": 12_000.0})


def test_band_is_the_hours_own_p10_p90_of_relative_errors():
    rng = np.random.default_rng(0)
    errs = {}
    def rel(t):
        h = t.tz_convert("America/Chicago").hour
        return errs.setdefault(t, rng.normal(0, 0.10 if h == 7 else 0.02))
    out = {r["inputs"]["hour_ct"]: r for r in iv.build(scored(rel), champion(), ISSUE)}
    assert len(out) == 24
    w7 = out[7]["upper_mw"] - out[7]["lower_mw"]
    w15 = out[15]["upper_mw"] - out[15]["lower_mw"]
    assert w7 / 12_000 == pytest.approx(2 * 1.2816 * 0.10, rel=0.15)        # normal P10-P90 is 2.56 sd
    assert w15 / 12_000 == pytest.approx(2 * 1.2816 * 0.02, rel=0.15)
    assert out[7]["inputs"]["pool_hours"] == 24 * iv.POOL_DAYS                  # a year, not the 400 days given


def test_errors_after_the_load_cutoff_are_not_used():
    cutoff = ISSUE - pd.Timedelta(hours=1)
    clean = iv.build(scored(lambda t: 0.01), champion(), ISSUE)
    poisoned = iv.build(scored(lambda t: 5.0 if t + pd.Timedelta(hours=1) > cutoff else 0.01), champion(), ISSUE)
    assert [r["upper_mw"] for r in poisoned] == [r["upper_mw"] for r in clean]


def test_too_little_history_draws_no_band():
    assert iv.build(scored(days=60), champion(), ISSUE) == []
