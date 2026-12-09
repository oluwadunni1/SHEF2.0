"""
80% prediction intervals for the served forecast (monitoring.intervals).

    lower, upper = p * (1 + P10, P90 of the relative errors y/p - 1 at the same Central hour)

over the last POOL_DAYS of scored hours (backtest holdout + live, forecast weather) known at
issue time. Chosen on 2026-12-09 from three methods fixed in advance, on the rolling suite
(Aug 2025 - Oct 2026, calibration = the year of out-of-sample errors before each retrain):

    method                    coverage  width  interval score  peak hours  monthly
    LightGBM quantile (P10/P90)   60.0%   7.5%       1,702 MW       60.7%   49-70%
    conformalised quantile        83.4%  11.9%       1,552 MW       89.3%   69-91%
    hourly empirical (this)       83.4%  11.9%       1,603 MW       92.4%   75-93%

The quantile models are overconfident because they train on observed weather and never see
the weather forecast's error. The two calibrated methods missed the pre-registered 77-83%
coverage band by 0.4 pts (too wide, not too narrow); this one was kept because it is steadier
month to month, holds at peaks, and needs no extra model. Live coverage decides
(monitoring.v_interval_summary). Computed by the monitoring step after each forecast, so the
API and its response are unchanged.

Point in time like the challengers: an error is known at issue time only if its hour ended by
the load cutoff (issue - 1 h).
"""
from __future__ import annotations

import pandas as pd

METHOD = "hourly_empirical"
ALPHA = 0.2                         # 80% interval: P10 .. P90
POOL_DAYS = 365
MIN_POOL = 24 * 90                  # a quarter of a year before any band is drawn
HOUR = pd.Timedelta(hours=1)


def pool(scored: pd.DataFrame, issue: pd.Timestamp) -> pd.DataFrame:
    """scored: ts_utc, p, y. Hours knowable at `issue`, the last POOL_DAYS of them."""
    cutoff = issue - HOUR
    end = scored["ts_utc"] + HOUR
    return scored[(end <= cutoff) & (end > cutoff - pd.Timedelta(days=POOL_DAYS))]


def build(scored: pd.DataFrame, champion: pd.DataFrame, issue: pd.Timestamp) -> list[dict]:
    """champion: ts_utc, p of one target day. One row per hour, or [] if the pool is too small."""
    k = pool(scored, issue)
    if len(k) < MIN_POOL:
        return []
    rel = k["y"] / k["p"] - 1
    hour = k["ts_utc"].dt.tz_convert("America/Chicago").dt.hour.to_numpy()
    q = rel.groupby(hour).quantile([ALPHA / 2, 1 - ALPHA / 2]).unstack()
    overall = rel.quantile([ALPHA / 2, 1 - ALPHA / 2]).to_numpy()
    out = []
    for ts, p in zip(champion["ts_utc"], champion["p"]):
        h = ts.tz_convert("America/Chicago").hour
        lo, hi = (q.loc[h].to_numpy() if h in q.index else overall)
        out.append({"target_timestamp": ts, "method": METHOD, "issue_time_utc": issue,
                    "point_mw": float(p), "lower_mw": float(p * (1 + lo)), "upper_mw": float(p * (1 + hi)),
                    "inputs": {"hour_ct": int(h), "q_lo": float(lo), "q_hi": float(hi),
                               "hour_n": int((hour == h).sum()), "pool_hours": int(len(k)),
                               "pool_from": k["ts_utc"].min().isoformat()}})
    return out
