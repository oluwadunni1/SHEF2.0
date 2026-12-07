"""
Shadow challengers: frozen post-processing of the champion's forecast, logged
daily next to it (monitoring.challengers) and never served. Each builds a live
record that the promotion gate can judge later.

The first two rules were fixed on 2026-10-28, hourly_bias on 2026-12-07, from
backtest analysis (FINDINGS / P9); none may be tuned on the live record it is
now accumulating:

  recent_median   p - K * median(known errors of the served model, last 7 days)
                  backtest 3.79 -> 3.56 MAPE, peak 3.35 -> 2.66
  stack_ercot     STACK_OURS * p + STACK_ERCOT * ERCOT's 09:30 forecast
                  walk-forward 2.73 vs ERCOT 2.78; falls back to p where ERCOT is missing
  hourly_bias     p * (1 + K * mean(y/p - 1) of the same Central hour of day, last 7 days known)
                  the bias is not one number: in backtests the model runs high in the
                  afternoon and low overnight. Chosen on the cv folds from 24 variants
                  fixed in advance (window 7/14/28 d, K 0.5/1, by hour or not, D-1
                  morning or not), then this function run on the cached baseline
                  predictions: cv 4.19 -> 3.91 MAPE (day-bootstrap gain CI 0.22-0.33),
                  peak 2.99 -> 2.88; rolling 3.54 -> 3.43 (CI 0.05-0.17), peak 2.54 ->
                  2.45, which passes the harness rule (and so earns a shadow record, not
                  serving). One number per day instead of per hour gained nothing on
                  rolling. Replayed on live days 2026-10-19..11-03: 3.31 -> 3.27 MAPE,
                  bias -1.79% -> -0.87%.

Point in time like the model itself: an error is "known" at issue time only if
its hour ended by the load cutoff (issue - 1 h); ERCOT's forecast is the latest
publish at or before issue time (monitoring.ercot_forecast).
"""
from __future__ import annotations

from datetime import date

import pandas as pd

PREREGISTERED_FROM = {"recent_median": date(2026, 10, 29),   # first target day issued after
                      "stack_ercot": date(2026, 10, 29),     # each rule was frozen (the
                      "hourly_bias": date(2026, 12, 8)}      # v_challengers view repeats these)
K = 0.5
WINDOW = pd.Timedelta(days=7)
MIN_KNOWN = 72
STACK_OURS, STACK_ERCOT = 0.31, 0.70
HOUR = pd.Timedelta(hours=1)


def known(history: pd.DataFrame, issue: pd.Timestamp) -> pd.DataFrame:
    """history: ts_utc, p, y, err (served model hours with an actual). Hours knowable at `issue`."""
    cutoff = issue - HOUR
    end = history["ts_utc"] + HOUR
    return history[(end <= cutoff) & (end > cutoff - WINDOW)]


def known_errors(history: pd.DataFrame, issue: pd.Timestamp) -> pd.Series:
    return known(history, issue)["err"]


def recent_median(history: pd.DataFrame, champion: pd.DataFrame, issue: pd.Timestamp) -> list[dict]:
    known = known_errors(history, issue)
    if len(known) < MIN_KNOWN:
        return []
    corr = float(known.median())
    return [{"target_timestamp": r.ts_utc, "challenger": "recent_median", "issue_time_utc": issue,
             "predicted_load_mw": r.p - K * corr, "champion_mw": r.p,
             "inputs": {"k": K, "median_err_mw": corr, "known_hours": int(len(known))}}
            for r in champion.itertuples(index=False)]


def stack_ercot(champion: pd.DataFrame, ercot: pd.Series, issue: pd.Timestamp) -> list[dict]:
    """ercot: forecast_mw indexed by ts_utc (may be empty or partial)."""
    out = []
    for r in champion.itertuples(index=False):
        e = ercot.get(r.ts_utc)
        if e is None or pd.isna(e):
            pred, inputs = r.p, {"fallback": "no ERCOT forecast at issue time"}
        else:
            pred, inputs = STACK_OURS * r.p + STACK_ERCOT * float(e), {"ercot_mw": float(e)}
        out.append({"target_timestamp": r.ts_utc, "challenger": "stack_ercot", "issue_time_utc": issue,
                    "predicted_load_mw": pred, "champion_mw": r.p,
                    "inputs": {"w_ours": STACK_OURS, "w_ercot": STACK_ERCOT, **inputs}})
    return out


def central_hour(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert("America/Chicago").dt.hour


def hourly_bias(history: pd.DataFrame, champion: pd.DataFrame, issue: pd.Timestamp) -> list[dict]:
    """Scale each target hour by K times the mean relative error of that Central hour of day over
    the known window; an hour of day with no known error takes the window's overall mean."""
    k = known(history, issue)
    if len(k) < MIN_KNOWN:
        return []
    r = k["y"] / k["p"] - 1
    hour = central_hour(k["ts_utc"]).to_numpy()
    by_hour, overall = r.groupby(hour).mean(), float(r.mean())
    out = []
    for ts, p, h in zip(champion["ts_utc"], champion["p"], central_hour(champion["ts_utc"])):
        m = float(by_hour.get(h, overall))
        out.append({"target_timestamp": ts, "challenger": "hourly_bias", "issue_time_utc": issue,
                    "predicted_load_mw": p * (1 + K * m), "champion_mw": p,
                    "inputs": {"k": K, "hour_ct": int(h), "mean_rel_err": m,
                               "hour_known": int((hour == h).sum()), "known_hours": int(len(k))}})
    return out


def build(live: pd.DataFrame, ercot: pd.Series, target_day: date) -> list[dict]:
    """live: served-first live rows (ts_utc, target_day, issue_time_utc, served_as, p, y).
    Challenger rows for target_day, or [] if the champion's model forecast is not there."""
    champion = live[(live["target_day"] == target_day) & (live["served_as"] == "model")]
    if champion.empty:
        return []
    issue = champion["issue_time_utc"].iloc[0]
    scored = live[(live["served_as"] == "model") & live["y"].notna()]
    history = pd.DataFrame({"ts_utc": scored["ts_utc"], "p": scored["p"], "y": scored["y"],
                            "err": scored["p"] - scored["y"]})
    champion = champion[["ts_utc", "p"]]
    return (recent_median(history, champion, issue) + stack_ercot(champion, ercot, issue)
            + hourly_bias(history, champion, issue))
