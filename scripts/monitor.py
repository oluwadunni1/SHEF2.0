"""
monitor.py — daily monitoring after the forecast: weather-forecast error of
what was served, input drift, GridStatus publishing latency (from the
forecast's own load fetch), ERCOT's own forecast for tomorrow (benchmark;
only while the GridStatus quota has room), the quota itself, and the shadow
challengers derived from the champion's forecast (monitoring.challengers), and the
80% prediction interval around it (monitoring.intervals).
Writes to the monitoring schema with the monitor_writer login
(MONITOR_DATABASE_URL), which cannot touch predictions.

    uv run --env-file .env python scripts/monitor.py [--dry-run]

Best effort by design: the daily workflow runs it with continue-on-error, so a
monitoring hiccup never blocks or fails the forecast.
"""
from __future__ import annotations

import argparse
import faulthandler
import os
import time
from datetime import timedelta

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from shef import store
from shef.config import CENTRAL_TZ, REPORTS
from shef.monitoring import benchmark, challengers, drift, intervals, latency, weather
from shef.sources import gridstatus
from shef.timestamps import issue_time_utc

UPSERT_WEATHER = """
INSERT INTO monitoring.weather_checks (issue_date, comparison, variable, n_hours, mae, bias, p95_abs)
VALUES (%(issue_date)s, %(comparison)s, %(variable)s, %(n_hours)s, %(mae)s, %(bias)s, %(p95_abs)s)
ON CONFLICT (issue_date, comparison, variable) DO UPDATE
SET n_hours = EXCLUDED.n_hours, mae = EXCLUDED.mae, bias = EXCLUDED.bias, p95_abs = EXCLUDED.p95_abs, computed_at = now()
"""

INSERT_LATENCY = """
INSERT INTO monitoring.load_latency (observed_at, newest_interval_end, run_mode)
VALUES (%(observed_at)s, %(newest_interval_end)s, %(run_mode)s)
ON CONFLICT (observed_at) DO NOTHING
"""

UPSERT_DRIFT = """
INSERT INTO monitoring.drift (computed_on, feature, psi, status, ref_months, n_current)
VALUES (%(computed_on)s, %(feature)s, %(psi)s, %(status)s, %(ref_months)s, %(n_current)s)
ON CONFLICT (computed_on, feature) DO UPDATE
SET psi = EXCLUDED.psi, status = EXCLUDED.status, ref_months = EXCLUDED.ref_months,
    n_current = EXCLUDED.n_current, computed_at = now()
"""


# The weather check is the only part whose work grows with a backlog; it stops after this
# many seconds and its results are committed at once, so a long backlog drains over runs.
WEATHER_BUDGET_S = 240
# The step is capped at 10 min. If it is still running at 9, print every thread's stack,
# so a hang shows where it is instead of an empty log (as on 2026-12-06 and 12-07).
STACK_DUMP_AFTER_S = 540

# Every role already has the database's 2-min statement_timeout (the pooler ignores
# one sent at connect time). Keepalives cover the other way a query can hang: a
# connection that silently stops answering is dropped after ~1 min, not never.
KEEPALIVES = {"keepalives": 1, "keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 3}


def live_inputs(conn, days: int) -> pd.DataFrame:
    rows = conn.execute("""SELECT ts_utc, features FROM monitoring.v_live_inputs
                           WHERE ts_utc >= now() - make_interval(days => %s) ORDER BY ts_utc, model_version""",
                        (days + 2,)).fetchall()
    if not rows:
        return pd.DataFrame(columns=["ts_utc", *drift.FEATURES])
    df = pd.DataFrame([{"ts_utc": ts, **f} for ts, f in rows]).drop_duplicates("ts_utc")
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    cutoff = df["ts_utc"].max() - pd.Timedelta(days=days)
    return df[df["ts_utc"] > cutoff]


# ERCOT's forecast is fetched as published by each day's issue time, so a day missed (a failed
# run, an outage) can be filled in later with nothing it could not have known. Looking back a
# week covers a few missed runs without spending the quota on the distant past.
ERCOT_LOOKBACK_DAYS = 7


def ercot_days_due(conn, today) -> list:
    """Tomorrow, and recent live target days, whose issue time has passed and whose ERCOT
    forecast is not stored. Oldest first, so missed days are filled before stack_ercot is built."""
    tomorrow = today + timedelta(days=1)
    live = {d for (d,) in conn.execute("SELECT DISTINCT target_day FROM monitoring.v_live "
                                       "WHERE served_first AND target_day >= %s",
                                       (today - timedelta(days=ERCOT_LOOKBACK_DAYS),))}
    now = pd.Timestamp.now(tz="UTC")
    return sorted(d for d in (live | {tomorrow}) - benchmark.have_days(conn) if issue_time_utc(d) <= now)


INSERT_CHALLENGER = """
INSERT INTO monitoring.challengers
    (target_timestamp, challenger, issue_time_utc, predicted_load_mw, champion_mw, inputs)
VALUES (%(target_timestamp)s, %(challenger)s, %(issue_time_utc)s, %(predicted_load_mw)s, %(champion_mw)s, %(inputs)s)
ON CONFLICT (target_timestamp, challenger) DO NOTHING
"""


INSERT_INTERVAL = """
INSERT INTO monitoring.intervals
    (target_timestamp, method, issue_time_utc, point_mw, lower_mw, upper_mw, inputs)
VALUES (%(target_timestamp)s, %(method)s, %(issue_time_utc)s, %(point_mw)s, %(lower_mw)s, %(upper_mw)s, %(inputs)s)
ON CONFLICT (target_timestamp, method) DO NOTHING
"""


def interval_rows(conn) -> list[dict]:
    """80% bands for every live target day served by the model and not banded yet: tomorrow on a
    normal day; missed days after a gap, and the days before intervals existed (replayed, not on time)."""
    live = pd.DataFrame(conn.execute(
        """SELECT target_timestamp, target_day, issue_time_utc, predicted_load_mw FROM monitoring.v_live
           WHERE served_first AND served_as = 'model' ORDER BY target_timestamp""").fetchall(),
        columns=["ts_utc", "target_day", "issue_time_utc", "p"])
    if live.empty:
        return []
    have = {r[0] for r in conn.execute(
        """SELECT DISTINCT (target_timestamp AT TIME ZONE 'America/Chicago')::date FROM monitoring.intervals
           WHERE method = %s""", (intervals.METHOD,)).fetchall()}
    days = sorted(set(live["target_day"]) - have)
    if not days:
        return []
    scored = pd.DataFrame(conn.execute(
        """SELECT target_timestamp, predicted_load_mw, actual_load_mw FROM monitoring.v_scored
           WHERE served_first""").fetchall(), columns=["ts_utc", "p", "y"])
    scored["ts_utc"] = pd.to_datetime(scored["ts_utc"], utc=True)
    live["ts_utc"] = pd.to_datetime(live["ts_utc"], utc=True)
    live["issue_time_utc"] = pd.to_datetime(live["issue_time_utc"], utc=True)
    rows = []
    for day in days:
        champ = live[live["target_day"] == day]
        rows += intervals.build(scored, champ[["ts_utc", "p"]], champ["issue_time_utc"].iloc[0])
    return rows


def challenger_rows(conn, ercot_new: pd.DataFrame) -> list[dict]:
    """Rows for every (live target day, challenger) not logged yet: tomorrow on a normal day;
    missed days after a gap, and earlier days for a newly added challenger (replayed, so not 'shadow')."""
    live = pd.DataFrame(conn.execute(
        """SELECT target_timestamp, target_day, issue_time_utc, served_as, predicted_load_mw, actual_load_mw
           FROM monitoring.v_live WHERE served_first ORDER BY target_timestamp""").fetchall(),
        columns=["ts_utc", "target_day", "issue_time_utc", "served_as", "p", "y"])
    if live.empty:
        return []
    live["ts_utc"] = pd.to_datetime(live["ts_utc"], utc=True)
    live["issue_time_utc"] = pd.to_datetime(live["issue_time_utc"], utc=True)
    have = set(conn.execute("""SELECT DISTINCT (target_timestamp AT TIME ZONE 'America/Chicago')::date, challenger
                               FROM monitoring.challengers""").fetchall())
    names = {"recent_median", "stack_ercot", "hourly_bias"}
    ercot = pd.DataFrame(conn.execute("SELECT target_timestamp, forecast_mw FROM monitoring.ercot_forecast").fetchall(),
                         columns=["ts_utc", "forecast_mw"])
    if not ercot_new.empty:   # fetched this run, stored in the same transaction below
        ercot = pd.concat([ercot, ercot_new[["ts_utc", "forecast_mw"]]])
    ercot = ercot.assign(ts_utc=pd.to_datetime(ercot["ts_utc"], utc=True)).drop_duplicates("ts_utc", keep="last")
    ercot = ercot.set_index("ts_utc")["forecast_mw"]
    rows = []
    for day in sorted(d for d in set(live["target_day"]) if any((d, n) not in have for n in names)):
        rows += [r for r in challengers.build(live, ercot, day) if (day, r["challenger"]) not in have]
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    today = pd.Timestamp.now(tz=CENTRAL_TZ).date()
    faulthandler.dump_traceback_later(STACK_DUMP_AFTER_S, exit=False)

    with psycopg.connect(os.environ["MONITOR_DATABASE_URL"], prepare_threshold=None, connect_timeout=15,
                         **KEEPALIVES) as conn:
        done = {(d, c) for d, c in conn.execute("SELECT issue_date, comparison FROM monitoring.weather_checks")}
        snap = store.read("raw", "weather_fc_live")
        due = weather.due_issue_dates(snap, done, today)
        print(f"weather: {len(due)} issue date(s) due (target day >= {weather.ERA5_LAG_DAYS} days old)")
        checks = weather.check(snap, done, today, deadline=time.monotonic() + WEATHER_BUDGET_S, log=print)
        print(f"weather: {len(checks)} comparison(s) scored")
        for c in checks:
            print(f"  {c['issue_date']} {c['comparison']:<26} MAE {c['mae']:.2f} C  bias {c['bias']:+.2f}  p95 {c['p95_abs']:.2f}")
        if checks and not args.dry_run:
            for c in checks:
                conn.execute(UPSERT_WEATHER, c)
            conn.commit()   # kept even if a later part of the step fails or times out

        current = live_inputs(conn, drift.CURRENT_DAYS)
        results = drift.evaluate(drift.load_reference(REPORTS / "drift_reference.json"), current)
        if not results:
            print(f"drift: {len(current)} live hours, need {drift.MIN_CURRENT_HOURS}; skipped")
        for r in results:
            print(f"  drift {r['feature']:<26} PSI {r['psi']:.3f}  {r['status']}")

        gs = gridstatus.client()
        usage = gridstatus.usage(gs)
        fetched = []   # (issue time, ERCOT's forecast for that day)
        due = ercot_days_due(conn, today)
        if not due:
            print("ercot: nothing due (tomorrow stored, or its issue time not reached)")
        for day in due:
            issue = issue_time_utc(day)
            if not benchmark.can_spend(usage):
                print(f"ercot: {day} skipped to protect the quota ({usage['requests_used']}/{usage['requests_limit']} used)")
                continue
            f = gridstatus.fetch_ercot_forecast(day, issue, gs)
            usage = gridstatus.usage(gs)
            fetched.append((issue, f))
            late = "" if day == today + timedelta(days=1) else ", filled in late (still only publishes by issue time)"
            print(f"ercot: {len(f)} hours of ERCOT's forecast for {day} (published by {issue}{late})")
        ercot = pd.concat([f for _, f in fetched if not f.empty], ignore_index=True) if fetched else pd.DataFrame()
        print(f"gridstatus quota: {usage['requests_used']}/{usage['requests_limit']} requests, "
              f"{usage['rows_used']:,}/{usage['rows_limit']:,} rows this period")

        obs = latency.load()
        if obs:
            late, within = latency.bounds(obs)
            print(f"load latency: newest hour published within {within:.0f} min; next hour > {late:.0f} min late")

        # A challenger bug must not cost the day's other checks: write those, then fail the step.
        shadow, shadow_error = [], None
        try:
            shadow = challenger_rows(conn, ercot)
        except Exception as e:
            shadow_error = e
            conn.rollback()   # reads only so far; leaves the connection usable for the writes below
            print(f"challengers: FAILED ({type(e).__name__}: {e})")
        try:
            bands = interval_rows(conn)
        except Exception as e:
            bands = []
            shadow_error = shadow_error or e
            conn.rollback()
            print(f"intervals: FAILED ({type(e).__name__}: {e})")
        if bands:
            days = sorted({r["target_timestamp"].tz_convert(CENTRAL_TZ).date() for r in bands})
            width = sum((r["upper_mw"] - r["lower_mw"]) / r["point_mw"] for r in bands) / len(bands) * 100
            print(f"intervals: {len(bands)} hours for {days[0]}..{days[-1]} ({len(days)} day(s)), mean 80% width {width:.1f}%")
        else:
            print("intervals: nothing new")
        for name in ("recent_median", "stack_ercot", "hourly_bias"):
            mine = [r for r in shadow if r["challenger"] == name]
            if mine:
                days = sorted({r["target_timestamp"].tz_convert(CENTRAL_TZ).date() for r in mine})
                print(f"challenger {name}: {len(mine)} hours for {days[0]}..{days[-1]} ({len(days)} day(s))")
            else:
                print(f"challenger {name}: nothing new")

        if args.dry_run:
            print("dry run: nothing written")
            return
        with conn.transaction():
            for r in results:
                conn.execute(UPSERT_DRIFT, {**r, "computed_on": today})
            for issue, f in fetched:
                benchmark.store(conn, f, issue)
            benchmark.record_usage(conn, usage)
            if obs:
                conn.execute(INSERT_LATENCY, obs)
            for r in bands:
                conn.execute(INSERT_INTERVAL, {**r, "target_timestamp": r["target_timestamp"].to_pydatetime(),
                                               "issue_time_utc": r["issue_time_utc"].to_pydatetime(),
                                               "inputs": Jsonb(r["inputs"])})
            for r in shadow:
                conn.execute(INSERT_CHALLENGER, {**r, "target_timestamp": r["target_timestamp"].to_pydatetime(),
                                                 "issue_time_utc": r["issue_time_utc"].to_pydatetime(),
                                                 "inputs": Jsonb(r["inputs"])})
    if shadow_error:
        raise shadow_error


if __name__ == "__main__":
    main()
