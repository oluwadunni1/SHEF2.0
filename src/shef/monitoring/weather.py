"""
How good was the weather the model was actually served?

For every archived snapshot of the served model whose target day is old enough for
ERA5 to be final (ERA5_LAG_DAYS), compare the served temperature on the
target-day hours with:

    served_vs_era5             what was observed (reanalysis)
    served_vs_previous_day1    the training proxy for that same hour
                               (Previous Runs, same model, forecast 24 h earlier)

Shadow models archived in the same snapshot (SHADOW_MODELS) get the first
comparison too, as `<model>_vs_era5`, so a candidate serving model builds a
live record before anything switches.

The second comparison is why the snapshot archive exists: training used the
proxy because live forecasts were never archived. If the two differ, the
backtest overstated (or understated) live accuracy.

All series go through the same alignment (ts_utc = time - 1h) and population
weighting as training, so hours line up exactly.

served_vs_era5_cold_am repeats the first comparison on the cold-morning hours
alone (05-09 CT with ERA5 below COLD_AM_C), when the day has any: in backtests
the forecasts ran 1.2 C warm on winter peaks, half the model's cold-peak error
(FINDINGS 15a). It reuses the ERA5 series, so it costs no request.

Each issue date costs 2 Open-Meteo requests (all cities in one; ERA5 shared by the served
and shadow comparisons), down from 12 before 2026-12-09. After the Nov 2026 outage the
cron backups had kept archiving snapshots, so ~65 dates fell due at once: ~400
requests, 7 min locally and over the monitoring step's 10-min cap on GitHub,
where every timeout discarded the progress and the next run started over.
check() therefore takes a deadline and stops between dates, oldest first; the
caller stores what was scored and later runs pick up the rest.
"""
from __future__ import annotations

import functools
import time
from datetime import date, timedelta
from typing import Callable

import numpy as np
import pandas as pd

from shef.align import align_weather
from shef.config import CENTRAL_TZ, CITIES
from shef.serving.schema import PREVIOUS_WEATHER_MODEL, SERVED_WEATHER_MODEL, served_model_for
from shef.sources import openmeteo
from shef.timestamps import central_day_bounds
from shef.weather_weights import weight_cities

ERA5_LAG_DAYS = 7
COLD_AM_C, COLD_AM_HOURS = 5.0, range(5, 10)
# Archived alongside the served model; whichever of these was not served on an issue date is scored as shadow.
SHADOW_MODELS = [PREVIOUS_WEATHER_MODEL, SERVED_WEATHER_MODEL]


def is_served(snapshot: pd.DataFrame) -> pd.Series:
    """Rows of the model served on each row's issue date. Snapshots from before the model column
    existed were best_match (never served)."""
    model = snapshot["model"] if "model" in snapshot else pd.Series("best_match", index=snapshot.index)
    served = snapshot["issue_date_central"].map(lambda d: served_model_for(date.fromisoformat(str(d))))
    return model == served


def served_series(snapshot: pd.DataFrame, issue_date: date, model: str | None = None) -> pd.Series:
    """Weighted forecast temperature on the target day of one issue date, indexed by ts_utc:
    the served model's, or another archived model's."""
    rows = is_served(snapshot) if model is None else (snapshot["model"] == model if "model" in snapshot else False)
    snap = snapshot[(snapshot["issue_date_central"] == str(issue_date)) & rows]
    if snap.empty:
        return pd.Series(dtype=float)
    w = weight_cities(align_weather(snap, "forecast"), ["temp_c"]).set_index("ts_utc")["temp_c"]
    start, end = central_day_bounds(issue_date + timedelta(days=1))
    return w[(w.index >= start) & (w.index < end)]


def reference_series(source: str, day: date, model: str | None = None) -> pd.Series:
    """ERA5 ("archive") or the d1 proxy ("previous_runs", `model`) for one Central day."""
    model = model if source == "previous_runs" else None
    return _reference(source, day, model).copy()


@functools.lru_cache(maxsize=64)
def _reference(source: str, day: date, model: str | None) -> pd.Series:
    """One request for all cities; cached for the run, since the served and the shadow
    comparison of an issue date both need the same ERA5 day (2 requests a date, was 12)."""
    start, end = central_day_bounds(day)
    raw = openmeteo.fetch_cities(source, CITIES, start.date(), (end + pd.Timedelta(hours=1)).date(), model=model)
    if raw.empty:
        return pd.Series(dtype=float)
    col = "temp_c_d1" if source == "previous_runs" else "temp_c"
    w = weight_cities(align_weather(raw, source), [col]).set_index("ts_utc")[col]
    return w[(w.index >= start) & (w.index < end)]


def compare(served: pd.Series, ref: pd.Series) -> dict | None:
    both = pd.concat({"s": served, "r": ref}, axis=1).dropna()
    if len(both) < len(served) or both.empty:
        return None   # reference not complete for every served hour yet
    d = both["s"] - both["r"]
    return {"n_hours": int(len(d)), "mae": float(d.abs().mean()), "bias": float(d.mean()),
            "p95_abs": float(np.quantile(d.abs(), 0.95))}


def due_issue_dates(snapshot: pd.DataFrame, done: set[tuple[date, str]], today: date) -> list[date]:
    """Issue dates with a served snapshot, whose target day is ERA5-final, not yet scored for both comparisons."""
    has = is_served(snapshot)
    dates = sorted({date.fromisoformat(d) for d in snapshot.loc[has, "issue_date_central"].unique()})
    need = {"served_vs_era5", "served_vs_previous_day1"}
    return [d for d in dates
            if d + timedelta(days=1) <= today - timedelta(days=ERA5_LAG_DAYS)
            and not need <= {c for (dd, c) in done if dd == d}]


def due_shadow_dates(snapshot: pd.DataFrame, model: str, done: set[tuple[date, str]], today: date) -> list[date]:
    if "model" not in snapshot:
        return []
    dates = sorted({date.fromisoformat(d) for d in snapshot.loc[snapshot["model"] == model, "issue_date_central"].unique()})
    return [d for d in dates if served_model_for(d) != model
            and d + timedelta(days=1) <= today - timedelta(days=ERA5_LAG_DAYS)
            and (d, f"{model}_vs_era5") not in done]


def check(snapshot: pd.DataFrame, done: set[tuple[date, str]], today: date | None = None,
          deadline: float | None = None, log: Callable[[str], None] = lambda m: None) -> list[dict]:
    """Scored comparisons, oldest issue date first. With `deadline` (a time.monotonic() value),
    stops between dates once it has passed; the dates left over stay due for the next run."""
    today = today or pd.Timestamp.now(tz=CENTRAL_TZ).date()
    out = []
    work = [(d, None) for d in due_issue_dates(snapshot, done, today)]
    work += [(d, m) for m in SHADOW_MODELS for d in due_shadow_dates(snapshot, m, done, today)]
    work.sort(key=lambda w: w[0])
    for i, (d, model) in enumerate(work):
        if deadline is not None and time.monotonic() > deadline:
            log(f"  time budget reached: {len(work) - i} of {len(work)} date(s) left for later runs")
            break
        n = len(out)
        if model is None:
            out += _check_served(snapshot, done, d)
        else:
            fc = served_series(snapshot, d, model)
            if not fc.empty and (r := compare(fc, reference_series("archive", d + timedelta(days=1)))) is not None:
                out.append({"issue_date": d, "comparison": f"{model}_vs_era5", "variable": "temp_c", **r})
        log(f"  {d} {model or 'served'}: {len(out) - n} scored")
    return out


def _check_served(snapshot: pd.DataFrame, done: set[tuple[date, str]], d: date) -> list[dict]:
    out = []
    served = served_series(snapshot, d)
    for comparison, source in (("served_vs_era5", "archive"), ("served_vs_previous_day1", "previous_runs")):
        if (d, comparison) in done:
            continue
        ref = reference_series(source, d + timedelta(days=1), served_model_for(d))
        if (r := compare(served, ref)) is not None:
            out.append({"issue_date": d, "comparison": comparison, "variable": "temp_c", **r})
            if source == "archive" and (c := cold_morning(served, ref)) is not None:
                out.append({"issue_date": d, "comparison": "served_vs_era5_cold_am", "variable": "temp_c", **c})
    return out


def cold_morning(served: pd.Series, era5: pd.Series) -> dict | None:
    """compare() on the 05-09 CT hours whose observed temperature was below COLD_AM_C, or None."""
    hour = era5.index.tz_convert(CENTRAL_TZ).hour
    cold = era5[hour.isin(COLD_AM_HOURS) & (era5 < COLD_AM_C).to_numpy()]
    return compare(served.reindex(cold.index), cold) if len(cold) else None
