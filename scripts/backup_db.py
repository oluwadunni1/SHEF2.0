"""
backup_db.py — copy every Supabase table to data/backup/<schema>.<table>.parquet,
which the weekly `backup` workflow versions with DVC on R2.

The live forecast record cannot be regenerated, and the free tier keeps no
backups we can restore, so this is the only copy outside Supabase. Reads with
the backup_reader login (BACKUP_DATABASE_URL), which can read every table and
write nothing. Each file is read back and checked against the database count.

Tables only grow. If one has fewer rows than in the previous backup
(data/reports/backup_manifest.json), nothing is overwritten and the script
fails, so the last good copy stays the current DVC version.

    uv run --env-file .env python scripts/backup_db.py [--allow-shrink]

Restore: read each parquet with pandas and insert it as the postgres login;
jsonb columns are stored as JSON text.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg

from shef.config import ROOT

OUT = ROOT / "data" / "backup"
MANIFEST = ROOT / "data" / "reports" / "backup_manifest.json"
TABLES = """SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relkind = 'r' AND n.nspname IN ('public', 'monitoring') ORDER BY 1, 2"""


def dump(conn, schema: str, table: str) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(f'SELECT * FROM "{schema}"."{table}"')
        cols = [d.name for d in cur.description]
        jsonb = {d.name for d in cur.description if d.type_code == 3802}     # jsonb oid
        rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=cols)
    for c in jsonb:
        df[c] = df[c].map(lambda v: None if v is None else json.dumps(v))
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--allow-shrink", action="store_true", help="overwrite even if a table lost rows")
    args = p.parse_args()

    tables = {}
    with psycopg.connect(os.environ["BACKUP_DATABASE_URL"], prepare_threshold=None, connect_timeout=30,
                         keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=3) as conn:
        conn.read_only = True
        for schema, table in conn.execute(TABLES).fetchall():
            tables[f"{schema}.{table}"] = dump(conn, schema, table)
        counts = {name: conn.execute(f'SELECT count(*) FROM {name}').fetchone()[0] for name in tables}

    for name, df in tables.items():
        if len(df) != counts[name]:
            sys.exit(f"{name}: dumped {len(df)} rows but the table has {counts[name]}")

    before = json.loads(MANIFEST.read_text())["rows"] if MANIFEST.exists() else {}
    shrunk = {n: (before[n], counts.get(n, 0)) for n in before if counts.get(n, 0) < before[n]}
    for name, (was, now) in shrunk.items():
        print(f"{name}: {was} -> {now} rows (fewer than the last backup)")
    if shrunk and not args.allow_shrink:
        sys.exit("refusing to overwrite the last backup; check the database, or rerun with --allow-shrink")

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.parquet"):
        if old.stem not in tables:
            old.unlink()
    for name, df in tables.items():
        path = OUT / f"{name}.parquet"
        df.to_parquet(path, index=False)
        back = pd.read_parquet(path)
        if len(back) != len(df) or list(back.columns) != list(df.columns):
            sys.exit(f"{name}: parquet read-back does not match")
        print(f"{name:<28} {len(df):>7,} rows  {path.stat().st_size / 1e6:6.2f} MB")

    live = tables["public.predictions"]
    live = live[~live["model_version"].str.startswith("backtest")]
    MANIFEST.write_text(json.dumps({
        "taken_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "rows": counts,
        "live_predictions": len(live),
        "newest_live_target": None if live.empty else pd.Timestamp(live["target_timestamp"].max()).isoformat(),
    }, indent=2) + "\n")
    print(f"manifest: {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
