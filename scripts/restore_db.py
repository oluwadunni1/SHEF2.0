"""
restore_db.py — rebuild the database from a backup (data/backup, scripts/backup_db.py)
into an EMPTY Postgres, then prove the copy is exact.

    uv run python scripts/restore_db.py --target postgresql://...   # or RESTORE_DATABASE_URL

1. apply sql/ from scratch (db_migrate.migrate)
2. load every parquet file into its table, then move each id sequence past the max id
   (schema_migrations instead keeps the migrations just applied, which must cover the backup's)
3. dump every table again with backup_db.dump and require it to equal the parquet
   file row for row, check the counts against data/reports/backup_manifest.json,
   and query every monitoring view

The monthly `restore-test` workflow runs this against a throwaway Postgres, so a
backup that cannot be restored is found before it is needed. For a real
restore, point --target at the new Supabase project's postgres login.

Refuses any target that already holds predictions, and any target whose host is
the live database's (DATABASE_URL), so it cannot overwrite production.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from urllib.parse import urlparse

import pandas as pd
import psycopg

from backup_db import MANIFEST, OUT, dump
from db_migrate import migrate, predictions

# Supabase has these roles already; a plain Postgres needs them for 002's REVOKE.
SUPABASE_ROLES = ("anon", "authenticated")
MIGRATIONS = "public.schema_migrations"


def host(url: str | None) -> str | None:
    return urlparse(url).hostname if url else None


def frame(df: pd.DataFrame) -> pd.DataFrame:
    """Order rows and columns so two copies of a table compare equal. Timestamps are compared in
    UTC: Postgres 17 labels its zone Etc/UTC, the backup UTC, for the same instants."""
    df = df.sort_index(axis=1).copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_convert("UTC")
    return df.sort_values(list(df.columns), ignore_index=True, key=lambda s: s.astype(str))


def differences(want: pd.DataFrame, got: pd.DataFrame) -> list[str]:
    """Columns where the restored table differs from the backup, with the first differing value."""
    if len(want) != len(got):
        return [f"{len(want)} rows in the backup, {len(got)} restored"]
    w, g = frame(want), frame(got[want.columns])
    out = []
    for c in w.columns:
        if w[c].dtype != g[c].dtype:
            out.append(f"{c}: dtype {w[c].dtype} in the backup, {g[c].dtype} restored")
        elif not w[c].equals(g[c]):
            i = (w[c] != g[c]).to_numpy().nonzero()[0][0]
            out.append(f"{c}: row {i} {w[c].iloc[i]!r} in the backup, {g[c].iloc[i]!r} restored")
    return out


def load(conn, name: str, df: pd.DataFrame) -> None:
    schema, table = name.split(".")
    cols = ", ".join(f'"{c}"' for c in df.columns)
    rows = df.astype(object).where(df.notna(), None).itertuples(index=False, name=None)
    with conn.cursor() as cur:
        cur.execute(f'TRUNCATE "{schema}"."{table}"')
        with cur.copy(f'COPY "{schema}"."{table}" ({cols}) FROM STDIN') as copy:
            for r in rows:
                copy.write_row(r)
        for (col,) in cur.execute(
                """SELECT column_name FROM information_schema.columns WHERE table_schema = %s
                   AND table_name = %s AND column_default LIKE 'nextval(%%'""", (schema, table)).fetchall():
            cur.execute(f"""SELECT setval(pg_get_serial_sequence('"{schema}"."{table}"', '{col}'),
                            coalesce(max("{col}"), 0) + 1, false) FROM "{schema}"."{table}" """)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target", default=os.environ.get("RESTORE_DATABASE_URL"))
    args = p.parse_args()
    if not args.target:
        sys.exit("no target: pass --target or set RESTORE_DATABASE_URL")
    if host(args.target) == host(os.environ.get("DATABASE_URL")):
        sys.exit(f"refusing: {host(args.target)} is the live database")

    files = {f.stem: f for f in sorted(OUT.glob("*.parquet"))}
    if not files:
        sys.exit(f"no backup in {OUT}; run `uv run dvc pull data/backup.dvc` first")
    manifest = json.loads(MANIFEST.read_text())["rows"]
    if set(files) != set(manifest):
        sys.exit(f"backup files {sorted(files)} do not match the manifest {sorted(manifest)}")

    with psycopg.connect(args.target, prepare_threshold=None, connect_timeout=30) as conn:
        if predictions(conn):
            sys.exit("refusing: the target already holds predictions")
        for role in SUPABASE_ROLES:
            if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone():
                conn.execute(f"CREATE ROLE {role} NOLOGIN")
        migrate(conn)
        conn.commit()

        with conn.transaction():
            for name, f in files.items():
                if name != MIGRATIONS:
                    load(conn, name, pd.read_parquet(f))

        # schema_migrations keeps what migrate() just applied (the sql/ of this checkout),
        # so a later db_migrate does not re-run files; it must cover every file the backup lists.
        applied = {r[0] for r in conn.execute("SELECT name FROM schema_migrations")}
        missing = set(pd.read_parquet(files[MIGRATIONS])["name"]) - applied

        bad = []
        for name, f in files.items():
            if name == MIGRATIONS:
                print(f"{name:<28} {len(applied):>7,} rows  {'ok' if not missing else 'MISSING ' + str(sorted(missing))}")
                continue
            want, got = pd.read_parquet(f), dump(conn, *name.split("."))
            diff = differences(want, got) + ([] if len(want) == manifest[name] else
                                             [f"{len(want)} rows in the file, {manifest[name]} in the manifest"])
            print(f"{name:<28} {len(got):>7,} rows  {'ok' if not diff else 'MISMATCH'}")
            for d in diff:
                print(f"    {d}")
            if diff:
                bad.append(name)

        views = [r[0] for r in conn.execute(
            "SELECT table_name FROM information_schema.views WHERE table_schema = 'monitoring' ORDER BY 1")]
        for v in views:
            n = conn.execute(f"SELECT count(*) FROM monitoring.{v}").fetchone()[0]
            print(f"monitoring.{v:<23} {n:>7,} rows")
        live = conn.execute("SELECT count(*) FROM monitoring.v_live").fetchone()[0]

    if missing:
        bad.append(MIGRATIONS)
    if bad:
        sys.exit(f"restore does not match the backup: {', '.join(bad)}")
    if not live:
        sys.exit("restored, but monitoring.v_live is empty")
    print(f"restore ok: {len(files)} tables equal to the backup, {len(views)} views answer")


if __name__ == "__main__":
    main()
