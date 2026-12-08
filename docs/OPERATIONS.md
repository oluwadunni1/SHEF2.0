# Operations

How SHEF runs every day, how it fails, and how to deploy it. Back to the [README](../README.md).

## The daily loop

| When (America/Chicago) | What |
|---|---|
| **10:05** | EventBridge Scheduler dispatches the `daily` workflow (retries on delivery failure). |
| 10:06 | `daily` snapshots the Open-Meteo forecast to DVC, forecasts tomorrow through the API from that snapshot, fills in actual load for earlier days, runs monitoring, and rebuilds the dashboard. |
| **13:00** | EventBridge asks the API (`GET /logged`) whether all of tomorrow's 23–25 hours exist. If not: an email alert first, then a catch-up dispatch. |
| 11:37, 17:37 CDT | GitHub cron backups. They find tomorrow already logged and exit. |
| 15:17, 18:47 CDT | `watchdog` (GitHub, no AWS) asks Supabase whether tomorrow is logged. |

Defined in [`.github/workflows/daily.yml`](../.github/workflows/daily.yml), [`watchdog.yml`](../.github/workflows/watchdog.yml) and [`infra/scheduler.yaml`](../infra/scheduler.yaml).

**Run modes**, decided at run time on the Central clock:

| Mode | When | Does |
|---|---|---|
| `issue` | 10:xx | the normal forecast |
| `catchup` | 11:00–23:59 | still forecasts; load is still cut at 10:00, only the weather is later |
| `skip` | before 10:00, or tomorrow already logged | nothing; checked first via a read-only role, so duplicate triggers cost no API quota |
| `dry` | manual | snapshot without storing, signed `/health`, log nothing |

## Why EventBridge, not GitHub cron

GitHub cron is best-effort. In the first live days it dropped 2026-10-12 entirely and ran 2026-10-13's slots 5.5–6.5 hours late. Every run was green and nothing was forecast, because late runs correctly skipped. Two lessons:

1. **The clock moved** to EventBridge Scheduler: time-zone aware (no DST arithmetic), with retries and a dead-letter email.
2. **Check the output, not the job.** The 13:00 check asks the API whether the forecast exists, which catches every failure mode upstream of it.

Full write-up: [FINDINGS §11](../audit/FINDINGS.md).

## Alerts

| Failure | Signal |
|---|---|
| Trigger can't reach GitHub | Lambda retries twice, then SNS email |
| Forecast missing at 13:00 | SNS email, then an automatic catch-up run |
| Run fails, serves the baseline fallback, or monitoring fails quietly | GitHub issue labelled `ops-alert` (one per day; later failures comment on it) |
| Dashboard build fails | same `ops-alert` issue |
| Forecast still missing mid-afternoon, for any reason, including AWS itself being gone | `watchdog` opens an `ops-alert` issue that @mentions the owner (GitHub emails it), then dispatches a catch-up |
| Supabase unreachable (the free tier pauses idle projects) | `watchdog` opens its own `ops-alert` issue |
| Weekly backup fails, or a table lost rows since the last one | `backup` opens an `ops-alert` issue; the last good copy is kept |
| The latest backup does not restore exactly (monthly) | `restore-test` opens an `ops-alert` issue |

Every alarm above the `watchdog` rows lives in the AWS account. When that account was closed in Nov 2026, forecasting stopped from 5 Nov to 6 Dec and none of them fired; the watchdog runs entirely on GitHub and Supabase for that reason.

## Backups

The live forecast record cannot be regenerated, and the Supabase free tier keeps no backups we can restore. Every Sunday the `backup` workflow ([`backup.yml`](../.github/workflows/backup.yml)) copies every table to `data/backup/<schema>.<table>.parquet` as the read-only `backup_reader`, checks each file against the database count, versions the folder with DVC on R2 and commits `data/backup.dvc` with a manifest of row counts ([`data/reports/backup_manifest.json`](../data/reports/backup_manifest.json)). Tables only grow, so a table with fewer rows than last week stops the run before anything is overwritten.

To restore a week into a new, empty database: `git checkout <commit> -- data/backup.dvc`, `uv run dvc pull data/backup.dvc`, then `uv run python scripts/restore_db.py --target <postgres login of the new database>`. It applies `sql/` from scratch (`000_base.sql` creates the table the later files alter), loads every table, moves the id sequences on, and fails unless every table equals the backup row for row and every monitoring view answers. It refuses a target that already holds predictions, or the live database's host. Then create the role logins with `scripts/set_role_login.py`.

The `restore-test` workflow ([`restore_test.yml`](../.github/workflows/restore_test.yml)) does exactly this on the 2nd of every month, into a throwaway Postgres on the runner, and opens an `ops-alert` issue if it fails. First runs, 2026-12-08: the 2026-12-07 backup restored on Postgres 16 locally and 17 on the runner, 9 tables equal, 13 views answering; a one-value change was detected. The first CI run reported a mismatch and still passed, because `| tee` hid the exit code: the backup and restore steps now run with `shell: bash` (`-eo pipefail`).

## Security

- **No long-lived cloud keys.** GitHub Actions assumes AWS roles through OIDC, with trust pinned to the repository's immutable owner and repo ids. Deploying and forecasting use separate roles. R2 keys (for DVC) are only given to DVC steps and never share an environment with AWS credentials.
- **Signed API.** The Lambda Function URL uses `AWS_IAM` auth: unsigned requests get `403`. The deploy workflow checks both cases after every deploy.
- **Least privilege in Postgres.** Each component logs in as its own role. Every role was probed, inside a rolled-back transaction, for what it can and cannot do:

  | Role | Used by | Can | Cannot |
  |---|---|---|---|
  | `api_writer` | Lambda | insert forecasts, fill `actual_load_mw` | read features, delete, change a forecast, touch backtest rows (row-level security) |
  | `monitor_writer` | daily monitoring | write monitoring tables, read monitoring views | read or write `predictions` |
  | `dashboard_reader` | dashboard build, run-mode check | read monitoring views | write anything, read `predictions` directly |
  | `backup_reader` | weekly backup | read every table, backtest rows included | write anything |

  The `postgres` login is used only for migrations, from a laptop.

## Serving

- **One model version per image.** `deploy-api` pulls the `@champion` version from MLflow, bakes it into the container, tests it under the Lambda runtime emulator, deploys, then smoke-tests `/health` and `/logged` with signed requests.
- **Validated boundary.** The API accepts only a full Central day (23–25 rows, the 10:00 issue time, the archived weather model, physical bounds, no unknown fields) and derives fitted features itself from the bundle shipped with the model.
- **Everything logged.** Each hour is stored with its exact model inputs, issue time, lead time, weather model and MLflow run id, so any forecast can be replayed.
- **Forecast gate.** If any target hour lacks forecast temperature, the baseline is served and labelled `status: fallback`, and the run fails loudly. (A model trained on observed weather has never seen a missing value; in a 2024 archive gap it was 30–60% wrong.)

## Deploying

1. Run `infra/bootstrap.yaml` once in AWS CloudShell (OIDC provider, roles, ECR).
2. Apply `sql/` with `scripts/db_migrate.py`, and create the four role logins with `scripts/set_role_login.py` (it stores each as a GitHub secret).
3. Run the `deploy-api` workflow (input: a model version, or `champion`).
4. In CloudShell: store a fine-grained GitHub token (this repo only, Actions read/write) as the SSM SecureString `/shef2/github-dispatch-token`, deploy `infra/scheduler.yaml` as stack `shef2-scheduler`, and confirm the SNS subscription email.
5. The `daily` workflow then runs at 10:05 Central.
