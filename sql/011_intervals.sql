-- 80% prediction intervals for the served forecast (shef.monitoring.intervals), written by
-- the monitoring step after each forecast. Rows are written once and never rewritten.
CREATE TABLE IF NOT EXISTS monitoring.intervals (
    target_timestamp  timestamptz NOT NULL,   -- UTC start of the target hour
    method            text        NOT NULL,   -- hourly_empirical
    issue_time_utc    timestamptz NOT NULL,   -- the served forecast's issue time
    point_mw          float8      NOT NULL,   -- the served forecast
    lower_mw          float8      NOT NULL,   -- P10
    upper_mw          float8      NOT NULL,   -- P90
    inputs            jsonb       NOT NULL,   -- quantiles used, pool size
    computed_at       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (target_timestamp, method)
);

ALTER TABLE monitoring.intervals ENABLE ROW LEVEL SECURITY;
GRANT SELECT ON monitoring.intervals TO dashboard_reader, monitor_writer, backup_reader;
GRANT INSERT ON monitoring.intervals TO monitor_writer;
CREATE POLICY dashboard_read ON monitoring.intervals FOR SELECT TO dashboard_reader USING (true);
CREATE POLICY monitor_read ON monitoring.intervals FOR SELECT TO monitor_writer USING (true);
CREATE POLICY monitor_insert ON monitoring.intervals FOR INSERT TO monitor_writer WITH CHECK (true);
CREATE POLICY backup_read ON monitoring.intervals FOR SELECT TO backup_reader USING (true);

-- Scored hours. `on_time` = written before the target day began (Central): the live
-- record; false for days replayed after the fact when intervals were added (2026-12-09).
CREATE OR REPLACE VIEW monitoring.v_intervals AS
SELECT i.method, i.target_timestamp, l.target_day, l.actual_load_mw, i.point_mw, i.lower_mw, i.upper_mw,
       l.actual_load_mw BETWEEN i.lower_mw AND i.upper_mw                      AS inside,
       l.actual_load_mw < i.lower_mw                                          AS below,
       (i.upper_mw - i.lower_mw) / i.point_mw * 100                           AS width_pct,
       i.computed_at < (l.target_day::timestamp AT TIME ZONE 'America/Chicago') AS on_time
FROM monitoring.intervals i
JOIN monitoring.v_live l ON l.target_timestamp = i.target_timestamp AND l.served_first
WHERE l.actual_load_mw IS NOT NULL;

-- scope 'record' = on-time rows only; 'all' adds replayed days. Target coverage 80%.
CREATE OR REPLACE VIEW monitoring.v_interval_summary AS
WITH s AS (
    SELECT 'record'::text AS scope, * FROM monitoring.v_intervals WHERE on_time
    UNION ALL
    SELECT 'all', * FROM monitoring.v_intervals
)
SELECT scope, method,
       count(*)                                      AS n_hours,
       count(DISTINCT target_day)                    AS n_days,
       min(target_day)                               AS first_day,
       max(target_day)                               AS last_day,
       avg(inside::int) * 100                        AS coverage_pct,
       avg(below::int) * 100                         AS below_pct,
       avg((NOT inside AND NOT below)::int) * 100    AS above_pct,
       avg(width_pct)                                AS width_pct
FROM s
GROUP BY scope, method;

GRANT SELECT ON monitoring.v_intervals, monitoring.v_interval_summary TO dashboard_reader, monitor_writer;
