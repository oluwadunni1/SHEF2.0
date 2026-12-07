-- A third shadow challenger, hourly_bias (shef.monitoring.challengers), frozen
-- on 2026-12-07. Its record starts with target day 2026-12-08, so the
-- `preregistered` cut-off is now per challenger; the rest of the view is unchanged.
CREATE OR REPLACE VIEW monitoring.v_challengers AS
SELECT c.challenger, c.target_timestamp, l.target_day, c.issue_time_utc,
       l.actual_load_mw,
       c.champion_mw,
       c.predicted_load_mw                                                  AS challenger_mw,
       abs(c.champion_mw - l.actual_load_mw) / l.actual_load_mw * 100       AS champion_ape,
       abs(c.predicted_load_mw - l.actual_load_mw) / l.actual_load_mw * 100 AS challenger_ape,
       c.champion_mw - l.actual_load_mw                                     AS champion_err,
       c.predicted_load_mw - l.actual_load_mw                               AS challenger_err,
       c.computed_at < (l.target_day::timestamp AT TIME ZONE 'America/Chicago') AS shadow,
       l.target_day >= CASE c.challenger WHEN 'hourly_bias' THEN DATE '2026-12-08'
                                         ELSE DATE '2026-10-29' END        AS preregistered
FROM monitoring.challengers c
JOIN monitoring.v_live l ON l.target_timestamp = c.target_timestamp AND l.served_first
WHERE l.actual_load_mw IS NOT NULL;
