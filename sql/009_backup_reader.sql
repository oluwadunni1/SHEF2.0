-- The weekly backup (scripts/backup_db.py) copies every table to DVC on R2:
-- the live forecast record cannot be regenerated, and the free tier keeps no
-- backups we can restore. It gets its own login that can read every table,
-- backtest rows included, and write nothing.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'backup_reader') THEN
        CREATE ROLE backup_reader NOLOGIN;
    END IF;
END $$;

GRANT USAGE ON SCHEMA public, monitoring TO backup_reader;
GRANT SELECT ON predictions, schema_migrations TO backup_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA monitoring TO backup_reader;

CREATE POLICY backup_read ON predictions FOR SELECT TO backup_reader USING (true);
CREATE POLICY backup_read ON schema_migrations FOR SELECT TO backup_reader USING (true);
CREATE POLICY backup_read ON monitoring.api_usage FOR SELECT TO backup_reader USING (true);
CREATE POLICY backup_read ON monitoring.challengers FOR SELECT TO backup_reader USING (true);
CREATE POLICY backup_read ON monitoring.drift FOR SELECT TO backup_reader USING (true);
CREATE POLICY backup_read ON monitoring.ercot_forecast FOR SELECT TO backup_reader USING (true);
CREATE POLICY backup_read ON monitoring.load_latency FOR SELECT TO backup_reader USING (true);
CREATE POLICY backup_read ON monitoring.promotions FOR SELECT TO backup_reader USING (true);
CREATE POLICY backup_read ON monitoring.weather_checks FOR SELECT TO backup_reader USING (true);
