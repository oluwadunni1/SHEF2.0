-- The predictions table as v1 left it, so sql/ rebuilds the whole database from
-- an empty one (scripts/restore_db.py). 001 onwards assumed this table existed.
-- A no-op on the live database, where it already does.
CREATE TABLE IF NOT EXISTS predictions (
    id                bigserial PRIMARY KEY,
    target_timestamp  timestamptz      NOT NULL,
    predicted_at      timestamptz      NOT NULL DEFAULT now(),
    features          jsonb            NOT NULL,
    predicted_load_mw double precision NOT NULL,
    model_name        text             NOT NULL,
    model_version     text             NOT NULL,
    actual_load_mw    double precision,
    created_at        timestamptz      NOT NULL DEFAULT now(),
    CONSTRAINT uq_predictions_target_model UNIQUE (target_timestamp, model_version)
);

CREATE INDEX IF NOT EXISTS idx_predictions_backfill ON predictions (target_timestamp) WHERE actual_load_mw IS NULL;
CREATE INDEX IF NOT EXISTS idx_predictions_model_version_ts ON predictions (model_version, target_timestamp);

ALTER TABLE predictions ENABLE ROW LEVEL SECURITY;
