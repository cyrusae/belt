-- Log probabilities can be hundreds of times larger than the answers they describe, so
-- where they are kept and how much room they may take is part of what a plan approves.
ALTER TABLE plan_lot ADD COLUMN capture_store text
    CHECK (capture_store IN ('database', 'files'));
ALTER TABLE plan_lot ADD COLUMN storage_limit bigint CHECK (storage_limit > 0);  -- bytes

-- What each run has stored and has set aside room for, in bytes, so the limit can be
-- held without measuring every response again.
ALTER TABLE run ADD COLUMN stored_bytes bigint NOT NULL DEFAULT 0;
ALTER TABLE run ADD COLUMN reserved_bytes bigint NOT NULL DEFAULT 0;
