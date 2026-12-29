-- Log probabilities can be hundreds of times larger than the answers they describe, so
-- where they are kept and how much room they may take is part of what a plan approves.
ALTER TABLE plan_lot ADD COLUMN IF NOT EXISTS capture_store text
    CHECK (capture_store IN ('database', 'files'));
ALTER TABLE plan_lot ADD COLUMN IF NOT EXISTS storage_limit bigint CHECK (storage_limit > 0);  -- bytes

-- What each run has stored and has set aside room for, in bytes, so the limit can be
-- held without measuring every response again.
ALTER TABLE run ADD COLUMN IF NOT EXISTS stored_bytes bigint NOT NULL DEFAULT 0;
ALTER TABLE run ADD COLUMN IF NOT EXISTS reserved_bytes bigint NOT NULL DEFAULT 0;

-- Room held for a request that is out, beside its money and tokens, so that it is given
-- back exactly when the answer lands or the request is written off.
ALTER TABLE in_flight ADD COLUMN IF NOT EXISTS nbytes bigint NOT NULL DEFAULT 0;

-- This file was first numbered 0025 and applied under that name on belt-dev only. Every
-- statement above is safe to run again, so that copy catches up without harm.
