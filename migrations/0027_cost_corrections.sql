-- A cost belt had to assume (the answer was lost, or carried no usage) can later be
-- corrected from the provider's own total for the key. A correction is added beside the
-- response and never replaces it: the row keeps what was recorded at the time.
CREATE TABLE cost_correction (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    response_id      bigint NOT NULL REFERENCES response (id),
    original_usd     numeric,                     -- what the response says, for the record
    corrected_usd    numeric NOT NULL CHECK (corrected_usd >= 0),
    how_known        text NOT NULL,
    -- True when this figure is one response's share of a total and not its own cost.
    is_share         boolean NOT NULL,
    evidence         jsonb NOT NULL,
    request_id       text NOT NULL REFERENCES approval_request (id),  -- the tap behind it
    approved_by      text,
    approved_by_name text,
    approved_at      timestamptz NOT NULL
);
CREATE INDEX cost_correction_response_idx ON cost_correction (response_id, id DESC);

-- The one definition of what a response cost: its newest correction if it has one, else
-- what was recorded. Everything that adds up money uses this, so the cap, the grants,
-- the panel and the reports cannot disagree.
CREATE FUNCTION cost_now(r response) RETURNS numeric LANGUAGE sql STABLE AS $$
    SELECT COALESCE(
        (SELECT c.corrected_usd FROM cost_correction c
          WHERE c.response_id = r.id ORDER BY c.id DESC LIMIT 1),
        r.cost_usd::numeric)
$$;

-- Lowering a cost frees approved money, so it takes a person's tap: a fourth kind of
-- question. It is about a provider key and not about one project.
ALTER TABLE approval_request DROP CONSTRAINT approval_request_kind_check;
ALTER TABLE approval_request ADD CONSTRAINT approval_request_kind_check
    CHECK (kind IN ('plan', 'registration', 'pause', 'grant', 'correction'));
ALTER TABLE approval_request DROP CONSTRAINT approval_request_trigger_check;
ALTER TABLE approval_request ADD CONSTRAINT approval_request_trigger_check
    CHECK (trigger IN ('job_start', 'budget_checkpoint', 'protocol_registration',
                       'failures', 'hold_point', 'grant', 'under_grant', 'correction'));
ALTER TABLE approval_request ALTER COLUMN project_id DROP NOT NULL;
ALTER TABLE approval_request ADD CONSTRAINT approval_request_project
    CHECK ((kind = 'correction') = (project_id IS NULL));
