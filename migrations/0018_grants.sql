-- Grants: a standing approval for small scratch work.
--
-- A person approves "up to this much, for this client, under this scratch protocol, until
-- this time, no lot above this size". Plans that fit start without a card of their own,
-- and each one is announced. Everything else about a plan is unchanged: its lots still
-- have allocations, and the runner still checks them before every request.
CREATE TABLE spend_grant (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id       bigint NOT NULL REFERENCES project (id),
    protocol_id      bigint NOT NULL REFERENCES protocol (id),
    client           text NOT NULL,              -- the only token that may use it
    ceiling_usd      numeric(12, 4) NOT NULL CHECK (ceiling_usd > 0),
    per_lot_usd      numeric(12, 4) NOT NULL CHECK (per_lot_usd > 0),
    per_lot_requests integer CHECK (per_lot_requests > 0),
    funding_source   text NOT NULL,
    expires_at       timestamptz NOT NULL,
    status           text NOT NULL DEFAULT 'pending' CHECK (status IN
                     ('pending', 'approved', 'denied', 'expired', 'revoked')),
    content_hash     text NOT NULL,
    requester        jsonb NOT NULL DEFAULT '{}',
    note             text NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE plan ADD COLUMN grant_id bigint REFERENCES spend_grant (id);
CREATE INDEX plan_grant_idx ON plan (grant_id) WHERE grant_id IS NOT NULL;

ALTER TABLE approval_request ADD COLUMN grant_id bigint REFERENCES spend_grant (id);
ALTER TABLE approval_request DROP CONSTRAINT approval_request_kind_check;
ALTER TABLE approval_request ADD CONSTRAINT approval_request_kind_check
    CHECK (kind IN ('plan', 'registration', 'pause', 'grant'));
ALTER TABLE approval_request DROP CONSTRAINT approval_request_trigger_check;
ALTER TABLE approval_request ADD CONSTRAINT approval_request_trigger_check
    CHECK (trigger IN ('job_start', 'budget_checkpoint', 'protocol_registration',
                       'failures', 'hold_point', 'grant', 'under_grant'));
ALTER TABLE approval_request ADD CONSTRAINT approval_request_grant
    CHECK ((kind = 'grant') = (grant_id IS NOT NULL));
