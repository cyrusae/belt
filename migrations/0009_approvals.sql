-- Plans and approvals (Notion: Approval layer).
--
-- A plan is the approval target: a set of lots, an allocation for each, and a total
-- ceiling. Its hash covers all three. An approval exists only as a row here, written when
-- the approval bot forwards a tap; nothing an agent can call sets status to 'approved'.

CREATE TABLE plan (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id     bigint NOT NULL REFERENCES project (id),
    content_hash   text NOT NULL,
    ceiling_usd    numeric(12, 4) NOT NULL CHECK (ceiling_usd >= 0),
    funding_source text,
    status         text NOT NULL DEFAULT 'draft' CHECK (status IN
                   ('draft', 'pending', 'approved', 'paused', 'denied', 'expired',
                    'superseded', 'cancelled')),
    supersedes_id  bigint REFERENCES plan (id),
    requester      jsonb NOT NULL DEFAULT '{}',
    note           text,                     -- agent-written; shown as such
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (project_id, content_hash)
);

CREATE TABLE plan_lot (
    plan_id         bigint NOT NULL REFERENCES plan (id),
    lot_id          bigint NOT NULL REFERENCES lot (id),
    -- The lot's share of the ceiling. Going past it is a checkpoint even if the plan has room.
    allocation_usd  numeric(12, 4) NOT NULL CHECK (allocation_usd >= 0),
    depends_on      bigint[] NOT NULL DEFAULT '{}',   -- lot ids that must seal first
    hold_after      boolean NOT NULL DEFAULT false,   -- stop for a look once this lot seals
    PRIMARY KEY (plan_id, lot_id)
);
CREATE INDEX plan_lot_lot_idx ON plan_lot (lot_id);

CREATE TABLE approval_request (
    id              text PRIMARY KEY,         -- travels in the card's buttons
    project_id      bigint NOT NULL REFERENCES project (id),
    kind            text NOT NULL CHECK (kind IN ('plan', 'registration')),
    trigger         text NOT NULL CHECK (trigger IN
                    ('job_start', 'budget_checkpoint', 'protocol_registration')),
    plan_id         bigint REFERENCES plan (id),
    protocol_id     bigint REFERENCES protocol (id),
    content_hash    text NOT NULL,            -- what the human was looking at
    status          text NOT NULL DEFAULT 'pending' CHECK (status IN
                    ('pending', 'approved', 'denied', 'expired', 'superseded', 'cancelled')),
    superseded_by   text REFERENCES approval_request (id),
    numbers         jsonb NOT NULL DEFAULT '{}',   -- the figures at request time
    rendered        jsonb NOT NULL,                -- the card exactly as sent
    amount_approved numeric(12, 4),                -- a ceiling, not a payment
    requester       jsonb NOT NULL DEFAULT '{}',
    requested_at    timestamptz NOT NULL DEFAULT now(),
    expires_at      timestamptz,
    decided_at      timestamptz,
    decided_via     text,
    approver        text,                          -- e.g. a Discord user id
    approver_name   text,
    note            text,
    channel_id      text,                          -- where the bot posted it
    message_id      text,
    thread_id       text,
    CHECK ((kind = 'plan') = (plan_id IS NOT NULL)),
    CHECK ((kind = 'registration') = (protocol_id IS NOT NULL))
);
CREATE INDEX approval_request_plan_idx ON approval_request (plan_id);

-- Every tap that reached belt, including the ones that changed nothing.
CREATE TABLE approval_tap (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id   text NOT NULL,               -- not a foreign key: unknown ids are logged too
    hash_prefix  text NOT NULL,
    action       text NOT NULL,
    user_id      text NOT NULL,
    user_name    text,
    tapped_at    timestamptz NOT NULL,
    received_at  timestamptz NOT NULL DEFAULT now(),
    result       text NOT NULL                -- applied | stale | repeat | unknown | not_allowed
);

ALTER TABLE protocol ADD COLUMN proposed_label text;

-- The plan a run draws on. Spend against an allocation counts only that plan's runs.
ALTER TABLE run ADD COLUMN plan_id bigint REFERENCES plan (id);
