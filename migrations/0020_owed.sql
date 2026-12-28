-- What belt still owes the approval channel, kept so that it survives the bot being
-- down and belt restarting. Written in the same transaction as the change it reports.

-- A card's footer that has not been shown yet. Only the latest matters, so a newer one
-- replaces an older one. Null: the card shows what belt last asked it to.
ALTER TABLE approval_request ADD COLUMN card_owed jsonb;

-- Notices: a plan was cancelled, a run stopped at its limit, a plan started under a
-- grant. Always delivered, however late, with when the thing actually happened.
CREATE TABLE owed_notice (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id    bigint NOT NULL REFERENCES project (id),
    plan_id       bigint REFERENCES plan (id),
    body          jsonb NOT NULL,              -- the notice as it will be sent
    happened_at   timestamptz NOT NULL DEFAULT now(),
    delivered_at  timestamptz,
    attempts      integer NOT NULL DEFAULT 0,
    last_error    text
);
CREATE INDEX owed_notice_waiting_idx ON owed_notice (id) WHERE delivered_at IS NULL;

-- A pause question that has not been posted is a pending request with no message id.
-- Nothing new is needed for it.

-- What OpenRouter's listing said about a lot's route when the plan was asked for:
-- the precision its pinned provider serves at, where the listing says.
ALTER TABLE plan_lot ADD COLUMN route_seen jsonb;
