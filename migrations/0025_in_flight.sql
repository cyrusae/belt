-- Which requests are out right now, and what was set aside for each. A row is written in
-- the transaction that sets the money aside, before the request is sent, and removed in
-- the one that stores its answer. If belt stops in between, the row is what is left: the
-- request may have been carried out and billed, so it is recorded as an error at its worst
-- case, the same as any other lost answer, and goes on counting against the approval.
CREATE TABLE in_flight (
    run_id       bigint NOT NULL REFERENCES run (id),
    request_id   bigint NOT NULL REFERENCES request (id),
    worst_usd    numeric NOT NULL CHECK (worst_usd >= 0),
    tokens       bigint NOT NULL DEFAULT 0,
    set_aside_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, request_id)
);
-- The total on the run is the sum of those rows. Six decimal places rounded it.
ALTER TABLE run ALTER COLUMN reserved_usd TYPE numeric;
