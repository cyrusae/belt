-- Before each request belt checks that sending it cannot pass what was approved. It used
-- to add up every response under the plan to do that, so each check cost more than the
-- last and a large lot slowed to a crawl. These are running totals, kept by the database
-- itself whenever a response or a correction is written, so no code path can forget to.
-- The responses remain the record; belt.ledger compares the two.
ALTER TABLE plan_lot ADD COLUMN spent_usd numeric NOT NULL DEFAULT 0;
ALTER TABLE plan_lot ADD COLUMN used_tokens bigint NOT NULL DEFAULT 0;
ALTER TABLE plan_lot ADD COLUMN used_requests integer NOT NULL DEFAULT 0;

-- A request's place among those a lot may send under a plan with a request limit. Taken
-- when the request is first sent, kept if the send counted for anything, given back if it
-- was refused cleanly. Sending a lost request again takes the place it already has.
CREATE TABLE lot_place (
    plan_id    bigint NOT NULL REFERENCES plan (id),
    lot_id     bigint NOT NULL REFERENCES lot (id),
    request_id bigint NOT NULL REFERENCES request (id),
    PRIMARY KEY (plan_id, lot_id, request_id)
);

CREATE FUNCTION tally_response() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    of_plan bigint;
    of_lot  bigint;
BEGIN
    SELECT u.plan_id, u.lot_id INTO of_plan, of_lot FROM run u WHERE u.id = NEW.run_id;
    IF of_plan IS NULL THEN
        RETURN NEW;  -- imported, or sent before plans existed
    END IF;
    UPDATE plan_lot pl SET
        spent_usd = pl.spent_usd + COALESCE(NEW.cost_usd::numeric, 0),
        -- Only lots bounded by tokens keep a count. An answer that could not be read
        -- counts as the whole output limit.
        used_tokens = pl.used_tokens + CASE
            WHEN pl.token_limit IS NULL THEN 0
            WHEN NEW.completion_tokens IS NOT NULL THEN NEW.completion_tokens
            WHEN NEW.cost_source LIKE 'assumed worst case%' THEN COALESCE(
                (SELECT (l.params->>'max_tokens')::bigint FROM lot l WHERE l.id = of_lot), 0)
            ELSE 0 END
     WHERE pl.plan_id = of_plan AND pl.lot_id = of_lot;
    RETURN NEW;
END $$;
CREATE TRIGGER response_tally AFTER INSERT ON response
    FOR EACH ROW EXECUTE FUNCTION tally_response();

CREATE FUNCTION tally_correction() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    of_plan bigint;
    of_lot  bigint;
    was     numeric;
BEGIN
    SELECT u.plan_id, u.lot_id, COALESCE(
               (SELECT c.corrected_usd FROM cost_correction c
                 WHERE c.response_id = x.id AND c.id < NEW.id ORDER BY c.id DESC LIMIT 1),
               x.cost_usd::numeric, 0)
      INTO of_plan, of_lot, was
      FROM response x JOIN run u ON u.id = x.run_id WHERE x.id = NEW.response_id;
    IF of_plan IS NOT NULL THEN
        UPDATE plan_lot SET spent_usd = spent_usd + NEW.corrected_usd - was
         WHERE plan_id = of_plan AND lot_id = of_lot;
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER correction_tally AFTER INSERT ON cost_correction
    FOR EACH ROW EXECUTE FUNCTION tally_correction();

-- Bring the totals up to what the records already say.
UPDATE plan_lot pl SET
    spent_usd = COALESCE((SELECT sum(cost_now(x)) FROM run u JOIN response x ON x.run_id = u.id
                           WHERE u.plan_id = pl.plan_id AND u.lot_id = pl.lot_id), 0),
    used_tokens = CASE WHEN pl.token_limit IS NULL THEN 0 ELSE COALESCE((
        SELECT sum(CASE WHEN x.completion_tokens IS NOT NULL THEN x.completion_tokens
                        WHEN x.cost_source LIKE 'assumed worst case%'
                        THEN COALESCE((l.params->>'max_tokens')::bigint, 0) ELSE 0 END)
          FROM run u JOIN response x ON x.run_id = u.id JOIN lot l ON l.id = u.lot_id
         WHERE u.plan_id = pl.plan_id AND u.lot_id = pl.lot_id), 0) END;
INSERT INTO lot_place (plan_id, lot_id, request_id)
SELECT DISTINCT u.plan_id, u.lot_id, x.request_id FROM run u JOIN response x ON x.run_id = u.id
  JOIN plan_lot pl ON pl.plan_id = u.plan_id AND pl.lot_id = u.lot_id
 WHERE pl.token_limit IS NOT NULL AND x.request_id IS NOT NULL
   AND (x.status = 'ok' OR x.cost_source IS NOT NULL)
UNION
SELECT u.plan_id, u.lot_id, f.request_id FROM in_flight f JOIN run u ON u.id = f.run_id
  JOIN plan_lot pl ON pl.plan_id = u.plan_id AND pl.lot_id = u.lot_id
 WHERE pl.token_limit IS NOT NULL;
UPDATE plan_lot pl SET used_requests = (SELECT count(*) FROM lot_place p
    WHERE p.plan_id = pl.plan_id AND p.lot_id = pl.lot_id);
