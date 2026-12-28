-- The runner: belt's own runs, as opposed to imported ones.

-- A protocol that has been drafted and not yet registered. Nothing may be submitted
-- under it; registration (a tap) gives it its real label.
ALTER TABLE protocol DROP CONSTRAINT protocol_label_check;
ALTER TABLE protocol ADD CONSTRAINT protocol_label_check
    CHECK (label IN ('draft', 'scratch', 'pilot', 'main', 'imported', 'external'));

-- Money set aside for requests that have been sent and not yet answered. It counts
-- against the allocation and the ceiling exactly as spent money does, so requests in
-- flight can never add up to more than was approved.
ALTER TABLE run ADD COLUMN reserved_usd numeric(14, 6) NOT NULL DEFAULT 0
    CHECK (reserved_usd >= 0);
-- Why a run stopped, in words, when it did not simply finish.
ALTER TABLE run ADD COLUMN note text;
CREATE INDEX run_plan_idx ON run (plan_id) WHERE plan_id IS NOT NULL;
CREATE INDEX run_lot_idx ON run (lot_id);

-- Which try this was for its request within the run (1 = first).
ALTER TABLE response ADD COLUMN attempt integer;
