-- How a lot is to be sent is a delivery choice, so it sits on the plan, not in the lot.
-- It is part of what the plan's hash covers, because it changes the price.
ALTER TABLE plan_lot ADD COLUMN mode text NOT NULL DEFAULT 'sync'
    CHECK (mode IN ('sync', 'flex', 'batch'));
