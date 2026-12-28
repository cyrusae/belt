-- How a lot is sent: requests at a time, how many failures in a row pause the plan, how
-- often a "not now" is retried, and how long one request may take. These are the plan's
-- to state, so the plan's hash covers them and the card shows them. Every row holds all
-- four, resolved: nothing is left to a default inside the runner.
ALTER TABLE plan_lot ADD COLUMN delivery jsonb NOT NULL
    DEFAULT '{"concurrency": 4, "pause_after": 5, "retries": 2, "timeout_s": 300}';
-- Plans made before this ran on those values. New rows must say.
ALTER TABLE plan_lot ALTER COLUMN delivery DROP DEFAULT;
