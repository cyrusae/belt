-- A grant's time starts when a person approves it, not when it was asked for. Found
-- live: a 60-minute grant approved 70 minutes after it was requested had already run out.
ALTER TABLE spend_grant ADD COLUMN lasts interval;
UPDATE spend_grant SET lasts = expires_at - created_at;
ALTER TABLE spend_grant ALTER COLUMN lasts SET NOT NULL;
-- Unknown until approved.
ALTER TABLE spend_grant ALTER COLUMN expires_at DROP NOT NULL;
UPDATE spend_grant SET expires_at = NULL WHERE status = 'pending';
