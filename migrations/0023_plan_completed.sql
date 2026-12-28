-- A plan whose lots have all finished is completed, not left "approved" for ever.
-- Finished means every lot is sealed or halted and nothing is still sending or at a
-- provider. A completed plan covers no further sending.
ALTER TABLE plan DROP CONSTRAINT plan_status_check;
ALTER TABLE plan ADD CONSTRAINT plan_status_check CHECK (status IN
    ('draft', 'pending', 'approved', 'paused', 'completed', 'denied', 'expired',
     'superseded', 'cancelled'));
ALTER TABLE plan ADD COLUMN completed_at timestamptz;
