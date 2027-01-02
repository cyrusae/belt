-- The same content is the same plan only while that plan is alive. One that was denied,
-- cancelled, superseded, completed or left to lapse stays as the record of that; asking
-- for the same thing again is a new plan with a card of its own.
ALTER TABLE plan DROP CONSTRAINT plan_project_id_content_hash_key;
CREATE UNIQUE INDEX plan_live_content_idx ON plan (project_id, content_hash)
    WHERE status IN ('draft', 'pending', 'approved', 'paused');
