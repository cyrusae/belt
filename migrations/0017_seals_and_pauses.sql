-- Seals, holds and pauses.

-- A lot seals when every item in it has an answer. Lots that depend on it may then start.
ALTER TABLE lot ADD COLUMN sealed_at timestamptz;
ALTER TABLE lot ADD COLUMN sealed_run_id bigint REFERENCES run (id);

-- One lot can be stopped without stopping the plan. 'paused' waits for a person;
-- 'halted' is final under this plan.
ALTER TABLE plan_lot ADD COLUMN state text NOT NULL DEFAULT 'active'
    CHECK (state IN ('active', 'paused', 'halted'));
ALTER TABLE plan_lot ADD COLUMN state_note text;
-- Why a plan is paused, when belt did it (a hold point). Null for a Pause all tap.
ALTER TABLE plan ADD COLUMN pause_note text;

-- A third kind of question: belt stopped something and asks what to do. It belongs to a
-- plan and names the lot it is about.
ALTER TABLE approval_request DROP CONSTRAINT approval_request_kind_check;
ALTER TABLE approval_request ADD CONSTRAINT approval_request_kind_check
    CHECK (kind IN ('plan', 'registration', 'pause'));
ALTER TABLE approval_request DROP CONSTRAINT approval_request_trigger_check;
ALTER TABLE approval_request ADD CONSTRAINT approval_request_trigger_check
    CHECK (trigger IN ('job_start', 'budget_checkpoint', 'protocol_registration',
                       'failures', 'hold_point'));
ALTER TABLE approval_request DROP CONSTRAINT approval_request_check;
ALTER TABLE approval_request ADD CONSTRAINT approval_request_check
    CHECK ((kind IN ('plan', 'pause')) = (plan_id IS NOT NULL));
ALTER TABLE approval_request ADD COLUMN lot_id bigint REFERENCES lot (id);
ALTER TABLE approval_request ADD CONSTRAINT approval_request_pause_lot
    CHECK ((kind = 'pause') = (lot_id IS NOT NULL));
