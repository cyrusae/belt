-- A notice the approval bot refuses outright (not an outage: it answered, and said no)
-- would otherwise be retried forever and hold up everything behind it. It is set aside,
-- with the reason, and the rest carry on.
ALTER TABLE owed_notice ADD COLUMN refused_at timestamptz;
DROP INDEX owed_notice_waiting_idx;
CREATE INDEX owed_notice_waiting_idx ON owed_notice (id)
    WHERE delivered_at IS NULL AND refused_at IS NULL;
