-- A response belt did not collect has no request. It points at the file it came from.
-- "Never sent by belt" is then a fact in the row, and such a response can never be a cache
-- hit, because cache lookups go through a request.

ALTER TABLE response ADD COLUMN source_file_id bigint REFERENCES source_file (id);
ALTER TABLE response ALTER COLUMN request_id DROP NOT NULL;
ALTER TABLE lot_item ALTER COLUMN request_id DROP NOT NULL;

-- Move existing external rows off their placeholder requests.
UPDATE response r SET request_id = NULL
  FROM request q WHERE q.id = r.request_id AND q.hash_scheme = 'external-v1';
UPDATE lot_item li SET request_id = NULL
  FROM request q WHERE q.id = li.request_id AND q.hash_scheme = 'external-v1';
DELETE FROM request WHERE hash_scheme = 'external-v1';

-- Exactly one origin. Rows moved above have no file recorded, so the rule is added
-- NOT VALID: it binds every new row, and a rebuild makes old ones comply.
ALTER TABLE response ADD CONSTRAINT response_one_origin
    CHECK (num_nonnulls(request_id, source_file_id) = 1) NOT VALID;
