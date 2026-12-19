-- One mechanism for "this item codes these units": the join table.
INSERT INTO lot_item_unit (lot_item_id, unit_id)
SELECT id, source_unit_id FROM lot_item WHERE source_unit_id IS NOT NULL
ON CONFLICT DO NOTHING;
ALTER TABLE lot_item DROP COLUMN source_unit_id;

-- Some derivations are someone else's code: belt holds their output, not the means to redo it.
ALTER TABLE derivation ADD COLUMN reproducible boolean NOT NULL DEFAULT true;
UPDATE derivation SET reproducible = false WHERE slug = 'trace-sentence';
