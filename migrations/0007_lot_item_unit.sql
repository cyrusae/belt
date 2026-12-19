-- A coding item that covers several units at once (twenty sentences in one request,
-- four candidate words in one prompt).
CREATE TABLE lot_item_unit (
    lot_item_id  bigint NOT NULL REFERENCES lot_item (id),
    unit_id      bigint NOT NULL REFERENCES unit (id),
    PRIMARY KEY (lot_item_id, unit_id)
);
CREATE INDEX lot_item_unit_unit_idx ON lot_item_unit (unit_id);
