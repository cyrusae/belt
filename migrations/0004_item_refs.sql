-- Which reference rows a lot item is about. Calibration items point at gold-standard rows
-- (one coder prompt can carry several); elicitation items will point at stimulus rows.
-- The burned list of an item set, per project, is the set of rows any lot there has sent.

CREATE TABLE lot_item_ref (
    lot_item_id  bigint NOT NULL REFERENCES lot_item (id),
    item_id      bigint NOT NULL REFERENCES item (id),
    PRIMARY KEY (lot_item_id, item_id)
);
CREATE INDEX lot_item_ref_item_idx ON lot_item_ref (item_id);
