-- Units: things smaller than a response that an instrument codes.
--
-- A versioned parser (a derivation) splits responses into units, e.g. the single
-- properties in "properties: hug, friends, joy, sun". A coding order's items can then be
-- units, and each unit keeps the list of responses it was found in.

CREATE TABLE derivation (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id      bigint NOT NULL REFERENCES project (id),
    slug            text NOT NULL,
    parser          text NOT NULL,
    parser_version  text NOT NULL,
    note            text,
    UNIQUE (project_id, slug)
);

CREATE TABLE unit (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    derivation_id  bigint NOT NULL REFERENCES derivation (id),
    unit_key       text NOT NULL,
    facets         jsonb NOT NULL DEFAULT '{}',
    UNIQUE (derivation_id, unit_key)
);

CREATE TABLE unit_source (
    unit_id      bigint NOT NULL REFERENCES unit (id),
    response_id  bigint NOT NULL REFERENCES response (id),
    PRIMARY KEY (unit_id, response_id)
);
CREATE INDEX unit_source_response_idx ON unit_source (response_id);

-- A coding item codes either one response (source_response_id) or one unit.
ALTER TABLE lot_item ADD COLUMN source_unit_id bigint REFERENCES unit (id);
