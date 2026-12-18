-- Imported data: where it came from, and reference tables built from it.
--
-- A source is something belt did not produce: another repo at a commit, a published
-- dataset, a file. Its files are recorded with their hashes. Two things can come out of it:
--   * responses collected by someone else, kept under a protocol labelled 'external' and a
--     run that points at the source (no prompt, no cost, never served as a cache hit);
--   * item sets: word lists, norms, gold labels - rows with a key and named values.

CREATE TABLE source (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- Null project: a shared library entry, usable by any project.
    project_id    bigint REFERENCES project (id),
    slug          text NOT NULL,
    uri           text,
    revision      text,                 -- e.g. a git commit
    note          text,
    imported_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE NULLS NOT DISTINCT (project_id, slug)
);

CREATE TABLE source_file (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id  bigint NOT NULL REFERENCES source (id),
    path       text NOT NULL,
    sha256     text NOT NULL,
    bytes      bigint NOT NULL,
    UNIQUE (source_id, path)
);

CREATE TABLE item_set (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id       bigint NOT NULL REFERENCES source (id),
    source_file_id  bigint REFERENCES source_file (id),
    slug            text NOT NULL,
    note            text,
    UNIQUE (source_id, slug)
);

CREATE TABLE item (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    item_set_id  bigint NOT NULL REFERENCES item_set (id),
    item_key     text NOT NULL,
    facets       jsonb NOT NULL DEFAULT '{}',
    UNIQUE (item_set_id, item_key)
);

ALTER TABLE run ADD COLUMN source_id bigint REFERENCES source (id);

ALTER TABLE protocol DROP CONSTRAINT protocol_label_check;
ALTER TABLE protocol ADD CONSTRAINT protocol_label_check
    CHECK (label IN ('scratch', 'pilot', 'main', 'imported', 'external'));
