-- A lot's data deliberately sent somewhere other people can read it, such as a private
-- dataset on Hugging Face shared with collaborators. Kept so that belt can always say
-- what left, where it went, when, and at whose command.
CREATE TABLE publication (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id    bigint NOT NULL REFERENCES project (id),
    destination   text NOT NULL,              -- e.g. hf://datasets/someone/study
    lot_ids       bigint[] NOT NULL,
    public        boolean NOT NULL,           -- as asked for when it was sent
    revision      text,                       -- the commit it landed as
    url           text,
    files         jsonb NOT NULL,             -- path, bytes, sha256 of each file sent
    published_by  text,                       -- who ran the command
    published_at  timestamptz NOT NULL DEFAULT now()
);
