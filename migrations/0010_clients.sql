-- Agents and tools that may call belt. Each has its own token; only its hash is stored.
-- A read-only client can look but not create plans, ask or cancel.
CREATE TABLE client (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text NOT NULL UNIQUE,
    token_hash  text NOT NULL UNIQUE,
    can_write   boolean NOT NULL DEFAULT false,
    project_id  bigint REFERENCES project (id),   -- null: every project
    created_at  timestamptz NOT NULL DEFAULT now(),
    revoked_at  timestamptz
);
