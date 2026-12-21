-- belt core schema, first cut.
--
-- Vocabulary (Notion: belt design notes > Data model):
--   project > experiment > protocol > order > lot > run
--   order = one prompt template x one setup under a protocol; its responses pool
--   lot   = one frozen, hashed set of requests filling an order
--   run   = one execution of a lot
-- A response belongs to a request, which is identified by its content. Which lots
-- use a request is a separate link (lot_item), because one coder request can serve
-- many source responses and many orders.
--
-- Not here yet: plans, approvals, recovery clauses, seals, reuse settings.

CREATE TABLE project (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    slug        text NOT NULL UNIQUE,
    title       text,
    -- A label only: a child project shares no budget, cache or burned list.
    parent_id   bigint REFERENCES project (id),
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE experiment (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id  bigint NOT NULL REFERENCES project (id),
    slug        text NOT NULL,
    title       text,
    UNIQUE (project_id, slug)
);

CREATE TABLE protocol (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id     bigint NOT NULL REFERENCES project (id),
    experiment_id  bigint REFERENCES experiment (id),
    slug           text NOT NULL,
    -- 'imported' marks work that predates belt and was never registered.
    label          text NOT NULL CHECK (label IN ('scratch', 'pilot', 'main', 'imported')),
    role           text NOT NULL DEFAULT 'elicitation' CHECK (role IN ('elicitation', 'instrument')),
    spec           jsonb NOT NULL DEFAULT '{}',
    content_hash   text,
    registered_at  timestamptz,
    UNIQUE (project_id, slug)
);

-- A model, independent of how a route spells its id.
CREATE TABLE model (
    id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    slug  text NOT NULL UNIQUE
);

-- What makes a subject: model, route, thinking, sampling. Never pooled across.
CREATE TABLE setup (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    content_hash        text NOT NULL UNIQUE,
    model_id            bigint REFERENCES model (id),  -- null until the route id is mapped
    route_model_id      text NOT NULL,                 -- the id as sent on this route
    api_provider        text NOT NULL,                 -- who bills
    inference_provider  text,                          -- who serves (the pin), if different
    precision           text,
    reasoning           jsonb,
    sampling            jsonb NOT NULL DEFAULT '{}'
);

CREATE TABLE template (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id    bigint NOT NULL REFERENCES project (id),
    name          text,
    content_hash  text NOT NULL,
    body          jsonb NOT NULL,
    UNIQUE (project_id, content_hash)
);

CREATE TABLE "order" (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    protocol_id  bigint NOT NULL REFERENCES protocol (id),
    setup_id     bigint NOT NULL REFERENCES setup (id),
    template_id  bigint REFERENCES template (id),      -- null when not recovered on import
    slug         text NOT NULL,
    kind         text NOT NULL DEFAULT 'elicitation'
                 CHECK (kind IN ('elicitation', 'coding', 'probe', 'calibration')),
    facets       jsonb NOT NULL DEFAULT '{}',
    -- A replicate is a second order, compared with the first and never pooled.
    replicates_order_id  bigint REFERENCES "order" (id),
    UNIQUE (protocol_id, slug)
);

CREATE TABLE lot (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id      bigint NOT NULL REFERENCES "order" (id),
    content_hash  text NOT NULL,
    hash_scheme   text NOT NULL,
    -- In the hash but not part of the subject, e.g. max_tokens.
    params        jsonb NOT NULL DEFAULT '{}',
    n_items       integer NOT NULL,
    relation      text CHECK (relation IN ('extends', 'supersedes', 'patches')),
    related_lot_id  bigint REFERENCES lot (id),
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (order_id, content_hash)
);

-- One request, identified by content. Scoped to a project: the cache never crosses projects.
CREATE TABLE request (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id    bigint NOT NULL REFERENCES project (id),
    setup_id      bigint NOT NULL REFERENCES setup (id),
    hash_scheme   text NOT NULL,
    request_hash  text NOT NULL,
    sample_index  integer NOT NULL DEFAULT 0,
    seed          bigint,
    params        jsonb,
    body          jsonb,                                -- messages; null if not recoverable
    UNIQUE (project_id, hash_scheme, request_hash)
);

-- The link table: which lots use which requests, and for what.
CREATE TABLE lot_item (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    lot_id        bigint NOT NULL REFERENCES lot (id),
    request_id    bigint NOT NULL REFERENCES request (id),
    item_key      text NOT NULL,
    sample_index  integer NOT NULL DEFAULT 0,
    condition     text,
    -- Coding lots: the response this item codes. source_key is the label carried by
    -- imported data until it is resolved to a row.
    source_key          text,
    source_response_id  bigint,
    UNIQUE (lot_id, item_key, sample_index)
);
CREATE INDEX lot_item_request_idx ON lot_item (request_id);

CREATE TABLE run (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    lot_id         bigint NOT NULL REFERENCES lot (id),
    -- Run terms: outside the lot hash.
    mode           text,
    account        text,
    started_at     timestamptz,
    ended_at       timestamptz,
    state          text,
    status         text,
    cost_usd       double precision,
    source_path    text UNIQUE,                         -- imported runs: where it came from
    provider_batch_ids  text[] NOT NULL DEFAULT '{}',
    legacy         jsonb NOT NULL DEFAULT '{}'           -- the source manifest, kept whole
);

CREATE TABLE response (
    id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id        bigint NOT NULL REFERENCES request (id),
    -- The run that first collected it. Never null: origin is always recorded.
    run_id            bigint NOT NULL REFERENCES run (id),
    status            text NOT NULL CHECK (status IN ('ok', 'error')),
    response_text     text,
    reasoning_text    text,
    finish_reason     text,
    error             text,
    prompt_tokens     integer,
    completion_tokens integer,
    reasoning_tokens  integer,
    cost_usd          double precision,
    cost_source       text,
    served_by         text,
    served_model      text,
    service_tier      text,
    started_at        timestamptz,
    ended_at          timestamptz,
    extra             jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX response_request_idx ON response (request_id);
ALTER TABLE lot_item
    ADD CONSTRAINT lot_item_source_response_fk
    FOREIGN KEY (source_response_id) REFERENCES response (id);

-- What happened to each item in each run: sent now, or served from an earlier response.
CREATE TABLE run_item (
    run_id       bigint NOT NULL REFERENCES run (id),
    lot_item_id  bigint NOT NULL REFERENCES lot_item (id),
    outcome      text NOT NULL CHECK (outcome IN ('ok', 'error', 'cached')),
    response_id  bigint REFERENCES response (id),        -- null: cached from an unknown origin
    PRIMARY KEY (run_id, lot_item_id)
);

-- Facts an importer could not place. Every row is a schema gap or a data problem.
CREATE TABLE import_gap (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id  bigint NOT NULL REFERENCES project (id),
    source_path text,
    kind        text NOT NULL,
    n           bigint NOT NULL DEFAULT 1,
    detail      jsonb NOT NULL DEFAULT '{}'
);
