-- Artifacts: files belt points at and never stores (tensors, steering vectors, adapters).
-- Identity is the content hash. Where a copy lives is separate and can change.
-- belt does not parse artifacts, never serves them as cache hits and never pools them.

CREATE TABLE artifact (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id     bigint NOT NULL REFERENCES project (id),
    sha256         text NOT NULL,
    bytes          bigint,
    format         text,                      -- safetensors, parquet, npy ...
    describes      text,                      -- e.g. "last-token hidden state, every layer"
    setup_id       bigint REFERENCES setup (id),          -- the subject it was taken from
    derivation_id  bigint REFERENCES derivation (id),     -- the job that made it, if recorded
    produced_by    jsonb NOT NULL DEFAULT '{}',           -- code commit, image, host
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (project_id, sha256)
);

CREATE TABLE artifact_location (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    artifact_id  bigint NOT NULL REFERENCES artifact (id),
    uri          text NOT NULL,               -- hf://..., s3://..., file://<volume name>/...
    -- Can belt reach it to check? An external drive or a pod volume cannot be checked.
    checkable    boolean NOT NULL DEFAULT false,
    verified_at  timestamptz,                 -- last time the hash was confirmed there
    gone_at      timestamptz,
    UNIQUE (artifact_id, uri)
);

-- What an artifact is about, and where inside the file.
CREATE TABLE artifact_link (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    artifact_id  bigint NOT NULL REFERENCES artifact (id),
    request_id   bigint REFERENCES request (id),
    response_id  bigint REFERENCES response (id),
    item_id      bigint REFERENCES item (id),
    lot_id       bigint REFERENCES lot (id),
    unit_id      bigint REFERENCES unit (id),
    selector     jsonb NOT NULL DEFAULT '{}',  -- {"row": 412} or {"key": "..."}; token range
    -- prompt_only: no generation involved, so any pass over the request is the same pass.
    -- same_pass:   captured while the linked response was being generated.
    -- replay:      the archived response's tokens were fed back through the model.
    capture      text CHECK (capture IN ('prompt_only', 'same_pass', 'replay')),
    CHECK (num_nonnulls(request_id, response_id, item_id, lot_id, unit_id) = 1)
);
CREATE INDEX artifact_link_artifact_idx ON artifact_link (artifact_id);
CREATE INDEX artifact_link_request_idx ON artifact_link (request_id) WHERE request_id IS NOT NULL;
CREATE INDEX artifact_link_response_idx ON artifact_link (response_id)
    WHERE response_id IS NOT NULL;

-- Artifacts can be inputs: a steering vector injected at inference makes a different subject.
CREATE TABLE setup_artifact (
    setup_id     bigint NOT NULL REFERENCES setup (id),
    artifact_id  bigint NOT NULL REFERENCES artifact (id),
    role         text NOT NULL,               -- steering_vector, lora_adapter ...
    params       jsonb NOT NULL DEFAULT '{}', -- layer, strength
    PRIMARY KEY (setup_id, artifact_id, role)
);
ALTER TABLE setup ADD COLUMN intervention jsonb;      -- in the setup's hash when present
ALTER TABLE setup ADD COLUMN weights_revision text;   -- e.g. a Hugging Face commit
ALTER TABLE setup ADD COLUMN backend text;            -- e.g. "vllm 0.9.1"

-- Model lineage: an abliterated or fine-tuned model is derived from a base model.
ALTER TABLE model ADD COLUMN derived_from_id bigint REFERENCES model (id);
ALTER TABLE model ADD COLUMN derived_by text;         -- abliteration, fine-tune, quantisation

-- What comes back through the chat API belongs to the response, not to an artifact.
ALTER TABLE response ADD COLUMN logprobs jsonb;
ALTER TABLE response ADD COLUMN token_ids integer[];  -- needed to replay output tokens exactly
ALTER TABLE response ADD COLUMN tool_calls jsonb;
