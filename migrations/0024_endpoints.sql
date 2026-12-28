-- Models served on hardware the researcher runs or rents: a vLLM server on a RunPod pod,
-- a Modal app, a Kaggle notebook, a machine at home. belt sends requests to such a server
-- and does nothing else to it: it does not start, stop or pay for it.

-- Where such a server is, for now. Registered by a person, never by an agent: belt sends
-- prompts to this address. A rented pod's address changes each time it starts, so an
-- endpoint lapses unless it is marked permanent.
CREATE TABLE endpoint (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name          text NOT NULL,
    api_provider  text NOT NULL,              -- runpod_vllm, modal_vllm, kaggle_vllm, home_vllm
    model         text NOT NULL,              -- the id the server answers to
    url           text NOT NULL,              -- the server's base address
    key_env       text,                       -- the environment variable holding its key, if any
    hourly_usd    numeric(12, 4),             -- advisory: what the hardware costs to keep up
    registered_at timestamptz NOT NULL DEFAULT now(),
    expires_at    timestamptz,                -- null: permanent
    retired_at    timestamptz
);
CREATE INDEX endpoint_live_idx ON endpoint (api_provider, model, registered_at DESC)
    WHERE retired_at IS NULL;

-- Such a lot has no price per request, so dollars cannot bound it. Its plan bounds it by
-- how many requests may be sent and how many output tokens may be produced.
ALTER TABLE plan_lot ADD COLUMN request_limit integer CHECK (request_limit > 0);
ALTER TABLE plan_lot ADD COLUMN token_limit bigint CHECK (token_limit > 0);

ALTER TABLE run ADD COLUMN reserved_tokens bigint NOT NULL DEFAULT 0;
ALTER TABLE run ADD COLUMN endpoint_id bigint REFERENCES endpoint (id);
