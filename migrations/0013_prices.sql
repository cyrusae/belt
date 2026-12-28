-- Prices, kept as history: an estimate records which row it used, so the number on an
-- approval card can be traced to a price and the day it was read.
CREATE TABLE price (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    api_provider        text NOT NULL,
    route_model_id      text NOT NULL,
    inference_provider  text,                 -- null: applies whoever serves it
    prompt_usd          numeric(18, 12) NOT NULL,      -- per token
    completion_usd      numeric(18, 12) NOT NULL,      -- per token
    origin              text NOT NULL,        -- 'openrouter listing', 'entered by hand' ...
    recorded_at         timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX price_lookup_idx ON price (api_provider, route_model_id, recorded_at DESC);

-- belt's own figures for a lot at the time the plan was made.
ALTER TABLE plan_lot ADD COLUMN estimate jsonb;
