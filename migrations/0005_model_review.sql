-- A model identity groups the ids different routes use for one model. Grouping is a
-- judgement (is DeepSeek on Hugging Face the same model as on OpenRouter?), so every
-- identity records how it was arrived at and whether a person has confirmed it.

ALTER TABLE model ADD COLUMN basis text;
ALTER TABLE model ADD COLUMN reviewed boolean NOT NULL DEFAULT false;
