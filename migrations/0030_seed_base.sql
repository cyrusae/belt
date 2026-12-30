-- A lot may ask belt to draw its seeds: one base number, from which each request's seed
-- is worked out (belt.submit.seed_for). The seed itself is kept on each request as before;
-- this is the number they came from, so the whole lot can be drawn again from it.
ALTER TABLE lot ADD COLUMN IF NOT EXISTS seed_base bigint;
