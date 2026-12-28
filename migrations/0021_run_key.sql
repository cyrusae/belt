-- Which provider key a run was sent with, as a short fingerprint (the first eight hex
-- characters of the key's SHA-256). It is not the key and cannot be turned back into it.
-- The bill check compares one key's usage with the runs sent on that key, so runs made
-- with another key (the dev copy's, or an old one) no longer throw it off.
ALTER TABLE run ADD COLUMN key_tag text;
