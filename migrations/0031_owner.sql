-- The person who approves, when belt runs on one machine and shows its cards on a page of
-- its own (src/belt/approve.py). At most one row. Unused where an approval bot does this.
CREATE TABLE owner (
    id            boolean PRIMARY KEY DEFAULT true CHECK (id),
    name          text NOT NULL,
    passphrase    text NOT NULL,              -- salted scrypt; never the passphrase itself
    wrong_in_a_row integer NOT NULL DEFAULT 0,
    locked_until  timestamptz,
    set_at        timestamptz NOT NULL DEFAULT now()
);
