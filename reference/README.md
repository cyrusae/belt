# reference

`harness/` is the code of the old harness, the tool belt replaces, copied from
cyrusae/harness at commit 2cbfd1e on 2026-12-15. It is here so that belt's history
shows where its ideas and its importer's assumptions came from: the cache key belt's
importer reproduces, the provider quirks its runner handles, the batch flow.

Kept: the source (`src/`), the Modal app, scripts and templates, the reference
documentation (`docs/`), and the configuration examples.

Not kept: the harness's own tests and fixtures, its planning and status notes, and its
instructions for coding agents. Its small live runs moved to
`tests/fixtures/harness_smoke/`, because belt's importer tests read them.

Nothing in belt imports or runs this code, and linting skips it.
