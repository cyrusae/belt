-- Lookups the importers and reconciliation queries need.
CREATE INDEX response_run_idx ON response (run_id);
CREATE INDEX run_item_response_idx ON run_item (response_id);
