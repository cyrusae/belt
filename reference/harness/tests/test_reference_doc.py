"""docs/REFERENCE.md must list exactly the fields the code writes to calls.jsonl."""

import json
import re
from pathlib import Path

import httpx

from harness import run_batch
from harness.runner import CALL_FIELDS
from tests.conftest import FakeAPI, completion, make_batch

DOC = Path(__file__).resolve().parents[1] / "docs" / "REFERENCE.md"


def documented(marker: str) -> list[str]:
    text = DOC.read_text(encoding="utf-8")
    block = re.search(rf"<!-- {marker}:start -->(.*?)<!-- {marker}:end -->", text, re.DOTALL)
    assert block, f"REFERENCE.md lost its {marker} markers"
    return re.findall(r"^\| `(\w+)` \|", block.group(1), re.MULTILINE)


def rows_of(result):
    lines = (result.run_dir / "calls.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_core_fields_match_code():
    assert documented("calls-fields") == CALL_FIELDS


def test_every_field_actually_written_is_documented(settings, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    known = set(documented("calls-fields")) | set(documented("calls-conditional-fields"))
    seen: set[str] = set()
    api = FakeAPI()
    seen |= {
        k
        for r in rows_of(run_batch(make_batch(2), settings=settings, transport=api.transport))
        for k in r
    }
    # Same batch again: every row is a cache hit.
    seen |= {
        k
        for r in rows_of(run_batch(make_batch(2), settings=settings, transport=api.transport))
        for k in r
    }
    # An errored request.
    bad = FakeAPI(lambda n, b: httpx.Response(400, json={"error": {"message": "no"}}))
    seen |= {
        k
        for r in rows_of(
            run_batch(make_batch(1, name="bad"), settings=settings, transport=bad.transport)
        )
        for k in r
    }

    # Flex falling back to the default tier.
    def capacity(n, body):
        if body.get("service_tier") == "flex":
            return httpx.Response(429, json={"error": {"message": "full"}})
        return completion(cost=0.001)

    flex = FakeAPI(capacity)
    batch = make_batch(
        1, name="flex", mode="flex", flex_fallback=True, max_retries=1, reasoning={"effort": "low"}
    )
    seen |= {
        k for r in rows_of(run_batch(batch, settings=settings, transport=flex.transport)) for k in r
    }
    # The native Anthropic provider (sync and batch) adds its own conditional fields.
    from tests.test_anthropic import FakeAnthropic, batch_of, make

    ant = FakeAnthropic()
    seen |= {k for r in rows_of(run_batch(make(1, name="ant"), settings=settings, transport=ant.transport)) for k in r}
    seen |= {
        k
        for r in rows_of(
            run_batch(batch_of(1, name="antb", reasoning={"effort": "low"}), settings=settings, transport=ant.transport)
        )
        for k in r
    }
    assert seen <= known, f"written but not in REFERENCE.md: {sorted(seen - known)}"
    assert known - set(CALL_FIELDS) <= seen, "documented conditional field never written"
