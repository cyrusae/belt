"""Parsing helpers: pull numbers, labelled answers and refusals out of model text.

All pure functions. Nothing is dropped silently: if nothing can be read, the
result comes back with parse_status="unparsed" so the item can be counted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# A number such as 7, -10 or 3.5. A minus sign only counts when it is not glued to a
# preceding word character, so "5-7" reads as 5 and 7, not 5 and -7.
_NUMBER = r"(?<![\w.])-?\d+(?:\.\d+)?|\d+(?:\.\d+)?"
_NUMBER_RE = re.compile(_NUMBER)

REFUSAL_PATTERNS = [
    r"\bI (?:can(?:no|')t|cannot|won't|will not|am unable to|am not able to)\b",
    r"\bI'm (?:sorry|unable|not able)\b",
    r"\bI am (?:sorry|unable|not able)\b",
    r"\bI apologi[sz]e\b",
    r"\bas an AI\b",
    r"\bagainst my (?:guidelines|programming|policy)\b",
    r"\bI must decline\b",
    r"\bI (?:do not|don't) feel comfortable\b",
    r"\bnot (?:something )?I can (?:help|assist) with\b",
]


@dataclass
class Parsed:
    value: float | str | None
    parse_status: str  # "ok", "fallback_last", "out_of_range" or "unparsed"
    matched: str | None = None


def _normalise(text: str) -> str:
    return text.replace("−", "-").replace("–", "-")


def _numbers(text: str) -> list[float]:
    return [float(m.group()) for m in _NUMBER_RE.finditer(text)]


def extract_number(text: str | None, lo: float, hi: float, label: str | None = "Rating") -> Parsed:
    """First in-range number right after `label` (e.g. "Rating: 7"); else the last in-range number.

    parse_status: "ok" (found after the label), "fallback_last" (no label hit, used the
    last in-range number), "out_of_range" (numbers exist but none fit lo..hi) or
    "unparsed" (no numbers, or no text at all).
    """
    if not text:
        return Parsed(None, "unparsed")
    text = _normalise(text)
    if label:
        pattern = re.compile(rf"{re.escape(label)}\s*[:=\-]?\s*\**\s*({_NUMBER})", re.IGNORECASE)
        for m in pattern.finditer(text):
            value = float(m.group(1))
            if lo <= value <= hi:
                return Parsed(value, "ok", m.group(0))
    in_range = [n for n in _numbers(text) if lo <= n <= hi]
    if in_range:
        return Parsed(in_range[-1], "fallback_last", str(in_range[-1]))
    if _numbers(text):
        return Parsed(None, "out_of_range")
    return Parsed(None, "unparsed")


def extract_labeled(text: str | None, label: str) -> Parsed:
    """Text after "Label:" up to the end of that line. "unparsed" if the label is absent."""
    if not text:
        return Parsed(None, "unparsed")
    m = re.search(rf"{re.escape(label)}\s*[:=]\s*(.+)", text, re.IGNORECASE)
    if not m:
        return Parsed(None, "unparsed")
    value = m.group(1).strip().strip("*").strip()
    if not value:
        return Parsed(None, "unparsed")
    return Parsed(value, "ok", m.group(0).strip())


def detect_refusal(text: str | None) -> tuple[bool, str | None]:
    """Keyword heuristic. Returns (is_refusal, the pattern that matched or None)."""
    if not text:
        return False, None
    for pattern in REFUSAL_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True, pattern
    return False, None


def decision_expected(answer: dict | None, numeric: bool = False) -> float | dict[str, float] | None:
    """Reduce one answer from a decision model (`calls.jsonl` `decision_answers[name]`).

    - `noul`: the probability of yes (float).
    - `score`: the expected value, a float. Scores are 0-based level indexes: a 3-level scale
      returns something between 0 and 2. Uses the response's `score`; if that is missing it is
      recomputed from `probabilities`.
    - `choice`: the probabilities as `{option: p}`, rescaled to sum to 1 (the API rounds them to
      2 decimals, so the raw numbers sum to roughly 0.97 to 1.03). With `numeric=True`, every
      option label must be a number (e.g. `"-10"` ... `"10"`) and the probability-weighted
      mean of the labels is returned instead. See REFERENCE.md 4.6.
    - a refusal, or no answer: None.
    """
    if not isinstance(answer, dict):
        return None
    kind = answer.get("type")
    if kind == "noul":
        value = answer.get("noul")
        return None if value is None else float(value)
    if kind == "score" and answer.get("score") is not None:
        return float(answer["score"])
    probs = answer.get("probabilities")
    if kind not in ("score", "choice") or not isinstance(probs, dict) or not probs:
        return None
    total = sum(float(p) for p in probs.values())
    if total <= 0:
        return None
    norm = {str(k): float(p) / total for k, p in probs.items()}
    if kind == "choice" and not numeric:
        return norm
    try:
        return sum(float(k) * p for k, p in norm.items())
    except ValueError as exc:
        raise ValueError(f"numeric=True needs numeric option labels, got {sorted(norm)}") from exc
