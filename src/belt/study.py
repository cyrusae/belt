"""Files shared between belt and the folder a study lives in.

An agent cannot type a thousand requests into a tool call, and should not try: what it
retypes, it changes. With BELT_STUDY_DIR set, a lot's items can be read from a file the
study's own script wrote, and a lot's answers written to one the study's analysis reads.

Paths are always inside that folder. Items are JSON Lines: one item to a line, the same
shape the submit route takes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import psycopg

from belt import reading
from belt.approvals import NotAllowed

MAX_ITEMS_BYTES = 500_000_000
CSV_COLUMNS = ("lot_id", "order", "model", "item_key", "sample_index", "condition", "text",
               "finish_reason", "flags", "served_model", "prompt_tokens", "completion_tokens",
               "cost_usd", "response_id")  # fmt: skip


def directory() -> Path | None:
    value = os.environ.get("BELT_STUDY_DIR")
    return Path(value) if value else None


def _inside(name: str, root: Path | None) -> Path:
    if root is None:
        raise NotAllowed("belt has no study folder here (BELT_STUDY_DIR is not set), so it "
                         "reads and writes no files. Submit the items themselves.")  # fmt: skip
    # A Windows path inside the folder means the same file. A drive or a leading slash
    # names somewhere belt cannot see, or should not.
    name = name.replace("\\", "/")
    if not name or name.startswith("/") or ":" in name or "\x00" in name:
        raise NotAllowed(f"{name[:80]!r}: give the path from the study folder, such as "
                         "lots/pilot-1.jsonl.")  # fmt: skip
    root = root.resolve()
    path = (root / name).resolve()  # follows links, so one leading out is caught too
    if not path.is_relative_to(root) or path == root:
        raise NotAllowed(f"{name[:80]!r} is outside the study folder.")
    return path


def read_items(name: str, root: Path | None = None) -> tuple[list[dict], str]:
    """The items in a JSON Lines file, and the file's hash, for the study's own notes."""
    path = _inside(name, root or directory())
    if not path.is_file():
        raise NotAllowed(f"There is no file {name[:80]!r} in the study folder.")
    if path.stat().st_size > MAX_ITEMS_BYTES:
        raise NotAllowed(f"{name[:80]!r} is over {MAX_ITEMS_BYTES // 1_000_000} MB. Split the lot.")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")  # Windows editors may put a byte-order mark first
    except UnicodeDecodeError as error:
        raise NotAllowed(f"{name[:80]!r} is not UTF-8 text (byte {error.start}). In PowerShell, "
                         "write it with -Encoding utf8.") from None  # fmt: skip
    items = []
    # Not splitlines(): that also cuts at characters JSON allows inside a string.
    for n, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except (ValueError, RecursionError) as error:
            raise NotAllowed(f"{name[:80]!r}, line {n}, is not JSON: {str(error)[:120]}") from None
        if not isinstance(item, dict):
            raise NotAllowed(f"{name[:80]!r}, line {n}, is not an object. Each line is one item.")
        items.append(item)
    if not items:
        raise NotAllowed(f"{name[:80]!r} has no items in it.")
    return items, hashlib.sha256(raw).hexdigest()


def _cell(value):
    """A value for a spreadsheet. Text that a spreadsheet would run as a formula is kept
    as text: what a model wrote is data here too."""
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _put(temporary: str, path: Path) -> None:
    """Move a finished file into place. A link that was there is replaced, not followed."""
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)


def export(conn: psycopg.Connection, lot_id: int, name: str, overwrite: bool = False) -> dict:
    """Write a lot's items and the answer that counts for each to the study folder."""
    _inside(name, directory())  # say so before looking for the lot
    rows = (item for item, _ in reading.every_item(conn, lot_id, captures=False))
    return write(name, reading.about(conn, lot_id), rows, overwrite)


def write(name: str, about: dict, items, overwrite: bool = False, root: Path | None = None) -> dict:
    """Write a lot's items to a file, whole or not at all. `.jsonl` keeps everything,
    `.csv` is for a spreadsheet and leaves out the messages. `about` goes beside it."""
    root = root or directory()
    path, lot_id = _inside(name, root), about["lot_id"]
    kind = path.suffix.lower()
    if kind not in (".jsonl", ".csv"):
        raise NotAllowed("Name the file .jsonl (everything) or .csv (for a spreadsheet).")
    header = path.with_name(path.name + ".about.json")
    for file in (path, header):
        if os.path.lexists(file) and not overwrite:
            raise NotAllowed(f"{file.name[:80]!r} is already there. Give another name, or say "
                             "overwrite.")  # fmt: skip
    lead = {"lot_id": lot_id, "order": about["order"], "model": about["setup"]["model"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = answered = 0
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".belt-", suffix=kind)
    try:
        # A spreadsheet needs the mark to know the file is UTF-8; anything else is better without.
        with open(handle, "w", encoding="utf-8-sig" if kind == ".csv" else "utf-8",
                  newline="") as out:  # fmt: skip
            sheet = csv.writer(out) if kind == ".csv" else None
            if sheet:
                sheet.writerow(CSV_COLUMNS)
            for item in items:
                item = dict(item)
                response = item.pop("response") or {}
                row = {**lead, **item, **response}
                rows += 1
                answered += bool(response)
                if sheet:
                    sheet.writerow([_cell(row.get(c)) for c in CSV_COLUMNS])
                else:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        _put(temporary, path)
        about = {**about, "items": rows, "answered": answered}
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".belt-", suffix=".json")
        with open(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(about, indent=2, ensure_ascii=False) + "\n")
        _put(temporary, header)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    root = root.resolve()
    return {"lot_id": lot_id, "file": path.relative_to(root).as_posix(),
            "about": header.relative_to(root).as_posix(), "items": rows, "answered": answered,
            "unanswered": rows - answered}  # fmt: skip
