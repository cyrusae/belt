"""Log probabilities and token ids: how they are kept, and how much room they take.

A lot asks for them in its params (`logprobs`, `top_logprobs`, `return_token_ids`). They
can be hundreds of times larger than the answers, so a plan says where they go and how
many bytes they may take, and the runner holds to it.

Two places to keep them, chosen per lot on the plan:

- `database`: in the response's own columns. Right for small lots.
- `files`: in compressed files under BELT_CAPTURE_DIR, one line per response, each file
  registered as an artifact with its hash when it is closed. The response keeps a pointer
  to its file and line. Right for a study too large for the database.

Either way they are kept in a compact layout: one list of tokens and one of numbers, in
place of an object per token and per alternative. `expand` gives back exactly what the
provider sent.

A capture file is study data that cost money to produce, so it should not exist in one
place only. With BELT_CAPTURE_BACKUP set, belt copies each finished file to a second
place, reads the copy back to check its hash, and records the copy as another location
of the same artifact. The destination is a directory (a second disk) or anything rclone
can reach, written the way rclone writes it (`drive:belt-captures`). A file missing from
the capture directory is fetched back from its copy when it is next read.

    uv run python -m belt.captures register     (files a stopped belt left unregistered)
    uv run python -m belt.captures backup       (copy what has no checked copy yet)
    uv run python -m belt.captures status       (how many files, how many copied)
    uv run python -m belt.captures make-room    (remove copied, unused files if it is full)
    uv run python -m belt.captures make-room --all-sealed
                                                (remove every copied file of a sealed lot now)

When the capture volume is more than 70% full, files that have a checked copy, belong to
a lot that is finished, and have not been written or fetched for 14 days are removed from
it, oldest first. The copy is then the file; reading it brings it back.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import psycopg

from belt import db

STORES = ("database", "files")
ASKS = ("logprobs", "top_logprobs", "return_token_ids")
# Estimates of the compact layout, in bytes, rounded up from measured answers.
PER_TOKEN = 48
PER_ALTERNATIVE = 40
PER_TOKEN_ID = 8
# A lot whose captures could pass this needs its plan to state a storage limit.
ASK_ABOVE = int(os.environ.get("BELT_CAPTURE_ASK_ABOVE_BYTES") or 5 * 10**9)
# Never plan to fill more than this share of what is free.
SHARE_OF_FREE = 0.5
PART_BYTES = int(os.environ.get("BELT_CAPTURE_PART_BYTES") or 10**9)
ENTRY = {"token", "logprob", "bytes", "top_logprobs"}
ALTERNATIVE = {"token", "logprob", "bytes"}


def asked(params: dict) -> dict | None:
    """What a lot's params ask to have captured, or None if nothing."""
    out = {"logprobs": bool(params.get("logprobs")),
           "top_logprobs": int(params.get("top_logprobs") or 0) if params.get("logprobs") else 0,
           "token_ids": bool(params.get("return_token_ids"))}  # fmt: skip
    return out if out["logprobs"] or out["token_ids"] else None


def per_request(params: dict, max_tokens: int, input_tokens: int = 0) -> int:
    """The most one answer's captures can take, in bytes."""
    want = asked(params)
    if not want:
        return 0
    size = 0
    if want["logprobs"]:
        size += max_tokens * (PER_TOKEN + PER_ALTERNATIVE * want["top_logprobs"])
    if want["token_ids"]:
        size += (max_tokens + input_tokens) * PER_TOKEN_ID
    return size


def human(size: int) -> str:
    for unit, scale in (("TB", 10**12), ("GB", 10**9), ("MB", 10**6), ("KB", 10**3)):
        if size >= scale:
            return f"{size / scale:,.1f} {unit}"
    return f"{size} bytes"


def directory() -> Path | None:
    path = os.environ.get("BELT_CAPTURE_DIR")
    return Path(path) if path else None


def free_bytes(conn: psycopg.Connection, store: str) -> int | None:
    """Room left where captures would go, or None if belt cannot tell. For files it is the
    disk's free space. For the database it is the volume's size, which belt has to be told
    (BELT_DB_VOLUME_BYTES), less what the database holds."""
    if store == "files":
        where = directory()
        return shutil.disk_usage(where).free if where and where.is_dir() else None
    volume = os.environ.get("BELT_DB_VOLUME_BYTES")
    if not volume:
        return None
    used = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0]
    return max(int(volume) - used, 0)


# ---- the compact layout ---------------------------------------------------------------------


def _bytes_of(token) -> list[int] | None:
    return list(token.encode("utf-8")) if isinstance(token, str) else None


def compact(content: list) -> dict:
    """A provider's list of per-token entries as lists of tokens and numbers. Anything
    with a shape belt does not know is kept as it came, so nothing is ever lost."""
    plain = all(
        isinstance(e, dict) and set(e) <= ENTRY and isinstance(e.get("token"), str)
        and all(isinstance(a, dict) and set(a) <= ALTERNATIVE and isinstance(a.get("token"), str)
                for a in e.get("top_logprobs") or [])
        and isinstance(e.get("top_logprobs", []), list)
        for e in content
    )  # fmt: skip
    if not plain:
        return {"v": 0, "content": content}
    out = {"v": 1, "tokens": [e["token"] for e in content],
           "logprobs": [e.get("logprob") for e in content]}  # fmt: skip
    if any("top_logprobs" in e for e in content):
        out["top_tokens"] = [[a["token"] for a in e["top_logprobs"]] if "top_logprobs" in e
                             else None for e in content]  # fmt: skip
        out["top_logprobs"] = [[a.get("logprob") for a in e["top_logprobs"]]
                               if "top_logprobs" in e else None for e in content]  # fmt: skip
    # Bytes are kept only where they are not simply the token's own text.
    odd = {str(i): e.get("bytes") for i, e in enumerate(content)
           if ("bytes" in e) and e["bytes"] != _bytes_of(e["token"])}  # fmt: skip
    odd.update({f"{i}.{j}": a.get("bytes") for i, e in enumerate(content)
                for j, a in enumerate(e.get("top_logprobs") or [])
                if ("bytes" in a) and a["bytes"] != _bytes_of(a["token"])})  # fmt: skip
    missing = [str(i) for i, e in enumerate(content) if "bytes" not in e]
    missing += [f"{i}.{j}" for i, e in enumerate(content)
                for j, a in enumerate(e.get("top_logprobs") or []) if "bytes" not in a]  # fmt: skip
    if odd:
        out["bytes"] = odd
    if missing:
        # A server that sends no bytes at all sends none anywhere: say so once.
        entries = len(content) + sum(len(e.get("top_logprobs") or []) for e in content)
        out["no_bytes"] = "all" if len(missing) == entries else missing
    if any("logprob" not in e for e in content) or any(
            "logprob" not in a for e in content for a in e.get("top_logprobs") or []):  # fmt: skip
        return {"v": 0, "content": content}
    return out


def expand(stored) -> list | None:
    """Exactly what the provider sent, from either layout. An older row holds the list
    itself."""
    if stored is None or isinstance(stored, list):
        return stored
    if stored.get("v") == 0:
        return stored["content"]
    odd, missing = stored.get("bytes") or {}, stored.get("no_bytes") or []
    none_at_all = missing == "all"
    missing = set() if none_at_all else set(missing)

    def one(token, logprob, key):
        entry = {"token": token, "logprob": logprob}
        if not none_at_all and key not in missing:
            entry["bytes"] = odd[key] if key in odd else _bytes_of(token)
        return entry

    out = []
    for i, (token, logprob) in enumerate(zip(stored["tokens"], stored["logprobs"], strict=True)):
        entry = one(token, logprob, str(i))
        tops = stored.get("top_tokens")
        if tops is not None and tops[i] is not None:
            entry["top_logprobs"] = [one(t, p, f"{i}.{j}") for j, (t, p) in enumerate(
                zip(tops[i], stored["top_logprobs"][i], strict=True))]  # fmt: skip
        out.append(entry)
    return out


def size_of(logprobs, token_ids, prompt_token_ids) -> int:
    """Bytes these captures take as stored."""
    size = len(json.dumps(logprobs, ensure_ascii=False).encode()) if logprobs else 0
    return size + PER_TOKEN_ID * (len(token_ids or []) + len(prompt_token_ids or []))


# ---- kept in files --------------------------------------------------------------------------


class Writer:
    """One run's captures, appended to compressed files. One line per response. A part is
    closed and registered as an artifact when it is full and when the run ends."""

    def __init__(self, conn: psycopg.Connection, run_id: int, lot_id: int, project: str,
                 project_id: int, root: Path):  # fmt: skip
        self.conn, self.run_id, self.lot_id, self.project_id = conn, run_id, lot_id, project_id
        self.root = root
        self.folder = Path(project) / f"lot-{lot_id}" / f"run-{run_id}"
        self.part, self.line, self.written, self.file = 0, 0, 0, None
        self.failed: str | None = None  # why a write failed, once one has

    def _open(self) -> None:
        (self.root / self.folder).mkdir(parents=True, exist_ok=True)
        self.part += 1
        self.line = self.written = 0
        self.relative = self.folder / f"part-{self.part:04d}.jsonl.gz"
        self.file = gzip.open(self.root / self.relative, "ab")  # noqa: SIM115 (kept open)

    def write(self, response_id: int, request_id: int, logprobs, token_ids,
              prompt_token_ids) -> dict:  # fmt: skip
        """Append one response's captures. Returns the pointer to keep on the response."""
        if self.file is None or self.written >= PART_BYTES:
            self.close()
            self._open()
        row = json.dumps({"response_id": response_id, "request_id": request_id,
                          "logprobs": logprobs, "token_ids": token_ids,
                          "prompt_token_ids": prompt_token_ids}, ensure_ascii=False)  # fmt: skip
        self.file.write(row.encode() + b"\n")
        self.file.flush()  # readable up to here even if belt stops
        self.line += 1
        self.written += len(row) + 1
        return {"file": str(self.relative), "line": self.line}

    def close(self) -> None:
        if self.file is None:
            return
        self.file.close()
        self.file = None
        register(self.conn, self.root, self.relative, self.project_id, self.lot_id, self.run_id)


def register(conn: psycopg.Connection, root: Path, relative: Path, project_id: int,
             lot_id: int, run_id: int) -> int:  # fmt: skip
    """Record a finished capture file as an artifact of its lot, with its hash."""
    path = root / relative
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    artifact_id = conn.execute(
        "INSERT INTO artifact (project_id, sha256, bytes, format, describes, produced_by) "
        "VALUES (%s, %s, %s, 'jsonl.gz', %s, %s) ON CONFLICT (project_id, sha256) "
        "DO UPDATE SET sha256 = EXCLUDED.sha256 RETURNING id",
        (project_id, digest.hexdigest(), path.stat().st_size,
         "log probabilities and token ids, one line per response, in belt's compact layout",
         json.dumps({"belt": "captures", "run_id": run_id, "file": str(relative)})),
    ).fetchone()[0]  # fmt: skip
    conn.execute(
        "INSERT INTO artifact_location (artifact_id, uri, checkable) VALUES (%s, %s, true) "
        "ON CONFLICT DO NOTHING", (artifact_id, "capture://" + str(relative)))  # fmt: skip
    if not conn.execute("SELECT 1 FROM artifact_link WHERE artifact_id = %s AND lot_id = %s",
                        (artifact_id, lot_id)).fetchone():  # fmt: skip
        conn.execute(
            "INSERT INTO artifact_link (artifact_id, lot_id, selector, capture) "
            "VALUES (%s, %s, %s, 'same_pass')",
            (artifact_id, lot_id, json.dumps({"run_id": run_id})))  # fmt: skip
    conn.commit()
    return artifact_id


def register_orphans(conn: psycopg.Connection, root: Path | None = None) -> int:
    """Register capture files that a stopped belt left behind: on disk, pointed to by
    responses, but with no artifact. Files of a run still sending are left alone."""
    root = root or directory()
    if root is None or not root.is_dir():
        return 0
    done = 0
    for path in sorted(root.glob("*/lot-*/run-*/part-*.jsonl.gz")):
        relative = path.relative_to(root)
        if conn.execute("SELECT 1 FROM artifact_location WHERE uri = %s",
                        ("capture://" + str(relative),)).fetchone():  # fmt: skip
            continue
        run_id = int(relative.parts[2].removeprefix("run-"))
        row = conn.execute(
            "SELECT r.state, r.lot_id, p.project_id FROM run r JOIN lot l ON l.id = r.lot_id "
            'JOIN "order" o ON o.id = l.order_id JOIN protocol p ON p.id = o.protocol_id '
            "WHERE r.id = %s", (run_id,)).fetchone()  # fmt: skip
        if row is None or row[0] == "running":
            continue
        register(conn, root, relative, row[2], row[1], run_id)
        done += 1
    return done


# ---- a second copy --------------------------------------------------------------------------

RCLONE_S = 3600  # the longest one copy or one read-back may take


class BackupFailed(RuntimeError):
    pass


def destinations() -> list[str]:
    """Where copies go: one place, or several separated by commas."""
    return [d.strip().rstrip("/") for d in (os.environ.get("BELT_CAPTURE_BACKUP") or "").split(",")
            if d.strip()]  # fmt: skip


def destination() -> str | None:
    found = destinations()
    return ", ".join(found) if found else None


def _is_directory(dest: str) -> bool:
    return dest.startswith("/")


def _rclone(*args: str) -> str:
    """Run rclone and return what it printed. Its settings come from the environment
    (RCLONE_CONFIG, or RCLONE_CONFIG_<NAME>_... for a remote defined there)."""
    try:
        done = subprocess.run(["rclone", "--cache-dir", "/tmp/rclone", *args], check=False,
                              capture_output=True, text=True, timeout=RCLONE_S)  # fmt: skip
    except FileNotFoundError as error:
        raise BackupFailed("rclone is not installed where belt runs.") from error
    except subprocess.TimeoutExpired as error:
        raise BackupFailed(f"rclone took longer than {RCLONE_S} seconds.") from error
    if done.returncode != 0:
        raise BackupFailed(f"rclone exited with {done.returncode}: {done.stderr.strip()[-300:]}")
    return done.stdout


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_out(source: Path, dest: str, relative: str) -> str:
    """Copy one file to the destination and return the hash of the copy as it reads back
    from there. The copy is never trusted on the strength of having been written."""
    if _is_directory(dest):
        target = Path(dest) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        shutil.copyfile(source, partial)
        os.replace(partial, target)
        return _sha256(target)
    _rclone("copyto", "--immutable", str(source), f"{dest}/{relative}")
    # Download it and hash what comes back: works on every kind of remote.
    printed = _rclone("hashsum", "sha256", "--download", f"{dest}/{relative}")
    return printed.split()[0].lower() if printed.split() else ""


def backup(conn: psycopg.Connection, root: Path | None = None, limit: int = 50) -> dict:
    """Copy capture files to every destination where they have no checked copy yet, oldest
    first. Returns how many copies were made and what went wrong, if anything. A copy that
    does not read back with the right hash is not recorded, and is tried again next time."""
    root, wanted = root or directory(), destinations()
    if root is None or not wanted:
        return {"copied": 0, "failed": [], "note": "no capture directory or no destination"}
    copied, failed = 0, []
    for dest in wanted:
        done = _backup_to(conn, root, dest, limit)
        copied += done["copied"]
        failed += done["failed"]
    return {"copied": copied, "failed": failed}


def _backup_to(conn: psycopg.Connection, root: Path, dest: str, limit: int) -> dict:
    rows = conn.execute(
        "SELECT a.id, a.sha256, loc.uri FROM artifact a JOIN artifact_location loc "
        "ON loc.artifact_id = a.id AND loc.uri LIKE 'capture://%%' AND loc.gone_at IS NULL "
        "WHERE NOT EXISTS (SELECT 1 FROM artifact_location b WHERE b.artifact_id = a.id "
        "AND b.uri = %s || '/' || substr(loc.uri, 11) AND b.verified_at IS NOT NULL "
        "AND b.gone_at IS NULL) ORDER BY a.id LIMIT %s",
        ("backup:" + dest, limit),
    ).fetchall()
    copied, failed = 0, []
    for artifact_id, sha256, uri in rows:
        relative = uri.removeprefix("capture://")
        try:
            if not (root / relative).is_file():
                raise BackupFailed("the file is not in the capture directory")
            seen = _copy_out(root / relative, dest, relative)
            if seen != sha256:
                raise BackupFailed(f"the copy reads back as {seen[:12] or 'nothing'}, "
                                   f"not {sha256[:12]}")  # fmt: skip
        except (BackupFailed, OSError) as error:
            failed.append({"file": relative, "why": str(error)[:300]})
            continue
        conn.execute(
            "INSERT INTO artifact_location (artifact_id, uri, checkable, verified_at) "
            "VALUES (%s, %s, true, now()) ON CONFLICT (artifact_id, uri) "
            "DO UPDATE SET verified_at = now(), gone_at = NULL",
            (artifact_id, f"backup:{dest}/{relative}"))  # fmt: skip
        conn.commit()
        copied += 1
    return {"copied": copied, "failed": failed}


def status(conn: psycopg.Connection) -> dict:
    """How many capture files there are and how many have a checked copy somewhere else."""
    files, copied, size = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE EXISTS (SELECT 1 FROM artifact_location b "
        "WHERE b.artifact_id = a.id AND b.uri LIKE 'backup:%%' AND b.verified_at IS NOT NULL "
        "AND b.gone_at IS NULL)), COALESCE(sum(a.bytes), 0) FROM artifact a "
        "WHERE EXISTS (SELECT 1 FROM artifact_location loc WHERE loc.artifact_id = a.id "
        "AND loc.uri LIKE 'capture://%%')"
    ).fetchone()
    return {"files": files, "with_a_checked_copy": copied, "only_copy": files - copied,
            "bytes": int(size), "destination": destination(),
            "kept_here": conn.execute(
                "SELECT count(*) FROM artifact_location WHERE uri LIKE 'capture://%%' "
                "AND gone_at IS NULL").fetchone()[0]}  # fmt: skip


# ---- making room ----------------------------------------------------------------------------
# The capture volume is where files are written and first read; the copies are where they
# are kept. When the volume fills, files that are safely copied and no longer in use are
# removed from it. Reading one later fetches it back from its copy.

FULL_ABOVE = float(os.environ.get("BELT_CAPTURE_FULL_ABOVE") or 0.70)
KEEP_HERE_DAYS = float(os.environ.get("BELT_CAPTURE_KEEP_DAYS") or 14)
# Close to full, a sealed lot's files are given a day and not a fortnight: they come back
# when read, and a full volume is the worse problem.
PRESSURE_ABOVE = float(os.environ.get("BELT_CAPTURE_PRESSURE_ABOVE") or 0.90)
PRESSURE_KEEP_DAYS = 1.0
# How many checked copies a file needs elsewhere before it may leave the volume.
COPIES_NEEDED = int(os.environ.get("BELT_CAPTURE_COPIES_BEFORE_REMOVAL") or 1)


def volume_fullness(root: Path | None = None) -> float | None:
    """The share of the capture volume in use, or None if there is none."""
    root = root or directory()
    if root is None or not root.is_dir():
        return None
    usage = shutil.disk_usage(root)
    return usage.used / usage.total


def committed_bytes(conn: psycopg.Connection, store: str) -> int:
    """Room that plans already approved or asked for may still take in this store: each
    lot's storage limit, less what it has stored so far."""
    return int(conn.execute(
        "SELECT COALESCE(sum(GREATEST(pl.storage_limit - COALESCE((SELECT sum(r.stored_bytes) "
        "FROM run r WHERE r.plan_id = pl.plan_id AND r.lot_id = pl.lot_id), 0), 0)), 0) "
        "FROM plan_lot pl JOIN plan p ON p.id = pl.plan_id "
        "WHERE p.status IN ('pending', 'approved', 'paused') AND pl.capture_store = %s",
        (store,)).fetchone()[0])  # fmt: skip


def make_room(conn: psycopg.Connection, root: Path | None = None, fullness=None,
              now: float | None = None, everything: bool = False) -> dict:  # fmt: skip
    """Remove capture files from the volume, oldest first, until it is no fuller than
    FULL_ABOVE. A file may go only if all of these hold:

    - it has at least COPIES_NEEDED checked copies elsewhere;
    - its lot is sealed, or no live plan covers the lot and nothing is running on it;
    - nothing has written or restored it for KEEP_HERE_DAYS. Above PRESSURE_ABOVE that
      shrinks to a day for a sealed lot's files.

    However full the volume is, a file that fails any of these stays. `fullness()` gives
    the share of the volume in use; it is a parameter so a test can say.

    `everything` is for a person who wants the volume cleared: every file of a sealed
    lot that has its copies goes, however empty the volume and however recent the file."""
    import time

    root = root or directory()
    if root is None or not root.is_dir():
        return {"removed": 0, "freed_bytes": 0, "note": "no capture directory"}
    if fullness is None:
        def fullness() -> float:
            usage = shutil.disk_usage(root)
            return usage.used / usage.total
    if not everything and fullness() <= FULL_ABOVE:
        return {"removed": 0, "freed_bytes": 0}
    now = now or time.time()
    rows = conn.execute(
        "SELECT loc.id, loc.uri, a.bytes, l.sealed_at IS NOT NULL FROM artifact a "
        "JOIN artifact_location loc "
        "ON loc.artifact_id = a.id AND loc.uri LIKE 'capture://%%' AND loc.gone_at IS NULL "
        "JOIN artifact_link k ON k.artifact_id = a.id AND k.lot_id IS NOT NULL "
        "JOIN lot l ON l.id = k.lot_id WHERE (SELECT count(*) FROM artifact_location b "
        "WHERE b.artifact_id = a.id AND b.uri LIKE 'backup:%%' AND b.verified_at IS NOT NULL "
        "AND b.gone_at IS NULL) >= %s AND (l.sealed_at IS NOT NULL OR NOT EXISTS (SELECT 1 "
        "FROM plan_lot pl JOIN plan p ON p.id = pl.plan_id WHERE pl.lot_id = l.id "
        "AND p.status IN ('approved', 'paused'))) AND NOT EXISTS (SELECT 1 FROM run r "
        "WHERE r.lot_id = l.id AND r.state IN ('running', 'submitted')) ORDER BY a.id",
        (COPIES_NEEDED,),
    ).fetchall()
    removed = freed = 0
    for location_id, uri, size, sealed in rows:
        path = root / uri.removeprefix("capture://")
        if everything:
            if not sealed:
                continue
        else:
            full = fullness()
            if full <= FULL_ABOVE:
                break
            days = PRESSURE_KEEP_DAYS if sealed and full > PRESSURE_ABOVE else KEEP_HERE_DAYS
            if path.is_file() and now - path.stat().st_mtime < days * 86400:
                continue  # written or brought back recently: still in use
        path.unlink(missing_ok=True)
        conn.execute("UPDATE artifact_location SET gone_at = now() WHERE id = %s", (location_id,))
        conn.commit()
        removed += 1
        freed += int(size or 0)
    return {"removed": removed, "freed_bytes": freed, "still_too_full": fullness() > FULL_ABOVE}


def restore(conn: psycopg.Connection, relative: str, root: Path) -> bool:
    """Bring a capture file back from its copy, if it has one that still has the right
    hash. True if the file is in the capture directory afterwards."""
    row = conn.execute(
        "SELECT a.sha256, b.uri FROM artifact a JOIN artifact_location loc "
        "ON loc.artifact_id = a.id AND loc.uri = %s JOIN artifact_location b "
        "ON b.artifact_id = a.id AND b.uri LIKE 'backup:%%' AND b.gone_at IS NULL "
        "ORDER BY b.verified_at DESC NULLS LAST LIMIT 1", ("capture://" + relative,)).fetchone()  # fmt: skip
    if row is None:
        return False
    sha256, kept = row[0], row[1].removeprefix("backup:")
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".restoring")
    try:
        if _is_directory(kept):
            shutil.copyfile(kept, partial)
        else:
            _rclone("copyto", kept, str(partial))
        if _sha256(partial) != sha256:
            raise BackupFailed("the copy no longer has the hash that was recorded")
    except (BackupFailed, OSError):
        partial.unlink(missing_ok=True)
        return False
    os.replace(partial, target)
    conn.execute("UPDATE artifact_location SET gone_at = NULL WHERE uri = %s",
                 ("capture://" + relative,))  # fmt: skip
    conn.commit()
    return True


def read(conn: psycopg.Connection, response_id: int, root: Path | None = None) -> dict | None:
    """A response's captures from wherever they are kept, as the provider sent them."""
    row = conn.execute(
        "SELECT logprobs, token_ids, extra->'prompt_token_ids', extra->'captured' "
        "FROM response WHERE id = %s", (response_id,)).fetchone()  # fmt: skip
    if row is None:
        return None
    logprobs, token_ids, prompt_ids, pointer = row
    store = "database"
    if pointer:
        store, root = "files", root or directory()
        if root is None:
            raise FileNotFoundError("BELT_CAPTURE_DIR is not set, so the capture files "
                                    "cannot be read here.")  # fmt: skip
        if not (root / pointer["file"]).is_file() and not restore(conn, pointer["file"], root):
            raise FileNotFoundError(f"{pointer['file']} is not in the capture directory and "
                                    "has no usable copy.")  # fmt: skip
        with gzip.open(root / pointer["file"], "rb") as f:
            for n, line in enumerate(f, 1):
                if n == pointer["line"]:
                    kept = json.loads(line)
                    break
            else:
                raise FileNotFoundError(f"{pointer['file']} has no line {pointer['line']}.")
        if kept["response_id"] != response_id:
            raise ValueError(f"{pointer['file']} line {pointer['line']} is another response's.")
        logprobs, token_ids, prompt_ids = (kept["logprobs"], kept["token_ids"],
                                           kept["prompt_token_ids"])  # fmt: skip
    if logprobs is None and token_ids is None and prompt_ids is None:
        return None
    return {"response_id": response_id, "kept_in": store, "logprobs": expand(logprobs),
            "token_ids": token_ids, "prompt_token_ids": prompt_ids}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args not in (["register"], ["backup"], ["status"], ["make-room"],
                    ["make-room", "--all-sealed"]):  # fmt: skip
        print("usage: python -m belt.captures register | backup | status | "
              "make-room [--all-sealed]")  # fmt: skip
        return 1
    with db.connect() as conn:
        if args == ["register"]:
            print(f"registered {register_orphans(conn)} capture file(s)")
            return 0
        if args[0] == "make-room":
            done = make_room(conn, everything="--all-sealed" in args)
            print(f"removed {done['removed']} file(s) from the capture volume, "
                  f"{human(done['freed_bytes'])}"
                  + ("; it is still fuller than it should be: nothing else may go yet"
                     if done.get("still_too_full") else ""))  # fmt: skip
            return 0
        if args == ["backup"]:
            if destination() is None:
                print("BELT_CAPTURE_BACKUP is not set, so there is nowhere to copy to.")
                return 1
            done = backup(conn, limit=10**6)
            print(f"copied {done['copied']} file(s)")
            for f in done["failed"]:
                print(f"  not copied: {f['file']}: {f['why']}")
        s = status(conn)
        print(f"{s['files']} capture file(s), {human(s['bytes'])}; {s['kept_here']} on the "
              f"capture volume; {s['with_a_checked_copy']} with a checked copy, "
              f"{s['only_copy']} in one place only; copies go to: "
              f"{s['destination'] or 'nowhere (none set)'}")  # fmt: skip
        return 1 if args == ["backup"] and done["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
