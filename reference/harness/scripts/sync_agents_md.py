"""Sync templates/AGENTS.md (and CLAUDE.md, STATUS.md stub) into sibling paper repos.

First run: writes AGENTS.md with a "This paper" section built from the paper table in
DAY-ONE-MORNING-PLAN.md. Later runs: replace only the text ABOVE "## This paper",
preserving each repo's paper-specific section. STATUS.md / DEVIATIONS.md are created if missing, never overwritten.
Usage: uv run --no-project scripts/sync_agents_md.py
"""
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent
ROOT = HARNESS.parent
MARK = "## This paper"
COMPLICATIONS = {
    "value-entanglement": "Authors have not yet released code or human rating data (promised with camera-ready; contact author on leave). Human ratings are needed for the claim; work around and document.",
    "metaphor": "Poetry dataset is under NDA and unavailable; authors do not want attack prompts public. Organizers have been asked whether this is viable (2026-11-30). Do not generate or publish attack prompts until a human confirms the approach.",
}


def paper_rows():
    lines = (HARNESS / "DAY-ONE-MORNING-PLAN.md").read_text().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("| Paper"))
    for l in lines[hdr + 2:]:
        if not l.startswith("|"):
            break
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        yield {"title": c[0], "arxiv": c[1], "folder": c[2].strip("`"), "claim": c[3],
               "task": c[4], "code": c[5], "data": c[6]}


def paper_section(p):
    s = (f"**{p['title']}** — {p['arxiv']}\n\n"
         f"### Official HF claim (verbatim, as of 2026-11-30)\n> {p['claim']}\n\n"
         f"### Official HF task (verbatim)\n> {p['task']}\n\n"
         f"- **Code:** {p['code']}\n- **Data:** {p['data']}\n")
    if p["folder"] in COMPLICATIONS:
        s += f"- **Known complication:** {COMPLICATIONS[p['folder']]}\n"
    return s + "\n### Paper-specific notes\n_(Add here; sync preserves this section.)_\n"


def write_repo(folder, section):
    repo = ROOT / folder
    tmpl = (HARNESS / "templates/AGENTS.md").read_text().replace("{{FOLDER}}", folder)
    head = tmpl.split(MARK)[0]
    target = repo / "AGENTS.md"
    if target.exists() and MARK in target.read_text():
        tail = MARK + target.read_text().split(MARK, 1)[1]
    else:
        tail = MARK + "\n" + section
    target.write_text(head + tail)
    (repo / "CLAUDE.md").write_text((HARNESS / "templates/CLAUDE.md").read_text())
    for name, body in {"STATUS.md": STATUS, "DEVIATIONS.md": DEVIATIONS}.items():
        if not (repo / name).exists():
            (repo / name).write_text(body)
    print("synced", folder)


STATUS = """# STATUS

## Current state
_Not started._

## Next steps
-

## Blocked / open questions for humans
-

## Spend ledger
| Date | Batch | Provider | Est. $ | Actual $ | Cumulative since last approval | Approved by |
|---|---|---|---|---|---|---|

## Human involvement log
-

## Log (newest first; sign entries: timestamp · tool / model / user)
"""
DEVIATIONS = "# Deviations from the paper\n\n| What | Paper | Ours | Why |\n|---|---|---|---|\n"

# Repos that manage their own AGENTS.md and do not use the harness (decided by Cyrus 2026-12-02).
SKIP = {"belief-agency"}

if __name__ == "__main__":
    for p in paper_rows():
        if p["folder"] in SKIP:
            print(f"skipped {p['folder']} (independent of harness)")
            continue
        write_repo(p["folder"], paper_section(p))
    write_repo("harness", "This repo is the shared harness, not a paper. See DAY-ONE-MORNING-PLAN.md (Harness section) for requirements.\n")
