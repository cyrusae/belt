"""Command line: harness estimate | check | run | status | spend | approve | cache stats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from harness import spend as spend_ledger
from harness.cache import Cache
from harness.config import Settings
from harness.models import Batch
from harness.preflight import MODES, check_table, preflight
from harness.records import find_progress_files, read_status
from harness.runner import RefusedToRun, run_batch

app = typer.Typer(help="Shared model-call harness: estimate, run, monitor and approve spending.")
cache_app = typer.Typer(help="Inspect the request cache.")
app.add_typer(cache_app, name="cache")
spend_app = typer.Typer(
    help="Spend per repo and source (no subcommand), or `spend compact` to shrink a ledger.",
    invoke_without_command=True,
)
app.add_typer(spend_app, name="spend")
console = Console()

ConfigOpt = typer.Option(None, "--config", help="Path to harness.toml (default: search upward).")
StrictOpt = typer.Option(
    False, "--strict-preflight",
    help="Refuse (instead of warning) when a provider listing cannot be read for the preflight.",
)  # fmt: skip


@app.command()
def estimate(
    batchfile: Path, config: Path | None = ConfigOpt, strict_preflight: bool = StrictOpt
) -> None:
    """Show the cost estimate for a batchfile. Spends nothing. Runs the preflight check first."""
    settings = Settings.load(config)
    try:
        est = Batch.from_file(batchfile).estimate(
            settings=settings, strict_preflight=strict_preflight or None
        )
    except RefusedToRun as exc:
        console.print(f"[red]Preflight refused:[/red] {exc}")
        raise typer.Exit(1) from exc
    for key, value in est.to_dict().items():
        console.print(f"{key}: {value}")
    if not est.priced:
        console.print("[yellow]No price known for this model; cost shown as $0.[/yellow]")
    _print_budget(est)
    if est.exceeds_cap:
        console.print(
            f"[red]Over the {est.source} batch cap (${est.batch_cap_usd:.2f}): "
            "running needs --approve.[/red]"
        )
    if est.exceeds_budget:
        console.print(f"[red]Would cross the {est.source} budget: running needs --over-budget.[/red]")
    if est.exceeds_personal_budget:
        console.print(
            f"[red]Would cross your personal {est.source} budget: running needs --over-budget.[/red]"
        )


def _print_budget(est) -> None:
    """One line: spent so far / budget / remaining after this batch (worst case)."""
    if est.budget_usd is None:
        console.print(f"{est.source} spent so far: ${est.spent_usd:.2f} (no budget set)")
    else:
        console.print(
            f"{est.source} budget: spent so far ${est.spent_usd:.2f} / budget ${est.budget_usd:.2f} / "
            f"remaining after this batch (worst case) ${est.remaining_after_usd:.2f}"
        )
    if est.personal_budget_usd is not None:
        console.print(
            f"{est.source} personal budget for account {est.account} (all repos): spent so far "
            f"${est.personal_spent_usd:.2f} / budget ${est.personal_budget_usd:.2f} / remaining "
            f"after this batch (worst case) ${est.personal_remaining_after_usd:.2f}"
        )


@app.command()
def run(
    batchfile: Path,
    approve: bool = typer.Option(False, "--approve", help="Allow a batch over the cap."),
    over_budget: bool = typer.Option(
        False, "--over-budget", help="Allow a batch that would cross the source's total budget."
    ),
    config: Path | None = ConfigOpt,
    strict_preflight: bool = StrictOpt,
) -> None:
    """Run a batchfile."""
    settings = Settings.load(config)
    try:
        result = run_batch(
            Batch.from_file(batchfile), approve=approve, settings=settings,
            strict_preflight=strict_preflight or None, over_budget=over_budget,
        )  # fmt: skip
    except RefusedToRun as exc:
        console.print(f"[red]Not run:[/red] {exc}")
        raise typer.Exit(1) from exc
    _print_budget(result.estimate)
    _print_summary(result)
    if result.exit_code:
        raise typer.Exit(result.exit_code)


@app.command()
def check(
    batchfile: Path, config: Path | None = ConfigOpt, strict_preflight: bool = StrictOpt
) -> None:
    """Preflight only: show which modes and providers serve the model, and whether this batch is OK.

    Makes free listing calls only (cached for an hour); sends no request and spends nothing.
    """
    settings = Settings.load(config)
    batch = Batch.from_file(batchfile)
    try:
        report = preflight(batch, settings, strict_preflight=strict_preflight or None)
        sup = report.support
        error = None
    except RefusedToRun as exc:
        error, sup = str(exc), None
    if (
        sup is None and error is not None
    ):  # refused: still show the table if the listing is readable
        try:
            sup = check_table(batch, settings)
        except Exception:  # noqa: BLE001  (the refusal itself is already the message)
            sup = None
    _print_support(batch, sup)
    if error:
        console.print(f"[red]Preflight refused:[/red] {error}")
        raise typer.Exit(1)
    if report.skipped:
        console.print(
            f"[yellow]Preflight NOT done (listing unreachable): {report.skipped}[/yellow]"
        )
        raise typer.Exit(2)
    pin = ",".join(batch.provider_pin or []) or "(none)"
    console.print(f"[green]OK[/green]: mode={batch.mode} pin={pin} is available for {batch.model}.")


def _print_support(batch: Batch, sup) -> None:
    if sup is None:
        return
    console.print(f"{batch.model} via {batch.provider}")
    if sup.note:
        console.print(f"Modal endpoint configured: {sup.note} (not contacted)")
    if sup.decision_only:
        console.print(
            "[cyan]Decision-only model[/cyan] (System One; output_modalities "
            f"{sup.output_modalities}): POST /api/alpha/decisions, sync mode only, "
            "DecisionRequest only (no chat)."
        )
    providers = sorted(set().union(*(getattr(sup, m) or set() for m in MODES)))
    if not providers:
        console.print("[yellow]No provider serves this model in any mode.[/yellow]")
        return
    table = Table("provider", *MODES)
    for name in providers:
        cells = [
            ("yes" if getattr(sup, m) is not None and name in getattr(sup, m) else "-")
            for m in MODES
        ]
        table.add_row(name, *cells)
    console.print(table)


def _print_summary(result) -> None:
    c = result.counts
    ok = c["done"] - c["errors"] - c["cached"]
    colour = {"completed": "green", "completed_with_errors": "yellow", "failed": "red"}[result.status]
    console.print(f"[{colour}]{result.status}[/{colour}] (run {result.state})")
    console.print(
        f"ok: {ok}, cached: {c['cached']}, errored: {c['errors']}, not run: {result.not_run}"
    )
    if c["last_error"]:
        console.print(f"last error: {c['last_error']}")
    if result.reasoning_unsaved:
        console.print(
            f"[yellow]Warning: {result.reasoning_unsaved} row(s) have reasoning_tokens > 0 but "
            "no saved reasoning text (see reasoning_kind).[/yellow]"
        )
    console.print(f"spend ${result.total_cost_usd:.6f}; logs in {result.run_dir}")
    if result.exit_code:
        console.print(f"[red]Exiting with code {result.exit_code}.[/red] See calls.jsonl for errors.")


@app.command()
def status(path: Annotated[Path | None, typer.Argument()] = None, config: Path | None = ConfigOpt) -> None:
    """List active and recent batches. A running batch with an old heartbeat shows STALLED."""
    root = path or Settings.load(config).root
    files = find_progress_files(Path(root))
    if not files:
        console.print("No batches found.")
        return
    table = Table(
        "batch run", "state", "done/total", "errors", "cached", "spend $", "last error", "batch ids"
    )
    for f in files[:20]:
        s = read_status(f)
        # A finished run shows its outcome (completed / completed_with_errors / failed).
        state = "[red]STALLED[/red]" if s["stalled"] else (s.get("status") or s["state"])
        table.add_row(
            f"{f.parent.parent.name} {f.parent.name}", state, f"{s['done']}/{s['total']}",
            str(s["errors"]), str(s["cached"]), f"{s['spend_usd']:.6f}", str(s["last_error"] or ""),
            ", ".join(s.get("batch_ids", [])),
        )  # fmt: skip
    console.print(table)


@app.command("batch-collect")
def batch_collect(
    run_dir: Path,
    offline: bool = typer.Option(
        False, "--offline", help="Re-parse the saved batch_output.jsonl; no network access."
    ),
) -> None:
    """Finish a `mode="batch"` run: poll the saved OpenRouter batch id(s) and log the results.

    Also repairs a run whose rows were logged as errors by a parse problem: the results are
    fetched again (a free GET) and the errored rows are replaced by appended, corrected rows.
    """
    run_dir = Path(run_dir).resolve()
    settings = Settings.load(start=run_dir)
    batch_file = run_dir / "batch.json"
    if not batch_file.is_file():
        console.print(f"[red]No batch.json in {run_dir}; is this a batch-mode run folder?[/red]")
        raise typer.Exit(1)
    batch = Batch.model_validate_json(batch_file.read_text(encoding="utf-8"))
    result = run_batch(batch, settings=settings, resume_dir=run_dir, offline=offline)
    _print_summary(result)
    if result.exit_code:
        raise typer.Exit(result.exit_code)


@app.command()
def reparse(run_dir: Path) -> None:
    """Rebuild the parsed fields of a finished run from its saved raw responses. No network.

    Reads responses.jsonl (sync/flex) or batch_output.jsonl (batch), re-parses with the current
    code (reasoning_details, reasoning_kind, <think> splitting) and appends corrected rows to
    calls.jsonl; the last row per request wins. Never deletes or rewrites anything.
    """
    from harness.reparse import reparse_run

    try:
        res = reparse_run(Path(run_dir).resolve())
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(
        f"reparsed from {res['source']}: {res['appended']} corrected row(s) appended, "
        f"{res['unchanged']} unchanged, {res['no_raw']} with no raw response saved"
    )
    if res["no_raw"] and res["source"] == "calls.jsonl":
        console.print("[yellow]No raw responses saved: only <think> splitting was applied.[/yellow]")


@app.command("trackio-import")
def trackio_import(
    runs_dir: Path,
    project: str | None = typer.Option(None, "--project", help="Trackio project (default: repo)."),
    replace: bool = typer.Option(False, "--replace", help="Re-import runs already present."),
    config: Path | None = ConfigOpt,
) -> None:
    """Backfill Trackio from existing run folders (manifest.json + calls.jsonl). Repeatable."""
    from harness import track

    if not track.available():
        console.print("[red]trackio is not installed (uv add trackio).[/red]")
        raise typer.Exit(1)
    settings = Settings.load(config, start=runs_dir.resolve())
    root = settings.root if settings.root != runs_dir.resolve() else runs_dir.resolve().parent
    name = project or track.project_name(root, settings.trackio_project)
    res = track.import_runs(runs_dir, name, root=root, replace=replace)
    console.print(
        f"project [bold]{name}[/bold]: imported {len(res['imported'])}, "
        f"replaced {len(res['replaced'])}, skipped {len(res['skipped'])} (already there), "
        f"{len(res['problems'])} to look at"
    )
    for where, why in res["problems"]:
        console.print(f"  [yellow]{where}: {why}[/yellow]")


@spend_app.callback()
def spend(ctx: typer.Context, config: Path | None = ConfigOpt) -> None:
    """Spend per repo, per funding source across all repos, and this repo's limits."""
    if ctx.invoked_subcommand is not None:
        return
    settings = Settings.load(config)
    totals = spend_ledger.spend_across_repos(settings.root)
    manual_repo = spend_ledger.manual_by_repo_source(settings.root)
    table = Table("repo", "spent $")
    for repo, amount in totals.items():
        table.add_row(repo + (" (manual)" if repo in manual_repo else ""), f"{amount:.6f}")
    table.add_row("[bold]project total[/bold]", f"{sum(totals.values()):.6f}")
    console.print(table)

    by_repo = spend_ledger.spend_by_repo_source(settings.root)
    sources = sorted({s for per in by_repo.values() for s in per})
    table = Table("source", "repo", "spent $", title="Per funding source, all repos")
    for source in sources:
        per_repo = {r: per[source] for r, per in by_repo.items() if source in per}
        table.add_row(f"[bold]{source}[/bold]", "[bold]all repos[/bold]", f"{sum(per_repo.values()):.6f}")
        for repo, amount in per_repo.items():
            mark = " (manual)" if source in manual_repo.get(repo, {}) else ""
            table.add_row("", repo + mark, f"{amount:.6f}")
    console.print(table)

    by_account = spend_ledger.spend_by_account_source(settings.root)
    manual_acct = spend_ledger.manual_by_account_source(settings.root)
    table = Table("account", "source", "spent $", title="Per account x source, all repos")
    for account in sorted(by_account):
        for source, amount in sorted(by_account[account].items()):
            mark = " (manual)" if source in manual_acct.get(account, {}) else ""
            table.add_row(account, source + mark, f"{amount:.6f}")
    console.print(table)
    if manual_repo:
        console.print(
            "(manual) = includes hand-written manual_total rows (repos without the harness); "
            "counted in these totals and personal budgets, not in caps or checkpoints."
        )

    here = spend_ledger.spend_by_source(settings.spend_path)
    since = spend_ledger.since_approval_by_source(settings.spend_path)
    console.print(f"This repo ({settings.root.name}):")
    for source in sorted(set(here) | set(settings.spend)):
        limits = settings.source_limits(source)
        line = f"  {source}: ${since.get(source, 0.0):.6f} since last approval"
        if limits.checkpoint_usd is not None:
            line += f" (checkpoint ${limits.checkpoint_usd:.2f})"
        if limits.budget_usd is not None:
            left = limits.budget_usd - here.get(source, 0.0)
            line += f"; budget ${limits.budget_usd:.2f}, spent ${here.get(source, 0.0):.6f}, remaining ${left:.6f}"
        console.print(line)


@spend_app.command("compact")
def spend_compact(
    repo: Annotated[
        Path | None, typer.Option("--repo", help="Repo folder (default: found from harness.toml).")
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Report only; change nothing.")] = False,
    config: Path | None = ConfigOpt,
) -> None:
    """Rewrite an old one-row-per-call spend.jsonl as one run_total row per run (totals must match)."""
    path = (repo / "spend.jsonl") if repo else Settings.load(config).spend_path
    if not path.is_file():
        console.print(f"[red]No ledger at {path}[/red]")
        raise typer.Exit(1)
    try:
        info = spend_ledger.compact_ledger(path, dry_run=dry_run)
    except spend_ledger.CompactError as exc:
        console.print(f"[red]Refused: {exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(
        f"{path}: {info['lines_before']} lines / {info['bytes_before']:,} bytes -> "
        f"{info['lines_after']} lines / {info['bytes_after']:,} bytes"
    )
    console.print("Totals identical before and after (per source, account, since last approval): "
                  + ", ".join(f"{k} ${v:.6f}" for k, v in sorted(info["totals"]["by_source"].items())))
    if not info["changed"]:
        console.print("Nothing to compact.")
    elif dry_run:
        console.print("Dry run: nothing written.")
    else:
        console.print(f"Original saved to {info['backup']}")


@app.command()
def approve(
    note: str = typer.Option(..., "--note", help="Why spending may continue."),
    user: str | None = typer.Option(None, "--user", help="Your name (default: HARNESS_USER/login)."),
    source: str | None = typer.Option(
        None, "--source", help="Approve one funding source (e.g. openrouter). Default: all."
    ),
    config: Path | None = ConfigOpt,
) -> None:
    """Record a human approval; resets the checkpoint counter (one source, or all)."""
    settings = Settings.load(config)
    entry = spend_ledger.append_approval(settings.spend_path, note, user, source)
    what = source or "all sources"
    console.print(
        f"Approved {what} by {entry['user']} (${entry['spend_before_approval_usd']:.2f} so far)."
    )


@cache_app.command("stats")
def cache_stats(config: Path | None = ConfigOpt) -> None:
    """How many responses are cached and what they originally cost."""
    settings = Settings.load(config)
    cache = Cache(settings.cache_path)
    console.print(json.dumps(cache.stats(), indent=2))
    cache.close()
