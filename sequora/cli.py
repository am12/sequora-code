"""
The ``sequora`` command.

    sequora analyze protein.fasta -q "What does this protein do?" -o result.json
    sequora datalake list
    sequora datalake download required
    sequora check
"""
from __future__ import annotations

import argparse
import errno
import json
import logging
import os
import sys
import textwrap
from pathlib import Path

from . import __version__, load_keys


def read_sequence(arg: str) -> str:
    """A raw sequence, or the single record of a FASTA (or plain sequence) file."""
    path = Path(arg)
    try:
        is_file = path.is_file()
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise
        is_file = False
    if is_file:
        text = path.read_text()
        records = text.count(">")
        if records > 1:
            sys.exit(f"{arg} holds {records} sequences; Sequora analyzes one at a time. "
                     "Split the file, or loop over records with the Python API (see README).")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith(">")]
        seq = "".join(lines)
    else:
        seq = "".join(arg.split())
    if not seq.replace("*", "").isalpha():
        sys.exit("The input is neither a sequence nor a readable FASTA file.")
    return seq


def print_result(result: dict, out: Path | None) -> None:
    # One shape with or without a critic: the delivered claims and summary are
    # always at the top level.
    wrap = textwrap.TextWrapper(width=96, initial_indent="  ", subsequent_indent="  ")
    print("\nSummary")
    print(wrap.fill(result.get("summary") or "(none)"))

    claims = result.get("claims") or []
    print(f"\nClaims ({len(claims)})")
    for i, claim in enumerate(claims, 1):
        conf = claim.get("confidence")
        conf = f"{conf:.2f}" if isinstance(conf, (int, float)) else "  - "
        print(f"  {i:2d}. [{conf}] {claim.get('claim_type', '')}: {claim.get('statement', '')}")
        sources = [f"{e.get('source')}:{e.get('source_id')}" if e.get("source_id") else str(e.get("source"))
                   for e in claim.get("evidence") or []]
        if sources:
            print(f"      evidence: {', '.join(dict.fromkeys(sources))}")

    calls = result.get("tool_calls") or []
    failed = sum(1 for c in calls if not c.get("success"))
    cost = result.get("total_cost_usd")
    seconds = result.get("processing_time") or result.get("total_processing_time")
    line = f"\nTools: {len(calls)} calls ({failed} failed)"
    if isinstance(cost, (int, float)):
        line += f"   Cost: ${cost:.2f}"
    if isinstance(seconds, (int, float)):
        line += f"   Time: {seconds / 60:.1f} min"
    print(line)
    if result.get("truncated"):
        print("Warning: the run hit its turn limit; claims may be incomplete (raise --max-turns).")
    if out:
        print(f"Full result: {out}")


def cmd_analyze(a: argparse.Namespace) -> int:
    from .presets import ALL_PRESETS

    if a.preset not in ALL_PRESETS:
        sys.exit(f"Unknown preset {a.preset!r}; choose from: {', '.join(ALL_PRESETS)}")
    sequence = read_sequence(a.input)
    load_keys()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Export it or write it to ~/.keys/anthropic.key.")

    from sequora import analyze_sequence
    logging.getLogger().setLevel(logging.INFO if a.verbose else logging.WARNING)

    preset = ALL_PRESETS[a.preset]
    overrides = {}
    if a.model:
        overrides["actor_model" if preset.mode == "actor_critic" else "model"] = a.model
    if a.effort:
        overrides["reasoning_effort"] = a.effort
    if a.max_turns:
        overrides["max_turns"] = a.max_turns
    print(f"Sequora {__version__}: {len(sequence)} residues, preset {a.preset} "
          f"({a.model or preset.model or preset.actor_model}). This usually takes a few minutes.",
          file=sys.stderr, flush=True)
    result = analyze_sequence(sequence, preset=a.preset, context=a.question, **overrides)

    out = Path(a.output) if a.output else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str) + "\n")
    if a.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print_result(result, out)
    return 0


def cmd_presets(a: argparse.Namespace) -> int:
    from sequora.presets import ALL_PRESETS
    for name, p in ALL_PRESETS.items():
        model = p.model or f"{p.actor_model} + {p.critic_model} critic"
        print(f"  {name:22s} {model:48s} {p.description}")
    return 0


def cmd_datalake(a: argparse.Namespace) -> int:
    from . import datalake
    if a.action == "list" or a.action is None:
        datalake.print_list()
        return 0
    only = [k.strip() for k in (a.only or "").split(",") if k.strip()]
    bad = [t for t in a.tiers if t not in ("required", "recommended", "optional")]
    if bad:
        sys.exit(f"Unknown tier {bad[0]!r}: use required, recommended or optional, "
                 "or name datasets with --only.")
    tiers = a.tiers or ([] if only else ["required"])
    try:
        keys = datalake.select(tiers, only)
    except ValueError as exc:
        sys.exit(str(exc))
    ctx = datalake.Context(dry_run=a.dry_run)
    if a.threads:
        ctx.threads = a.threads
    try:
        return datalake.download_datasets(keys, ctx, force=a.force)
    except KeyboardInterrupt:
        return 130


def cmd_check(a: argparse.Namespace) -> int:
    from . import check
    load_keys()
    return check.report(show_all=a.all, server=a.server, as_json=a.json)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sequora", description="Sequora: evidence-based sequence annotation.")
    ap.add_argument("--version", action="version", version=f"sequora {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="analyze one sequence",
                       description="Run the agent on one DNA, RNA or protein sequence.")
    p.add_argument("input", help="a sequence, or a FASTA file with one record")
    p.add_argument("-q", "--question", help="what you want to know (default: a general annotation)")
    p.add_argument("-p", "--preset", default="balanced_sonnet", help="model setup (sequora presets)")
    p.add_argument("--model", help="override the preset's model (the actor's, for actor-critic presets)")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"],
                   help="reasoning effort for adaptive-thinking models")
    p.add_argument("--max-turns", type=int, help="limit on agent turns (default from the preset)")
    p.add_argument("-o", "--output", help="write the full result as JSON")
    p.add_argument("--json", action="store_true", help="print the full JSON result instead of a summary")
    p.add_argument("-v", "--verbose", action="store_true", help="show the agent's log")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("presets", help="list model presets")
    p.set_defaults(func=cmd_presets)

    p = sub.add_parser("datalake", help="list or download reference databases",
                       description="List or download the reference databases the tools read.")
    dl = p.add_subparsers(dest="action")
    dl.add_parser("list", help="show datasets, sizes and what is present")
    d = dl.add_parser("download", help="download and build datasets",
                      description="Tiers are cumulative: `recommended` also fetches `required`.")
    d.add_argument("tiers", nargs="*", metavar="TIER",
                   help="required (default), recommended or optional")
    d.add_argument("--only", help="comma-separated dataset names instead of a tier")
    d.add_argument("--force", action="store_true", help="rebuild datasets that are already present")
    d.add_argument("--threads", type=int, help="threads for MMseqs2, bgzip and minimap2")
    d.add_argument("--dry-run", action="store_true", help="print what would run")
    p.set_defaults(func=cmd_datalake)

    p = sub.add_parser("check", help="report which tools can run here")
    p.add_argument("--all", action="store_true", help="also list the ready tools")
    p.add_argument("--server", help="only one MCP server, e.g. protein-analysis")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_check)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    # Importing the package configures INFO logging; the command line shows warnings only.
    logging.getLogger().setLevel(logging.WARNING)
    return a.func(a)
