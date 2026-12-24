"""Drop shard reports that recorded no real evaluation, so the next launch re-runs them.

    python scripts/heal_shard_reports.py <spec-root> [--apply]

A shard report is kept when it reached a real verdict (`completed`) or a real, attributable
failure (plan invalid, review rejected, acquisition timeout, quota). Reports whose only content
is `incomplete`/empty come from an interrupted client, not from the evaluator, and would
otherwise be treated as final and never retried. Atom-split shards keep their reports in
`atom_splits/<kind>/<shard>/report*`, so they are healed too.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

KEEP = ("completed", "failed")
REAL_FAILURE = ("invalid attempts", "review not published", "acquisition")
# An evaluator edit, a killed client or a restart is not a verdict about the game: retry it.
# Throttling, infrastructure, a provider that rejects its own model name, and token-accounting
# errors are not verdicts either; they are retried when capacity or configuration returns.
INFRASTRUCTURE = ("evaluator code changed", "incomplete", "uncertain prior post", "quota", "429",
                  "could not resolve host", "curl failed", "connection",
                  "supported api model names", "invalid_request_error", "model_not_found",
                  "502 bad gateway", "503 service unavailable", "504 gateway", "gateway time-out",
                  "gateway timeout", "http 401", "http 403", "unauthorized", "authentication",
                  "nodename nor servname", "name or service not known", "errno 8",
                  "temporary failure in name resolution", "failed to resolve",
                  "token limit")
REPORT_GLOBS = ("*/*/parent_shards/*/report*/*.json",
                "*/*/parent_shards/*/atom_splits/*/*/report*/*.json")


def verdict(report: dict) -> tuple[str, str]:
    rounds = report.get("rounds") or []
    row = rounds[-1] if rounds else {}
    status = row.get("task_status") or ""
    text = str(row.get("specification_error") or "") + str(
        ((row.get("run") or {}).get("metrics") or {}).get("evaluation_attempt") or "")
    return status, text


def adapter_blocked(report: dict) -> bool:
    """A withheld adapter route is a diagnosis, not an interruption: a retry rebuilds it the same."""
    rounds = report.get("rounds") or []
    row = rounds[-1] if rounds else {}
    evidence = ((row.get("run") or {}).get("metrics") or {}).get("scene_evidence") or {}
    return str(evidence.get("admission_status") or "") == "blocked"


def report_paths(root: Path):
    for pattern in REPORT_GLOBS:
        yield from root.glob(pattern)


def is_stale(report: dict) -> bool:
    status, text = verdict(report)
    if status in KEEP:
        return False
    if adapter_blocked(report):
        return False
    if any(marker in text.lower() for marker in INFRASTRUCTURE):
        return True
    return not any(marker in text.lower() for marker in REAL_FAILURE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("spec_root", type=Path)
    parser.add_argument("--apply", action="store_true", help="delete instead of only reporting")
    args = parser.parse_args()
    counts = Counter()
    stale: list[Path] = []
    for report in report_paths(args.spec_root):
        try:
            document = json.loads(report.read_text())
        except ValueError:
            stale.append(report)
            counts["unreadable"] += 1
            continue
        if not is_stale(document):
            counts["kept"] += 1
            continue
        stale.append(report)
        counts[f"stale:{verdict(document)[0] or 'running'}"] += 1
    for path in stale:
        if args.apply:
            path.unlink()
    print(json.dumps({"counts": dict(counts), "stale": len(stale), "applied": args.apply},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
