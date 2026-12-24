"""Recount atom verdicts from existing trajectory reports.

A parent only earns credit when all its required checks pass. This command
also counts individual checks from unsuccessful parents. It prints one row
per checkpoint and can write the counts to a separate JSON file.

    python scripts/hardbench_atom_pass_rate.py REPORT.json [REPORT.json ...] [--json OUT.json]
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.score_statistics import atom_statistics, judge_diagnostics


def report_rows(path):
    """One row per evaluated checkpoint: the saved summary and the atoms recounted from verdicts."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    task = next((item.get("task_id") for item in document.get("rounds", []) if item.get("task_id")), None)
    rows = []
    for item in document.get("rounds", []):
        run = item.get("run") or {}
        # A criterion is scored at most once; a duplicated row cannot move the count either.
        saved = {}
        for row in run.get("judge_results", []):
            saved.setdefault(row.get("criterion_id"), row)
        parents = [{"weight": criterion.get("weight", 1),
                    "diagnostics": judge_diagnostics(saved.get(criterion["id"]))}
                   for criterion in item.get("criteria", [])]
        if not parents:
            continue
        counts = atom_statistics(parents)
        summary = document.get("summary") or {}
        rows.append({
            "report": Path(path).name, "task": task, "checkpoint": item.get("checkpoint"),
            "run_status": run.get("status") or item.get("task_status"),
            "policy": ((summary.get("evaluation_policy") or {}).get("name")),
            "parents_passed": sum(1 for criterion in item.get("criteria", [])
                                  if (saved.get(criterion["id"]) or {}).get("passed") is True),
            "parents_total": len(parents), **counts})
    return rows


HEADERS = ("report", "task", "cp", "policy", "atoms", "PASS", "FAIL", "UNKNOWN", "withheld",
           "pass/all", "pass/decisive", "withheld%", "weighted", "parents")


def line(row):
    own, total = row["own_evidence"], row["total"]
    percent = lambda value: "-" if value is None else f"{value:.1%}"
    return " | ".join(str(value) for value in (
        row["report"][:28], row["task"] or "-", row["checkpoint"], row["policy"] or "-", total,
        own["PASS"], own["FAIL"], own["UNKNOWN"], own["BLOCKED_ADAPTER"],
        percent(row["pass_rate_all"]), percent(row["pass_rate_decisive"]), percent(row["withheld_rate"]),
        percent(row["parent_weighted_pass_rate"]), f"{row['parents_passed']}/{row['parents_total']}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, help="Also write every row and its full breakdown here")
    args = parser.parse_args()
    rows = [row for path in args.reports for row in report_rows(path)]
    width = max(len(HEADERS), 12)
    print("-" * width)
    print(" | ".join(HEADERS))
    print("-" * width)
    for row in rows:
        print(line(row))
    if not rows:
        print("(no evaluated checkpoint found)", file=sys.stderr)
    print("-" * width)
    print("PASS/FAIL/UNKNOWN/withheld count atoms by their own evidence. withheld = host evaluator error, "
          "not a game failure.\npass/decisive = PASS / (PASS + FAIL). weighted = parent-weighted atom pass rate. "
          "Parents stay all-or-nothing.")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
