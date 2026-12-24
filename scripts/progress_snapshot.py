"""Write a live progress snapshot of the shard batch for humans and other agents.

    python scripts/progress_snapshot.py <spec-root> --output <dir>

Counts are read from the per-shard reports only; nothing is inferred or extrapolated.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

FINAL = {"completed", "unmeasurable", "failed", "cancelled"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("spec_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    status = Counter()
    by_provider = Counter()
    rows = []
    reasons = Counter()
    units = defaultdict(Counter)
    for report_path in args.spec_root.glob("*/*/parent_shards/*/report*/*.json"):
        try:
            document = json.loads(report_path.read_text())
        except ValueError:
            status["unreadable"] += 1
            continue
        row = (document.get("rounds") or [{}])[-1]
        state = row.get("task_status") or "running"
        provider = "kimi" if "/report_kimi/" in report_path.as_posix() else (
            "step" if "/report_step/" in report_path.as_posix() else "minimax")
        status[state] += 1
        by_provider[provider] += 1
        task = report_path.parents[4].name
        model = report_path.parents[3].name
        units[f"{task}/{model}"][state] += 1
        if state == "unmeasurable":
            text = str(row.get("specification_error") or "") + str(
                ((row.get("run") or {}).get("metrics") or {}).get("evaluation_attempt") or "")
            reasons["plan_invalid" if "invalid attempts" in text else
                    "review_rejected" if "review not published" in text else
                    "truncated" if "truncated" in text else
                    "quota" if "429" in text else
                    "acquisition_timeout" if "acquisition" in text else
                    "judgments_incomplete" if "incomplete_scene_judgments" in text else
                    "incomplete/other"] += 1
        if state == "completed":
            metrics = ((row.get("run") or {}).get("metrics") or {})
            repeat = (metrics.get("scene_evidence") or {}).get("repeat_summary") or {}
            scoring = metrics.get("scoring") or {}
            rows.append({
                "unit": f"{task}/{model}", "parent": report_path.parents[1].name,
                "atoms": repeat.get("atom_count"), "stability": repeat.get("stability"),
                "missing": repeat.get("missing_judgments"), "passed": scoring.get("passed"),
                "coverage": scoring.get("coverage"), "score": scoring.get("score"),
            })

    lines = [f"# 分片批次快照（{time.strftime('%Y-%m-%d %H:%M')}）", "",
             f"- 已写报告：**{sum(status.values())}**",
             "- 状态：" + "、".join(f"{k} {v}" for k, v in status.most_common()),
             "- 通道：" + "、".join(f"{k} {v}" for k, v in by_provider.most_common()), "",
             "## 不可测原因", "", "| 原因 | 数量 |", "|---|---:|"]
    for reason, count in reasons.most_common():
        lines.append(f"| {reason} | {count} |")
    lines += ["", "## 已完成父项（双判 + 稳定性）", "",
              "| unit | 父项 | 原子 | 双判稳定 | 缺判 | 通过 | 覆盖率 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in sorted(rows, key=lambda r: (r["stability"] or 0)):
        lines.append(f"| {row['unit']} | {row['parent']} | {row['atoms']} | {row['stability']} | "
                     f"{row['missing']} | {row['passed']} | {row['coverage']} |")
    lines += ["", "## 按 unit 汇总", "", "| unit | 完成 | 不可测 | 在跑 |", "|---|---:|---:|---:|"]
    for unit, counter in sorted(units.items()):
        lines.append(f"| {unit} | {counter.get('completed', 0)} | {counter.get('unmeasurable', 0)} | "
                     f"{counter.get('running', 0)} |")
    (output / "进度快照.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": dict(status), "completed": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
