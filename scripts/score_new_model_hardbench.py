#!/usr/bin/env python3
"""Score saved browser, hybrid and specialist verdicts against a frozen manifest.

The first decisive stage takes precedence. Conflicts remain explicit and
the input manifest is read only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime_module"))
sys.path.insert(0, str(ROOT / "authoring_module"))

from app.services.lean_assertion.run_discovery import (
    is_valid_legacy_verdict,
    is_valid_route_a_verdict,
    resolve_model_dirs,
)


def _load_channel_map(root: Path | None, model: str, *, legacy: bool = False) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    if root is None:
        return out
    mdirs = resolve_model_dirs(root, model)
    if not mdirs:
        return out
    validator = is_valid_legacy_verdict if legacy else is_valid_route_a_verdict
    for mdir in mdirs:
        for rf in sorted(mdir.rglob("result.json")):
            if any(part.startswith("_archive") or part.endswith(".fp_audit_bak") for part in rf.parts):
                continue
            try:
                rec = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                continue
            tid = rec.get("task_id")
            aid = rec.get("atom_id")
            if not tid or not aid:
                continue
            st = validator(rec)
            key = (str(tid), str(aid))
            prev = out.get(key)
            if st in {"PASS", "FAIL"}:
                if prev in {"PASS", "FAIL", "CONFLICT"} and prev != st:
                    out[key] = "CONFLICT"
                else:
                    out[key] = st
            elif key not in out:
                out[key] = "UNKNOWN"
    return out


def _resolve_new_model_verdict(
    key: tuple[str, str],
    s1: dict[tuple[str, str], str],
    s2: dict[tuple[str, str], str],
    s3_vis: dict[tuple[str, str], str],
    s3_st: dict[tuple[str, str], str],
) -> tuple[str, str]:
    v1 = s1.get(key)
    if v1 in {"PASS", "FAIL", "CONFLICT"}:
        return v1, "route_a_v5"
    v2 = s2.get(key)
    if v2 in {"PASS", "FAIL", "CONFLICT"}:
        return v2, "hybrid_v2"
    s3_vals = {}
    for name, mp in (("legacy_visual", s3_vis), ("legacy_state_geom", s3_st)):
        v = mp.get(key)
        if v in {"PASS", "FAIL", "CONFLICT"}:
            s3_vals[name] = v
    if not s3_vals:
        return "UNKNOWN", ""
    uniq = set(s3_vals.values())
    if "CONFLICT" in uniq or len(uniq) > 1:
        return "CONFLICT", "+".join(f"{k}={v}" for k, v in sorted(s3_vals.items()))
    return next(iter(uniq)), "+".join(sorted(s3_vals))


def _score_slice(rows: list[dict[str, Any]], models: list[str]) -> list[dict[str, Any]]:
    n = len(rows)
    out = []
    for m in models:
        p = sum(1 for r in rows if r["verdicts"].get(m) == "PASS")
        f = sum(1 for r in rows if r["verdicts"].get(m) == "FAIL")
        u = sum(1 for r in rows if r["verdicts"].get(m) not in {"PASS", "FAIL", "CONFLICT"})
        c = sum(1 for r in rows if r["verdicts"].get(m) == "CONFLICT")
        dec = p + f
        out.append(
            {
                "model": m,
                "PASS": p,
                "FAIL": f,
                "UNKNOWN": u,
                "CONFLICT": c,
                "decided_pct": round(dec / n * 100, 1) if n else 0.0,
                "pass_of_decided_pct": round(p / dec * 100, 1) if dec else 0.0,
                "strict_pass_pct": round(p / n * 100, 1) if n else 0.0,
            }
        )
    out.sort(key=lambda x: (-x["strict_pass_pct"], -x["pass_of_decided_pct"]))
    return out


def _h2h_vs_baselines(
    rows: list[dict[str, Any]], new_model: str, baselines: list[str]
) -> list[dict[str, Any]]:
    res = []
    for b in baselines:
        mut = wn = wb = 0
        for r in rows:
            vn = r["verdicts"].get(new_model)
            vb = r["verdicts"].get(b)
            if vn in {"PASS", "FAIL"} and vb in {"PASS", "FAIL"}:
                mut += 1
                if vn == "PASS" and vb == "FAIL":
                    wn += 1
                elif vb == "PASS" and vn == "FAIL":
                    wb += 1
        res.append(
            {
                "opponent": b,
                "mutually_decided": mut,
                "wins": wn,
                "losses": wb,
                "delta_pp": round((wn - wb) / mut * 100, 1) if mut else 0.0,
            }
        )
    return res


def score_new_model(
    manifest_path: Path,
    new_model: str,
    *,
    stage1_dir: Path | None = None,
    stage2_dir: Path | None = None,
    stage3_visual_dir: Path | None = None,
    stage3_state_dir: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest:
        raise ValueError(f"Empty manifest: {manifest_path}")

    if len({(row["task_id"], row["atom_id"]) for row in manifest}) != len(manifest):
        raise ValueError("Duplicate task and atom pair in frozen manifest")
    baselines = list((manifest[0].get("verdicts") or {}).keys())
    all_models = baselines + ([new_model] if new_model not in baselines else [])

    s1 = _load_channel_map(stage1_dir, new_model, legacy=False)
    s2 = _load_channel_map(stage2_dir, new_model, legacy=False)
    s3_vis = _load_channel_map(stage3_visual_dir, new_model, legacy=True)
    s3_st = _load_channel_map(stage3_state_dir, new_model, legacy=True)

    scored_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    for row in manifest:
        tid = str(row["task_id"])
        aid = str(row["atom_id"])
        st, src = _resolve_new_model_verdict((tid, aid), s1, s2, s3_vis, s3_st)
        if row.get("atom"):
            from app.services.lean_assertion.cartographer import _exact_frame_required, blocked_rubric
            # Older specialist records cannot demonstrate an exact pixel match.
            if blocked_rubric(row) or (src.startswith("legacy_") and _exact_frame_required(row)):
                st, src = "UNKNOWN", ""
        source_counts[src or "UNKNOWN"] = source_counts.get(src or "UNKNOWN", 0) + 1
        new_verdicts = dict(row.get("verdicts") or {})
        new_verdicts[new_model] = st
        new_sources = dict(row.get("sources") or {})
        new_sources[new_model] = [src] if src else []
        scored_rows.append(
            {
                "bench_tier": row.get("bench_tier", ""),
                "task_id": tid,
                "atom_id": aid,
                "bucket": row.get("bucket", ""),
                "verdicts": new_verdicts,
                "sources": new_sources,
            }
        )

    t1 = [r for r in scored_rows if r["bench_tier"] == "T1_disc_5of5"]
    t12 = [r for r in scored_rows if r["bench_tier"] in {"T1_disc_5of5", "T2_disc_4of5"}]
    t123 = scored_rows

    report = {
        "new_model": new_model,
        "manifest": str(manifest_path),
        "total_atoms": len(t123),
        "tier_counts": {"T1": len(t1), "T1+T2": len(t12), "T1+T2+T3": len(t123)},
        "new_model_source_breakdown": source_counts,
        "leaderboards": {
            "T1": _score_slice(t1, all_models),
            "T1+T2": _score_slice(t12, all_models),
            "T1+T2+T3": _score_slice(t123, all_models),
        },
        "pairwise_h2h": {
            "T1": _h2h_vs_baselines(t1, new_model, baselines),
            "T1+T2": _h2h_vs_baselines(t12, new_model, baselines),
            "T1+T2+T3": _h2h_vs_baselines(t123, new_model, baselines),
        },
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"hardbench_scores_{new_model}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / f"hardbench_rows_{new_model}.json").write_text(
            json.dumps(scored_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        md_lines = [
            f"# HardBench-Core Leaderboard — {new_model} vs Frozen Baseline",
            "",
            f"- **Manifest**: `{manifest_path.name}` (`T1={len(t1)}`, `T1+T2={len(t12)}`, `T1+T2+T3={len(t123)}`)",
            f"- **Cascade Source Breakdown (`{new_model}`)**: `{source_counts}`",
            "",
        ]
        for tier_label in ("T1", "T1+T2", "T1+T2+T3"):
            md_lines += [
                f"## {tier_label} (N = {report['tier_counts'][tier_label]})",
                "",
                "| Rank | Model | PASS | FAIL | UNKNOWN | CONFLICT | Decided % | Pass / Decided % | Strict Pass % |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for rk, r in enumerate(report["leaderboards"][tier_label], 1):
                md_lines.append(
                    f"| {rk} | **{r['model']}** | {r['PASS']} | {r['FAIL']} | {r['UNKNOWN']} | {r['CONFLICT']} | "
                    f"{r['decided_pct']:.1f}% | {r['pass_of_decided_pct']:.1f}% | **{r['strict_pass_pct']:.1f}%** |"
                )
            md_lines.append("")
        md_lines += [
            f"## Pairwise Head-to-Head (`{new_model}` vs Baselines, Mutually Decided)",
            "",
            "| Opponent | `T1` (N, W-L, Δpp) | `T1+T2` (N, W-L, Δpp) | `T1+T2+T3` (N, W-L, Δpp) |",
            "|---|---:|---:|---:|",
        ]
        for h1, h12, h123 in zip(
            report["pairwise_h2h"]["T1"],
            report["pairwise_h2h"]["T1+T2"],
            report["pairwise_h2h"]["T1+T2+T3"],
        ):
            md_lines.append(
                f"| `{h1['opponent']}` | {h1['mutually_decided']}, {h1['wins']}-{h1['losses']} (`{h1['delta_pp']:+.1f}pp`) | "
                f"{h12['mutually_decided']}, {h12['wins']}-{h12['losses']} (`{h12['delta_pp']:+.1f}pp`) | "
                f"{h123['mutually_decided']}, {h123['wins']}-{h123['losses']} (`{h123['delta_pp']:+.1f}pp`) |"
            )
        (out_dir / f"HARDBENCH_LEADERBOARD_{new_model}.md").write_text(
            "\n".join(md_lines) + "\n", encoding="utf-8"
        )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Score a new model against frozen HardBench-Core manifest")
    ap.add_argument("--manifest", type=Path, required=True, help="Frozen self-contained HardBench manifest JSON")
    ap.add_argument("--model", required=True, help="New model name")
    ap.add_argument("--stage1-dir", type=Path, default=None, help="Stage 1 browser evidence output directory")
    ap.add_argument("--stage2-dir", type=Path, default=None, help="Stage 2 source and runtime evidence output directory")
    ap.add_argument("--stage3-visual-dir", type=Path, default=None, help="Stage 3 visual_hybrid output dir")
    ap.add_argument("--stage3-state-dir", type=Path, default=None, help="Stage 3 state_geom output dir")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory to write leaderboard JSON & Markdown")
    args = ap.parse_args()

    rep = score_new_model(
        args.manifest,
        args.model,
        stage1_dir=args.stage1_dir,
        stage2_dir=args.stage2_dir,
        stage3_visual_dir=args.stage3_visual_dir,
        stage3_state_dir=args.stage3_state_dir,
        out_dir=args.out_dir,
    )
    print(f"Scored {args.model} against {rep['total_atoms']} frozen atoms -> {args.out_dir}", flush=True)
    for tier in ("T1", "T1+T2", "T1+T2+T3"):
        row = next(r for r in rep["leaderboards"][tier] if r["model"] == args.model)
        print(
            f"  {tier:8s}: PASS={row['PASS']} FAIL={row['FAIL']} UNK={row['UNKNOWN']} "
            f"Decided={row['decided_pct']:.1f}% P/Dec={row['pass_of_decided_pct']:.1f}% Strict={row['strict_pass_pct']:.1f}%",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
