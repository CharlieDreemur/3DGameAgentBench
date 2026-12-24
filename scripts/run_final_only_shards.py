"""Submit every prepared final-only parent shard as its own evaluation task.

Each shard directory holds `prepared/trajectory.json` narrowed to one parent rubric. A shard is
skipped when its report already records a final task status, so a relaunch continues instead of
repeating finished work. Shards run up to --workers at a time against one Arena API.

    python scripts/run_final_only_shards.py <spec-root> --api http://127.0.0.1:8424 --workers 20
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import zlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

FINAL_STATUSES = {"completed", "unmeasurable", "failed", "cancelled"}
QUOTA_MARKERS = (
    "usage limit",
    "quota:",
    "quota exceeded",
    "insufficient_quota",
    "insufficient_credit",
    "insufficient balance",
    "insufficient credits",
    "insufficient funds",
    "余额",
)
# The provider rejecting the harness model name is a configuration fault, not a game verdict:
# stop the driver instead of writing one bogus "unmeasurable" report per shard.
MODEL_REJECTION = ("supported api model names are",)
# A fingerprint the Arena cannot attest is a broken deployment, not a game verdict: the whole
# queue would otherwise burn through every shard in minutes with four-second failures.
EVALUATOR_MISMATCH = ("does not attest to a valid evaluator fingerprint",
                      "evaluator code mismatch",
                      "evaluator files changed since startup")
STOP = threading.Event()
REPO = Path(__file__).resolve().parents[1]
_REAL_SUBPROCESS_RUN = subprocess.run


DRIFT_WARNING = "evaluator drift ("


def stop_reason(text: str) -> str | None:
    """Why a shard log means the batch must stop instead of continuing to the next shard."""
    lowered = text.lower()
    if any(marker in lowered for marker in MODEL_REJECTION):
        return "provider_model_error"
    if DRIFT_WARNING in lowered:
        # ARENA_EVALUATOR_DRIFT=warn turns a fingerprint mismatch into a warning that says
        # "continuing" -- but its text is "Evaluator code mismatch: expected ...", which the
        # fatal markers below also match. Drop those lines before the fatal check, so the
        # setting does what it promises instead of stopping every lane that uses it.
        lowered = "\n".join(line for line in lowered.splitlines() if DRIFT_WARNING not in line)
    if any(marker in lowered for marker in EVALUATOR_MISMATCH):
        return "evaluator_mismatch"
    return None


def heal(spec_root: Path) -> dict:
    """Drop reports that recorded no evaluation, so this launch retries them."""
    import subprocess
    result = subprocess.run([sys.executable, str(REPO / "scripts/heal_shard_reports.py"),
                             str(spec_root), "--apply"], capture_output=True, text=True)
    try:
        return json.loads(result.stdout or "{}").get("counts", {})
    except ValueError:
        return {}


def _safe_shard_id(shard_name: str, provider: str | None = None) -> str:
    import re as _re
    suffix = f"_{provider}" if provider else ""
    return _re.sub(r"[^A-Za-z0-9_-]+", "_", f"{shard_name}{suffix}").strip("_") or "shard"


def report_path(shard: Path, provider: str | None = None) -> Path:
    suffix = f"_{provider}" if provider else ""
    safe_id = _safe_shard_id(shard.name, provider)
    return shard / f"report{suffix}" / f"{safe_id}.json"


def status_of(shard: Path, provider: str | None = None) -> str | None:
    path = report_path(shard, provider)
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text())
    except ValueError:
        return None
    rounds = report.get("rounds") or []
    return rounds[-1].get("task_status") if rounds else None


def shards(spec_root: Path, harness: str | None = None) -> list[Path]:
    found = sorted(p.parent.parent for p in spec_root.glob("*/*/parent_shards/*/prepared/trajectory.json"))
    found += sorted(p.parent.parent for p in spec_root.glob("*/*/parent_shards/*/atom_splits/*/*/prepared/trajectory.json"))
    if harness is None:
        return found
    kept = []
    for shard in found:
        try:
            spec = json.loads((shard / "prepared/trajectory.json").read_text())
        except ValueError:
            continue
        if spec.get("judge_harness") == harness:
            kept.append(shard)
    return kept


def trajectory_for(shard: Path, provider: str | None, harness: str | None) -> Path:
    """A provider reuses the same shard, bound to its own harness in a separate directory."""
    if provider is None and harness is None:
        return shard / "prepared/trajectory.json"
    target = shard / f"prepared_{provider or 'alt'}" / "trajectory.json"
    spec = json.loads((shard / "prepared/trajectory.json").read_text())
    target.parent.mkdir(parents=True, exist_ok=True)
    for sibling in (shard / "prepared").iterdir():
        if sibling.is_file() and sibling.name != "trajectory.json":
            copy = target.parent / sibling.name
            if not copy.exists() or copy.read_bytes() != sibling.read_bytes():
                copy.write_bytes(sibling.read_bytes())
    if harness is not None:
        for role in ("judge_harness", "progress_harness"):
            spec[role] = harness
    target.write_text(json.dumps(spec, ensure_ascii=False, indent=2))
    return target


SHARD_TIMEOUT_ENV = "ARENA_SHARD_TIMEOUT_SECONDS"
DEFAULT_SHARD_TIMEOUT = 3 * 60 * 60


def shard_timeout() -> int:
    """Wall-clock time limit for one shard, in seconds."""
    raw = os.environ.get(SHARD_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_SHARD_TIMEOUT
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_SHARD_TIMEOUT
    return value if value > 0 else DEFAULT_SHARD_TIMEOUT


def run(shard: Path, api: str, log_root: Path, provider: str | None = None,
        harness: str | None = None, reconcile_uncertain_post: bool = False) -> dict:
    log_root.mkdir(parents=True, exist_ok=True)
    task, model = shard.parent.parent.parent.name, shard.parent.parent.name
    suffix = f"_{provider}" if provider else ""
    log = log_root / f"{task}__{model}__{shard.name}{suffix}.log"
    safe_id = _safe_shard_id(shard.name, provider)
    argv = [sys.executable, str(REPO / "scripts/run_folder_trajectory.py"),
            str(trajectory_for(shard, provider, harness)), "--id",
            safe_id,
            "--api", api, "--report-dir", str(shard / f"report{suffix}")]
    if report_path(shard, provider).is_file():
        argv += ["--resume", "--accept-evaluation-code-change"]
        if reconcile_uncertain_post:
            argv.append("--reconcile-uncertain-post")
    started = time.time()
    timed_out = False
    with log.open("w") as stream:
        try:
            # Keep subprocess.run compatibility when tests monkeypatch subprocess.run directly,
            # while isolating the child into its own process group in production so a driver
            # timeout kills any spawned browser/HTTP descendants cleanly via os.killpg.
            if subprocess.run is _REAL_SUBPROCESS_RUN and hasattr(os, "killpg"):
                proc = subprocess.Popen(
                    argv,
                    cwd=str(REPO),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = proc.wait(timeout=shard_timeout())
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=5)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                    raise
            else:
                code = subprocess.run(argv, cwd=str(REPO), stdout=stream, stderr=subprocess.STDOUT,
                                      timeout=shard_timeout()).returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            code = None
            stream.write(f"\nDRIVER TIMEOUT after {shard_timeout()}s; shard left retryable\n")
    text = log.read_text(errors="replace")[-4000:]
    if timed_out:
        rejected = report_path(shard, provider)
        if rejected.is_file() and status_of(shard, provider) not in {"completed", "failed"}:
            rejected.unlink()
        print(json.dumps({"shard": shard.name, "provider": provider or "default",
                          "timeout": shard_timeout()}, ensure_ascii=False), flush=True)
        return {"task": shard.parent.parent.parent.name, "model": shard.parent.parent.name,
                "provider": provider or "default", "parent": shard.name, "exit": None,
                "status": "timeout", "seconds": round(time.time() - started)}
    reason = stop_reason(text)
    if reason is not None:
        # Keep the shard retryable: the work never started, so the report must not become final.
        rejected = report_path(shard, provider)
        if rejected.is_file() and status_of(shard, provider) not in {"completed", "failed"}:
            rejected.unlink()
        STOP.set()
        print(json.dumps({"stopped": reason, "shard": shard.name}, ensure_ascii=False), flush=True)
        return {"task": task, "model": model, "provider": provider or "default",
                "parent": shard.name, "exit": code, "status": reason,
                "seconds": round(time.time() - started)}
    report_error_text = ""
    rep_file = report_path(shard, provider)
    if rep_file.is_file():
        try:
            rep_doc = json.loads(rep_file.read_text(encoding="utf-8", errors="replace"))
            rnd = (rep_doc.get("rounds") or [{}])[-1]
            run_obj = rnd.get("run") or {}
            report_error_text = " ".join(
                str(x) for x in (
                    run_obj.get("unmeasurable_reason"),
                    run_obj.get("error"),
                    rnd.get("specification_error"),
                    rnd.get("polling_error"),
                ) if x
            )
        except (OSError, ValueError):
            report_error_text = ""
    combined_lower = (text + "\n" + report_error_text).lower()
    if any(marker in combined_lower for marker in QUOTA_MARKERS):
        # Stop spending a provider whose credit is gone; unlink non-terminal unmeasurable reports
        # so the shard stays retryable under --no-heal once a human swaps the key and relaunches.
        if rep_file.is_file() and status_of(shard, provider) not in {"completed", "failed"}:
            rep_file.unlink()
        STOP.set()
        print(json.dumps({"stopped": "provider quota exhausted", "shard": shard.name}), flush=True)
    return {"task": task, "model": model, "provider": provider or "default",
            "parent": shard.name, "exit": code, "status": status_of(shard, provider),
            "seconds": round(time.time() - started)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("spec_root", type=Path)
    parser.add_argument("--api", default="http://127.0.0.1:8424")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--only", nargs="*", help="task directory names to include")
    parser.add_argument("--harness", help="judge/progress harness for this provider")
    parser.add_argument("--provider", help="provider label; keeps its plans and reports separate")
    parser.add_argument("--no-heal", action="store_true",
                        help="keep reports that recorded no evaluation instead of re-running them")
    parser.add_argument("--shard-list", type=Path,
                        help="only these shard directories (one absolute path per line)")
    parser.add_argument("--max-atoms", type=int,
                        help="only shards whose parent owns at most this many atoms")
    parser.add_argument("--easy-first", action="store_true",
                        help="start with parents that own the fewest atoms, which plan most reliably")
    parser.add_argument("--reconcile-uncertain-post", action="store_true",
                        help="clear an uncertain POST whose HTTP status was recorded, after the "
                             "operator has confirmed Arena holds no task for that shard")
    parser.add_argument("--breadth", action="store_true",
                        help="take one shard per task in turn, so every task is sampled early")
    parser.add_argument("--share", type=int, nargs=2, metavar=("INDEX", "OF"),
                        help="evaluate only shards whose stable hash falls in this share")
    args = parser.parse_args()
    if args.harness and args.harness.startswith("deepseek-api+") and not os.environ.get("JUDGE_BASE_URL"):
        raise SystemExit("Set JUDGE_BASE_URL for the selected API provider before launching.")
    if not args.no_heal:
        counts = heal(args.spec_root)
        print(json.dumps({"healed": counts}, ensure_ascii=False), flush=True)
    pending = [s for s in shards(args.spec_root)
               if (not args.only or s.parent.parent.parent.name in args.only)
               and status_of(s, args.provider) not in FINAL_STATUSES]
    if args.share:
        index, count = args.share
        pending = [s for s in pending if zlib.crc32(s.as_posix().encode()) % count == index]
    def atom_count(shard: Path) -> int:
        try:
            candidate = next((shard / "prepared").glob("cp*.candidate.json"))
            rows = json.loads(candidate.read_text())["detailed_rubrics"]["rubrics"]
            return sum(len(row.get("atoms") or []) for row in rows)
        except (StopIteration, OSError, ValueError, KeyError):
            return 99

    if args.shard_list is not None:
        wanted = {Path(line.strip()).resolve() for line in args.shard_list.read_text().splitlines() if line.strip()}
        pending = [s for s in pending if s.resolve() in wanted]
    if args.max_atoms is not None:
        pending = [s for s in pending if atom_count(s) <= args.max_atoms]
    if args.easy_first:
        pending.sort(key=atom_count)

    if args.breadth:
        queues: dict[str, list[Path]] = {}
        for shard in pending:
            queues.setdefault(shard.parent.parent.parent.name, []).append(shard)
        ordered, remaining = [], queues
        while remaining:
            for task in list(remaining):
                ordered.append(remaining[task].pop(0))
                if not remaining[task]:
                    del remaining[task]
        pending = ordered
    print(json.dumps({"pending": len(pending), "workers": args.workers}), flush=True)
    log_root = args.spec_root / "_shard_logs"
    def guarded(shard: Path):
        if STOP.is_set():
            return {"task": shard.parent.parent.parent.name, "model": shard.parent.parent.name,
                    "provider": args.provider or "default", "parent": shard.name,
                    "exit": None, "status": "skipped", "seconds": 0}
        return run(shard, args.api, log_root, args.provider, args.harness,
                   args.reconcile_uncertain_post)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Report each shard as it finishes. A strict in-order map hid finished work behind one
        # slow head shard for hours, which made a healthy lane look dead.
        futures = [pool.submit(guarded, shard) for shard in pending]
        for future in as_completed(futures):
            outcome = future.result()
            results.append(outcome)
            print(json.dumps(outcome, ensure_ascii=False), flush=True)
    label = args.provider or "default"
    (args.spec_root / f"_shard_results_{label}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    # Propagate batch/shard failure so launch_eval_from_pack.py never silently exits 0 when
    # shards failed, timed out, hit quota/model/evaluator stop, or were skipped.
    bad_statuses = {"failed", "timeout", "provider_model_error", "evaluator_mismatch", "skipped", None}
    has_failure = STOP.is_set() or any(
        (r.get("exit") not in (0, None)) or (r.get("status") in bad_statuses)
        for r in results
    )
    if has_failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
