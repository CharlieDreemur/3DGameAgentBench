#!/usr/bin/env python3
"""Evaluate visual checks in batches using browser captures and independent judges."""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime_module"))
sys.path.insert(0, str(ROOT / "authoring_module"))

os.environ["ARENA_LEAN_VISUAL_AGENT"] = "1"
os.environ["ARENA_LEAN_ROUTE_RECOVERY"] = "1"

from PIL import Image

from app.services.lean_assertion import agent_loop
from app.services.lean_assertion.agent_loop import LeanBrowserPool
from app.services.lean_assertion.load_control import DEFAULT_LIMITS_FILE, DynamicConcurrencyGate
from app.services.lean_assertion.run_discovery import (
    discover_model_entries,
    inject_model_entries,
    load_decided_atoms_from_dirs,
)
from app.services.lean_assertion.visual import (
    dual_judge_visual_batch,
    order_screenshots_chronologically,
)
from scripts.run_route_a_cartographer import batch_context, prepare_batch

BASE_URL = os.environ.get("JUDGE_BASE_URL", "").strip()
API_KEY = os.environ.get("JUDGE_API_KEY", "")
MODEL = os.environ.get("JUDGE_MODEL", "").strip()
EXPLORER_EFFORT = os.environ.get("EXPLORER_REASONING_EFFORT", "low")
JUDGE_EFFORT = os.environ.get("JUDGE_REASONING_EFFORT", "high")
HARNESS = f"openai-api+{MODEL}"
LIMITS_FILE = DEFAULT_LIMITS_FILE

_API_SEM: asyncio.Semaphore | None = None
_COOLDOWN_UNTIL: float = 0.0
_COOLDOWN_LOCK: asyncio.Lock | None = None


async def _wait_if_cooling_down() -> None:
    while True:
        rem = _COOLDOWN_UNTIL - time.monotonic()
        if rem <= 0:
            return
        await asyncio.sleep(min(rem, 2.0))


async def _trigger_cooldown(seconds: float) -> None:
    global _COOLDOWN_UNTIL
    assert _COOLDOWN_LOCK is not None
    async with _COOLDOWN_LOCK:
        target = time.monotonic() + max(0.5, seconds)
        if target > _COOLDOWN_UNTIL:
            _COOLDOWN_UNTIL = target


def _encode_image(p: Path, *, as_jpeg: bool) -> tuple[str, str]:
    raw = p.read_bytes()
    if as_jpeg and p.suffix.lower() == ".png":
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=85, optimize=True)
                jbytes = buf.getvalue()
                if len(jbytes) < len(raw):
                    return "image/jpeg", base64.b64encode(jbytes).decode("ascii")
        except Exception:
            pass
    mime = "image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return mime, base64.b64encode(raw).decode("ascii")


def _extract_json(text: str) -> dict:
    s = (text or "").strip()
    if not s:
        raise ValueError("Empty model response")
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from: {s[:200]!r}")


def _call_openai_sync(
    full_prompt: str,
    images: list[Path],
    timeout: int,
    save_dir: Path,
    call_name: str,
    effort: str,
    *,
    explorer_jpeg: bool,
) -> tuple[dict, dict, float]:
    """Returns `(parsed_json, usage_dict, retry_after_cooldown_s)`."""
    content: list[dict] = [{"type": "text", "text": full_prompt}]
    for p in images:
        mime, b64 = _encode_image(p, as_jpeg=explorer_jpeg)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    payload = {
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": 8192,
        "reasoning_effort": effort,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You are a rigorous 3D game evaluation agent and visual judge. Always reply with a single valid JSON object matching the requested schema."},
            {"role": "user", "content": content},
        ],
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(6):
        req = urllib.request.Request(
            f"{BASE_URL}/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace")
            doc = json.loads(raw_resp)
            msg = doc["choices"][0]["message"]
            answer = msg.get("content") or ""
            usage = doc.get("usage") or {}
            parsed = _extract_json(answer)
            (save_dir / f"{call_name}.json").write_text(
                json.dumps(
                    {
                        "effort": effort,
                        "jpeg": explorer_jpeg,
                        "usage": usage,
                        "finish_reason": doc["choices"][0].get("finish_reason"),
                        "parsed": parsed,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            return parsed, usage, 0.0
        except urllib.error.HTTPError as e:
            e.close()
            retry_after = 0.0
            try:
                ra = e.headers.get("Retry-After")
                if ra:
                    retry_after = float(ra)
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}")
            if e.code in {429, 500, 502, 503, 504} and attempt < 5:
                backoff = max(retry_after, min(25.0, (1.8 * (1.8 ** attempt)) + random.uniform(0.3, 1.5)))
                if e.code == 429:
                    print(f"[429-BACKOFF] {call_name} attempt={attempt+1}/6 sleeping {backoff:.1f}s", flush=True)
                time.sleep(backoff)
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1) + random.uniform(0.1, 0.6))
                continue
            raise
    assert last_err is not None
    raise last_err


class SharedTaskPoolManager:
    """Refcounted per-(model, task_id) LeanBrowserPool manager so sibling parent chunks of
    the same game share one Chromium process + HTTPServer and close it automatically once
    all chunks for that (model, task_id) complete."""

    def __init__(self, remaining_counts: dict[tuple[str, str], int]):
        self._remaining = dict(remaining_counts)
        self._pools: dict[tuple[str, str], LeanBrowserPool] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, model_name: str, tid: str, entry_path: Path) -> LeanBrowserPool:
        key = (model_name, tid)
        async with self._lock:
            pool = self._pools.get(key)
            if pool is None:
                pool = LeanBrowserPool(entry_path)
                self._pools[key] = pool
            return pool

    async def release(self, model_name: str, tid: str) -> None:
        key = (model_name, tid)
        to_close: LeanBrowserPool | None = None
        async with self._lock:
            self._remaining[key] = self._remaining.get(key, 1) - 1
            if self._remaining[key] <= 0:
                to_close = self._pools.pop(key, None)
        if to_close is not None:
            try:
                await to_close.aclose()
            except Exception:
                pass


async def eval_group(
    tid: str,
    pid: str,
    chunk_idx: int,
    items: list[dict],
    model_name: str,
    out_root: Path,
    max_turns: int,
    allow_hook: bool,
    pool_mgr: SharedTaskPoolManager,
    retry_unknown: bool = False,
    play_hint: str | None = None,
) -> list[dict]:
    pending, cached, fingerprints = prepare_batch(
        items, model_name, tid, out_root, retry_unknown=retry_unknown, retry_reasons={"vlm_error"},
    )
    if not pending:
        await pool_mgr.release(model_name, tid)
        return cached

    entry_str = (pending[0].get("models") or {}).get(model_name)
    safe_pid = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{pid}_c{chunk_idx}")
    group_dir = out_root / "_groups" / model_name / tid / safe_pid
    shot_dir = group_dir / "shots"
    inv_dir = group_dir / "invocations"
    shot_dir.mkdir(parents=True, exist_ok=True)
    inv_dir.mkdir(parents=True, exist_ok=True)

    if not entry_str or not Path(entry_str).is_file():
        await pool_mgr.release(model_name, tid)
        out_recs = []
        for it in pending:
            safe_aid = re.sub(r"[^A-Za-z0-9._-]+", "_", it["atom_id"])
            rf = out_root / model_name / tid / safe_aid / "result.json"
            rf.parent.mkdir(parents=True, exist_ok=True)
            rec = {"task_id": tid, "model": model_name, "atom_id": it["atom_id"], "bucket": it["bucket"], "status": "MISSING_ENTRY", "reason": "no_html"}
            rf.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            out_recs.append(rec)
        return cached + out_recs

    requirements = batch_context(pending)
    lines, whens, dos = [], [], []
    for idx, it in enumerate(pending, 1):
        a = it["atom"]
        chk = (a.get("check") or a.get("text") or "").strip()
        exp = (a.get("expect") or chk).strip()
        w = (a.get("when") or "").strip()
        d_txt = (a.get("do") or "").strip()
        lines.append(
            f"[{idx}] {it['atom_id']}: {chk} | when: {w[:100]} | do: {d_txt[:100]} | expect: {exp[:140]}"
        )
        if w and w not in whens:
            whens.append(w)
        if d_txt and d_txt not in dos:
            dos.append(d_txt)

    parent_text = (pending[0].get("parent_text") or (pending[0]["atom"].get("source_quote") or "")).strip()
    composite_check = (
        f"Shared parent group {pid} ({len(pending)} sub-checks to evidence in ONE run — "
        f"reach the target state, capture clear screenshots covering ALL {len(pending)} sub-checks, "
        f"and sample relevant state via `read`/`probe_js`):\n" + "\n".join(lines)
    )
    composite_when = "; ".join(whens)[:600]
    composite_do = "; ".join(dos)[:600]
    norm_atom = {
        "atom_id": f"{tid}.{pid}.chunk{chunk_idx}",
        "check": composite_check[:2800],
        "expect": "\n".join(lines)[:1800],
        "do": composite_do,
        "when": composite_when,
        "contract": {
            "expected": "\n".join(lines)[:1200],
            "input_or_trigger": composite_do,
            "conditions": [composite_when] if composite_when else [],
            "evidence": [{"kind": "image"}],
        },
    }

    stats = {"calls": 0, "vision_calls": 0, "total_in": 0, "total_out": 0}

    async def model_call(prompt, harness_id, timeout, images=None, call_role=None):
        stats["calls"] += 1
        if images:
            stats["vision_calls"] += 1
        is_explorer = (call_role == "explorer") or (isinstance(prompt, dict) and bool(prompt.get("system")))
        if isinstance(prompt, dict):
            sys_txt = prompt.get("system") or ""
            msgs = prompt.get("messages") or []
            user_txt = "\n".join(str(m.get("content") or "") for m in msgs)
            full_prompt = f"{sys_txt}\n\n{user_txt}" if sys_txt else user_txt
        else:
            full_prompt = str(prompt)
        # The explorer and both judge slots abbreviate their item summaries.
        full_prompt = f"{requirements}\n\n{full_prompt}"
        call_name = f"exp-{stats['calls']:02d}" if is_explorer else f"judge-{stats['calls']:02d}"
        effort = EXPLORER_EFFORT if is_explorer else JUDGE_EFFORT
        use_jpeg = is_explorer  # Explorer uses fast JPEG q85; Dual Visual Judge uses lossless PNG!
        assert _API_SEM is not None
        await _wait_if_cooling_down()
        async with _API_SEM:
            try:
                parsed, usage, _ = await asyncio.to_thread(
                    _call_openai_sync,
                    full_prompt,
                    [Path(p) for p in (images or [])],
                    int(timeout or 150),
                    inv_dir,
                    call_name,
                    effort,
                    explorer_jpeg=use_jpeg,
                )
            except Exception as exc:
                if "HTTP 429" in str(exc):
                    await _trigger_cooldown(4.0)
                raise
        stats["total_in"] += int(usage.get("prompt_tokens") or 0)
        stats["total_out"] += int(usage.get("completion_tokens") or 0)
        return parsed

    t0 = time.monotonic()
    shared_pool = await pool_mgr.acquire(model_name, tid, Path(entry_str))
    try:
        agent_res = await agent_loop.run_agent(
            entry=Path(entry_str),
            atom=norm_atom,
            target=composite_when[:400] or composite_check[:400],
            model_call=model_call,
            harness_id=HARNESS,
            timeout=150,
            shot_dir=shot_dir,
            budget={"max_turns": max_turns, "max_frames": 3600, "max_screenshots": 8, "max_wall_seconds": 260},
            skip_submission_audit=True,
            browser_pool=shared_pool,
            play_hint=play_hint,
            allow_precondition_hook=allow_hook,
        )
        entries = agent_res["ledger"]["entries"] if isinstance(agent_res.get("ledger"), dict) else (agent_res.get("ledger") or [])
        by_id = {e["id"]: e for e in entries if isinstance(e, dict) and e.get("id")}
        cites = agent_res.get("cites") or (agent_res.get("answer") or {}).get("cites") or []

        candidates: list[str] = []
        for cid_ref in cites:
            cid_key = cid_ref.get("id") if isinstance(cid_ref, dict) else cid_ref
            e = by_id.get(cid_key)
            if e and e.get("kind") == "screenshot":
                sp = (e.get("payload") or {}).get("path")
                if sp and Path(sp).is_file():
                    candidates.append(sp)
        for e in entries:
            if isinstance(e, dict) and e.get("kind") == "screenshot":
                p_obj = e.get("payload") or {}
                sp = p_obj.get("path") if isinstance(p_obj, dict) else None
                is_boot = isinstance(p_obj, dict) and p_obj.get("is_boot")
                if sp and Path(sp).is_file() and not is_boot:
                    candidates.append(sp)
        if not candidates:
            for e in entries:
                if isinstance(e, dict) and e.get("kind") == "screenshot":
                    p_obj = e.get("payload") or {}
                    sp = p_obj.get("path") if isinstance(p_obj, dict) else None
                    if sp and Path(sp).is_file():
                        candidates.append(sp)
        shot_paths = order_screenshots_chronologically(entries, candidates, limit=6)

        used_hook = any(
            isinstance(e, dict) and e.get("kind") == "action"
            and isinstance(e.get("payload"), dict) and e["payload"].get("precondition_hook")
            for e in entries
        )
        action_lines = []
        for e in entries:
            if not isinstance(e, dict):
                continue
            k, f, p = e.get("kind"), e.get("frame"), e.get("payload")
            if k == "action" and isinstance(p, dict):
                action_lines.append(f"frame {f}: action {json.dumps(p, ensure_ascii=False)[:180]}")
            elif k == "read" and isinstance(p, dict):
                if "probe_js" in p:
                    action_lines.append(f"frame {f}: probe_js {json.dumps(p, ensure_ascii=False)[:260]}")
                else:
                    action_lines.append(f"frame {f}: state {json.dumps(p, ensure_ascii=False)[:220]}")
            elif k == "source" and isinstance(p, dict):
                if p.get("lines"):
                    src_snip = " | ".join(str(x)[:120] for x in p["lines"][:6])
                    action_lines.append(f"frame {f}: source({p.get('name','')}) {src_snip[:300]}")
                elif p.get("hits"):
                    hits = [" | ".join(h[:3])[:150] for h in p["hits"][:2] if isinstance(h, list)]
                    action_lines.append(f"frame {f}: source {'; '.join(hits)[:280]}")
            elif k == "screenshot" and isinstance(p, dict) and (p.get("path") or "") in shot_paths:
                action_lines.append(f"frame {f}: screenshot {Path(p['path']).name}")
        action_log = "\n".join(action_lines[-24:])

        exp_status = str(agent_res.get("status") or "UNKNOWN").upper()
        has_post_boot_shot = any(Path(sp).name != "00-boot.png" for sp in shot_paths)

        if not shot_paths or (exp_status == "UNKNOWN" and not has_post_boot_shot):
            per_atom_verdicts = {
                it["atom_id"]: {
                    "status": "UNKNOWN",
                    "agreed": False,
                    "unknown_reason": "precondition_not_reached" if exp_status == "UNKNOWN" else "capture_failed",
                    "reasoning": f"explorer_unknown: {str(agent_res.get('claim') or '')[:320]}",
                    "slots": [],
                }
                for it in pending
            }
        else:
            judge_items = [
                {
                    "atom_id": it["atom_id"],
                    "when": it["atom"].get("when") or "",
                    "check": (it["atom"].get("check") or it["atom"].get("text") or "").strip(),
                    "expect": (it["atom"].get("expect") or "").strip(),
                }
                for it in pending
            ]
            per_atom_verdicts = await dual_judge_visual_batch(
                model_call=model_call,
                harness_id=HARNESS,
                timeout=150,
                images=shot_paths,
                items=judge_items,
                parent_text=parent_text,
                action_log=action_log,
                repeats=2,
                arbitration_repeats=1,
                explorer_unknown=(exp_status == "UNKNOWN"),
            )

        elapsed = round(time.monotonic() - t0, 1)
        out_recs = []
        for it in pending:
            aid = it["atom_id"]
            v = dict(per_atom_verdicts[aid])
            # Accuracy invariant: precondition_hook can prove PASS (genuine rendering/state),
            # but must never prove FAIL (a mistyped/incomplete hook can trigger false FAIL).
            if used_hook and v.get("status") == "FAIL":
                v["prev_status"] = "FAIL"
                v["status"] = "UNKNOWN"
                v["agreed"] = False
                v["unknown_reason"] = "hook_cannot_prove_fail"
                v["downgraded_hook_fail"] = True
            safe_aid = re.sub(r"[^A-Za-z0-9._-]+", "_", aid)
            rf = out_root / model_name / tid / safe_aid / "result.json"
            rf.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "group": it.get("group", ""),
                "requirement_sha256": fingerprints[aid],
                "task_id": tid,
                "title": it.get("title", ""),
                "model": model_name,
                "atom_id": aid,
                "parent_id": pid,
                "bucket": it["bucket"],
                "evidence_kinds": it["evidence_kinds"],
                "check": (it["atom"].get("check") or it["atom"].get("text") or "").strip(),
                "elapsed_s": round(elapsed / max(1, len(pending)), 1),
                "group_elapsed_s": elapsed,
                "group_size": len(pending),
                "batched_parent": True,
                "status": v["status"],
                "agreed": v.get("agreed", False),
                "reason": v.get("unknown_reason") or v.get("reason"),
                "reasoning": (v.get("reasoning") or "")[:400],
                "slots": v.get("slots") or [],
                "explorer_status": exp_status,
                "explorer_turns": (agent_res.get("budget_used") or {}).get("turns"),
                "explorer_shots": (agent_res.get("budget_used") or {}).get("screenshots"),
                "explorer_error": agent_res.get("error"),
                "explorer_claim": str(agent_res.get("claim") or "")[:300],
                "cited_shots": [Path(p).name for p in shot_paths],
                "shot_dir": str(shot_dir),
                "used_precondition_hook": used_hook,
                "stats": stats,
            }
            rf.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            out_recs.append(rec)
            try:
                with (out_root / f"progress_{model_name}.jsonl").open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps({
                        "task_id": tid, "model": model_name, "atom_id": aid, "parent_id": pid,
                        "bucket": it["bucket"], "status": rec["status"], "reason": rec["reason"],
                        "used_hook": used_hook, "elapsed_s": rec["elapsed_s"], "group_size": len(pending),
                    }, ensure_ascii=False) + "\n")
            except Exception:
                pass

        st_summary = dict(Counter(r["status"] for r in out_recs))
        print(
            f"[FAST-BATCH {model_name:9s} {tid} {pid:12s} n={len(pending):2d} hook={int(used_hook)}] -> "
            f"{st_summary} ({elapsed:5.1f}s / {elapsed/len(pending):4.1f}s per atom, calls={stats['calls']}, shots={len(shot_paths)})",
            flush=True,
        )
        return cached + out_recs

    except Exception as exc:
        elapsed = round(time.monotonic() - t0, 1)
        out_recs = []
        for it in pending:
            aid = it["atom_id"]
            safe_aid = re.sub(r"[^A-Za-z0-9._-]+", "_", aid)
            rf = out_root / model_name / tid / safe_aid / "result.json"
            rf.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "task_id": tid, "model": model_name, "atom_id": aid, "parent_id": pid,
                "bucket": it["bucket"], "elapsed_s": round(elapsed / max(1, len(pending)), 1),
                "status": "EXCEPTION", "reason": f"{type(exc).__name__}: {exc}"[:300], "stats": stats,
            }
            rf.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            out_recs.append(rec)
        print(f"[BATCH-ERR {model_name:9s} {tid} {pid}] {type(exc).__name__}: {exc}", flush=True)
        return cached + out_recs
    finally:
        await pool_mgr.release(model_name, tid)


async def main_async(args) -> int:
    global _API_SEM, _COOLDOWN_LOCK
    if not BASE_URL or not MODEL or not API_KEY:
        raise SystemExit("Set JUDGE_BASE_URL, JUDGE_MODEL and JUDGE_API_KEY before evaluating.")
    _API_SEM = asyncio.Semaphore(args.api_concurrency)
    _COOLDOWN_LOCK = asyncio.Lock()

    all_items = json.loads(Path(args.atoms_file).read_text(encoding="utf-8"))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.runs_dir:
        runs_root = Path(args.runs_dir)
        for m in models:
            entries = discover_model_entries(runs_root, model_name=m)
            injected = inject_model_entries(all_items, m, entries)
            print(f"[RUNS-DISCOVERY {m}] discovered {len(entries)} tasks, injected {injected} atom entries from {runs_root}", flush=True)
    skip_dirs = [Path(d.strip()) for d in args.skip_decided_dirs.split(",") if d.strip()]
    decided_by_model = {m: (load_decided_atoms_from_dirs(skip_dirs, m) if skip_dirs else set()) for m in models}

    selected = []
    for it in all_items:
        if args.bucket == "pure_visual" and it["bucket"] != "pure_visual":
            continue
        if args.bucket == "visual_hybrid" and it["bucket"] not in {"visual_hybrid", "visual_plus_source"}:
            continue
        if args.bucket == "visual_all" and not it.get("has_visual", it["bucket"] in {"pure_visual", "visual_hybrid", "visual_plus_source"}):
            continue
        if args.tasks and it["task_id"] not in set(args.tasks.split(",")):
            continue
        if args.parents and f"{it['task_id']}:{it['parent_id']}" not in set(args.parents.split(",")):
            continue
        selected.append(it)

    # Order by (model, task_id, parent_id, chunk_idx) so sibling chunks of the same
    # (model, task_id) execute concurrently and share one warm LeanBrowserPool!
    jobs = []
    rem_counts: dict[tuple[str, str], int] = defaultdict(int)
    for m in models:
        skip_set = decided_by_model.get(m, set())
        by_parent: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for it in selected:
            if (it["task_id"], it["atom_id"]) in skip_set:
                continue
            by_parent[(it["task_id"], it["parent_id"])].append(it)
        for (tid, pid), items in sorted(by_parent.items()):
            for ci, start in enumerate(range(0, len(items), args.chunk_size)):
                chunk = items[start : start + args.chunk_size]
                jobs.append((tid, pid, ci, chunk, m))
                rem_counts[(m, tid)] += 1

    pool_mgr = SharedTaskPoolManager(rem_counts)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    allow_hook = args.allow_hook or (os.environ.get("ARENA_ALLOW_PRECONDITION_HOOK", "").strip().lower() in {"1", "true", "yes", "on"})
    total_atoms = sum(len(j[3]) for j in jobs)

    print(
        f"Launching FAST-BATCHED visual eval: {len(jobs)} groups / {total_atoms} atoms "
        f"(bucket={args.bucket}, models={models}, chunk={args.chunk_size}, exp_effort={EXPLORER_EFFORT}, "
        f"judge_effort={JUDGE_EFFORT}, jpeg_explorer=ON, judge_png=LOSSLESS, pool=SHARED, conc={args.concurrency}, no_local_rpm_cap)",
        flush=True,
    )
    limits_path = Path(args.limits_file) if args.limits_file else LIMITS_FILE
    gate = DynamicConcurrencyGate(args.concurrency, limits_file=limits_path)
    queue: asyncio.Queue = asyncio.Queue()
    for j in jobs:
        queue.put_nowait(j)

    play_hints_map: dict[str, str] = {}
    if args.play_hints_file and Path(args.play_hints_file).is_file():
        try:
            play_hints_map = json.loads(Path(args.play_hints_file).read_text(encoding="utf-8"))
        except Exception:
            play_hints_map = {}

    results_all: list[dict] = []

    async def _worker() -> None:
        while True:
            async with gate:
                try:
                    tid, pid, ci, chunk, m = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    ph = play_hints_map.get(f"{tid}:{pid}")
                    res = await eval_group(
                        tid, pid, ci, chunk, m, out_root, args.max_turns, allow_hook, pool_mgr,
                        retry_unknown=args.retry_unknown, play_hint=ph,
                    )
                    results_all.extend(res)
                finally:
                    queue.task_done()

    t0 = time.monotonic()
    await asyncio.gather(*(_worker() for _ in range(args.concurrency)))
    flat = results_all
    wall = round(time.monotonic() - t0, 1)
    st_cnt = Counter(r.get("status") for r in flat)
    (out_root / f"summary_fast_{args.bucket}_{'_'.join(models)}.json").write_text(
        json.dumps({
            "bucket": args.bucket, "models": models, "groups": len(jobs),
            "total_units": len(flat), "wall_seconds": wall,
            "avg_s_per_atom_wall": round(wall / max(1, len(flat)), 2),
            "status_counts": dict(st_cnt),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== FAST-BATCHED DONE {args.bucket} {models} in {wall}s ({wall/max(1,len(flat)):.2f}s/atom wall) | {dict(st_cnt)} ===", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="visual_hybrid", choices=["pure_visual", "visual_hybrid", "visual_all"])
    ap.add_argument("--models", required=True)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--parents", default="")
    ap.add_argument("--atoms-file", required=True)
    ap.add_argument("--runs-dir", default="", help="Optional directory containing new model run artifacts")
    ap.add_argument("--skip-decided-dirs", default="", help="Optional comma-separated Stage 1/2 dirs whose PASS/FAIL atoms will be skipped")
    ap.add_argument("--limits-file", default="", help="Optional runtime_limits.json path for DynamicConcurrencyGate")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk-size", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--api-concurrency", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--allow-hook", action="store_true")
    ap.add_argument("--retry-unknown", action="store_true")
    ap.add_argument("--play-hints-file", default="")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
