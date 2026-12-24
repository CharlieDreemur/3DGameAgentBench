#!/usr/bin/env python3
"""Evaluate state, geometry and audio checks using host-recorded action timelines."""
from __future__ import annotations

import argparse
import asyncio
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

os.environ["ARENA_LEAN_ROUTE_RECOVERY"] = "1"

from app.services.lean_assertion import agent_loop
from app.services.lean_assertion.agent_loop import LeanBrowserPool
from app.services.lean_assertion.load_control import DEFAULT_LIMITS_FILE, DynamicConcurrencyGate
from app.services.lean_assertion.run_discovery import (
    discover_model_entries,
    inject_model_entries,
    load_decided_atoms_from_dirs,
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

BATCH_LEDGER_JUDGE_PROMPT = """You are an independent, rigorous game-behavior & state evaluator.
You are given a tamper-proof HOST-RECORDED LEDGER from a real headless Chromium run of a browser game
(exact Playwright inputs, frame numbers, live `window.__arena_state` readings, and host-read source lines).
The Explorer's own opinion is NOT shown — judge strictly from the host-recorded evidence below.

STRICT RULES (FAIL-CLOSED):
1. For each atom_id below, FIRST check whether the host-recorded ledger actually reached the required
   precondition AND executed the required trigger/action (e.g. pressing E near an exhibit, moving with W,
   triggering alarm/exit, etc.).
   - Note: `precondition_hook` is an audited harness helper used ONLY to set up a precondition (e.g.
     positioning the player or advancing a stage) before genuine inputs (`keys`/`click`/`hold`/`steer`)
     test the game's real logic. If a hook merely fabricated the tested outcome without genuine game
     execution, answer "unknown".
2. Answer "yes" (PASS) ONLY when the host-recorded state readings / before->after deltas / source lines
   CLEARLY AND UNAMBIGUOUSLY satisfy the requirement as written.
3. Answer "no" (FAIL) ONLY when the host-recorded ledger clearly proves the precondition held AND the
   required trigger occurred AND the game's actual recorded state/behavior CLEARLY VIOLATES the requirement.
4. Answer "unknown" whenever the precondition was not reached, the required state field was not sampled
   or is absent, the trigger was not executed, or evidence is ambiguous/incomplete. NEVER guess.

Parent rubric context:
{parent_text}

Host-recorded Ledger timeline (chronological):
{ledger_text}

Atoms to judge independently:
{items_block}

Reply with ONE JSON object ONLY in this exact schema:
{{
  "results": {{
    "<atom_id>": {{
      "precondition_verified": true | false,
      "answer": "yes" | "no" | "unknown",
      "evidence": "one concise sentence citing the exact ledger frames/values",
      "missing": "what would be needed if unknown (empty string when yes/no)",
      "confidence": "high" | "medium" | "low"
    }}
  }}
}}"""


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


def _call_openai_sync(full_prompt: str, timeout: int, effort: str, save_path: Path | None = None) -> tuple[dict, dict]:
    payload = {
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": 8192,
        "reasoning_effort": effort,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "You are a rigorous 3D game evaluation agent and state/behavior judge. Always reply with a single valid JSON object matching the requested schema.",
            },
            {"role": "user", "content": full_prompt},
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
            if save_path is not None:
                save_path.write_text(
                    json.dumps({"effort": effort, "usage": usage, "parsed": parsed}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            return parsed, usage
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
                    print(f"[429-BACKOFF] attempt={attempt+1}/6 sleeping {backoff:.1f}s", flush=True)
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


def _format_ledger(entries: list[dict]) -> tuple[str, bool]:
    lines: list[str] = []
    has_meaningful_runtime = False
    for e in entries:
        if not isinstance(e, dict):
            continue
        lid = e.get("id", "")
        k = e.get("kind", "")
        f = e.get("frame", 0)
        p = e.get("payload")
        if k == "action" and isinstance(p, dict):
            has_meaningful_runtime = True
            lines.append(f"[{lid} frame={f} ACTION] {json.dumps(p, ensure_ascii=False)[:320]}")
        elif k == "read" and isinstance(p, dict):
            if "probe_js" in p:
                has_meaningful_runtime = True
                lines.append(f"[{lid} frame={f} PROBE_JS] {json.dumps(p, ensure_ascii=False)[:1400]}")
            else:
                lines.append(f"[{lid} frame={f} STATE]  {json.dumps(p, ensure_ascii=False)[:500]}")
        elif k == "assert_verified" and isinstance(p, dict):
            has_meaningful_runtime = True
            lines.append(f"[{lid} frame={f} ASSERT_VERIFIED] {json.dumps(p, ensure_ascii=False)[:300]}")
        elif k == "source" and isinstance(p, dict):
            if p.get("lines"):
                src_body = "\n  ".join(str(x)[:200] for x in p["lines"][:35])
                lines.append(f"[{lid} frame={f} SOURCE_FN {p.get('name','')}]\n  {src_body[:1600]}")
            else:
                hits = p.get("hits") or []
                compact_hits = [" | ".join(h[:4])[:220] for h in hits[:3] if isinstance(h, list)]
                lines.append(f"[{lid} frame={f} SOURCE matches={p.get('matches')}] " + " ; ".join(compact_hits)[:500])
    return "\n".join(lines[-55:])[:14000], has_meaningful_runtime


def _norm_conf(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    return s if s in {"high", "medium", "low"} else None


def _map_answer(row: dict | None) -> dict:
    if not isinstance(row, dict):
        return {"status": "UNKNOWN", "unknown_reason": "invalid_judge_answer", "reasoning": "missing row", "answer": None, "confidence": None, "precondition_verified": None}
    ans = str(row.get("answer") or "").strip().lower()
    conf = _norm_conf(row.get("confidence"))
    pv = bool(row.get("precondition_verified")) if isinstance(row.get("precondition_verified"), bool) else None
    ev = str(row.get("evidence") or "")[:360]
    miss = str(row.get("missing") or "")[:300]
    if ans == "yes":
        return {"status": "PASS", "unknown_reason": None, "reasoning": ev, "answer": "yes", "confidence": conf, "precondition_verified": pv}
    if ans == "no":
        return {"status": "FAIL", "unknown_reason": None, "reasoning": ev, "answer": "no", "confidence": conf, "precondition_verified": pv}
    return {"status": "UNKNOWN", "unknown_reason": "insufficient_ledger_evidence", "reasoning": miss or ev, "answer": "unknown", "confidence": conf, "precondition_verified": pv}


async def dual_judge_ledger_batch(
    *,
    model_call,
    items: list[dict],
    parent_text: str,
    ledger_text: str,
    explorer_unknown: bool,
    timeout: int = 150,
) -> dict[str, dict]:
    def _build_prompt(subset: list[dict]) -> str:
        block = "\n".join(
            f"- \"{it['atom_id']}\" | bucket={it['bucket']} | when={str(it.get('when') or '')[:140]} | "
            f"check={str(it.get('check') or '')[:220]} | expect={str(it.get('expect') or '')[:240]}"
            for it in subset
        )
        return BATCH_LEDGER_JUDGE_PROMPT.format(
            parent_text=(parent_text or "")[:800],
            ledger_text=ledger_text or "(empty)",
            items_block=block,
        )

    async def _run_slot(slot_idx: int, subset: list[dict]) -> dict[str, dict]:
        prompt = _build_prompt(subset)
        try:
            parsed = await model_call({"messages": [{"role": "user", "content": prompt}]}, HARNESS, timeout, call_role="judge")
            raw_res = parsed.get("results") if isinstance(parsed, dict) else None
            if not isinstance(raw_res, dict):
                raw_res = {}
            out = {}
            for it in subset:
                aid = str(it["atom_id"])
                row = raw_res.get(aid) or raw_res.get(f"atom_id={aid}")
                if row is None:
                    # Deterministic unique-suffix fallback for minor key-prefix drift (e.g. a52.a53 -> a53)
                    tail = aid.rsplit(".", 1)[-1]
                    if tail and len(tail) >= 2:
                        cands = [k for k in raw_res if str(k).endswith("." + tail) and k not in {str(x["atom_id"]) for x in subset}]
                        if len(cands) == 1:
                            row = raw_res[cands[0]]
                if row is None and len(subset) == 1 and len(raw_res) == 1:
                    row = next(iter(raw_res.values()))
                v = _map_answer(row)
                out[aid] = {"slot": slot_idx, **v}
            return out
        except Exception as err:
            return {
                str(it["atom_id"]): {
                    "slot": slot_idx, "status": "UNKNOWN", "unknown_reason": "judge_error",
                    "reasoning": f"{type(err).__name__}: {err}"[:260], "answer": None, "confidence": None,
                }
                for it in subset
            }

    s1_map, s2_map = await asyncio.gather(_run_slot(1, items), _run_slot(2, items))
    need_tie = []
    for it in items:
        aid = str(it["atom_id"])
        s1, s2 = s1_map[aid], s2_map[aid]
        if any(s.get("unknown_reason") in {"judge_error", "invalid_judge_answer"} for s in (s1, s2)):
            continue
        sts = [s1["status"], s2["status"]]
        dec = {s for s in sts if s in {"PASS", "FAIL"}}
        if set(sts) == {"PASS", "FAIL"} or (len(dec) == 1 and "UNKNOWN" in sts):
            need_tie.append(it)

    tie_map = await _run_slot(3, need_tie) if need_tie else {}
    final: dict[str, dict] = {}
    for it in items:
        aid = str(it["atom_id"])
        slots = [s1_map[aid], s2_map[aid]]
        psts = [s["status"] for s in slots]
        if psts[0] == psts[1] and psts[0] in {"PASS", "FAIL"}:
            confs = [_norm_conf(s.get("confidence")) for s in slots]
            if all(c == "low" for c in confs):
                res = {"status": "UNKNOWN", "unknown_reason": "low_confidence", "reasoning": "all judge slots low confidence", "slots": slots, "agreed": False, "arbitrated": False}
            else:
                res = {"status": psts[0], "unknown_reason": None, "reasoning": slots[0]["reasoning"], "slots": slots, "agreed": True, "arbitrated": False}
        elif aid in tie_map:
            t = tie_map[aid]
            slots = slots + [t]
            if t["status"] in {"PASS", "FAIL"}:
                winner = t["status"]
                ws = [s for s in slots if s["status"] == winner]
                confs = [_norm_conf(s.get("confidence")) for s in ws]
                if winner == "FAIL":
                    conf_ok = all(c == "high" for c in confs)
                else:
                    conf_ok = all(c in {"high", "medium"} for c in confs) and any(c == "high" for c in confs)
                if len(ws) >= 2 and conf_ok:
                    best = next((s for s in ws if _norm_conf(s.get("confidence")) == "high"), ws[0])
                    res = {"status": winner, "unknown_reason": None, "reasoning": best["reasoning"], "slots": slots, "agreed": True, "arbitrated": True}
                else:
                    res = {"status": "UNKNOWN", "unknown_reason": "repeat_disagreement", "reasoning": f"disagreed after tie-break: {[s['status'] for s in slots]}", "slots": slots, "agreed": False, "arbitrated": True}
            else:
                res = {"status": "UNKNOWN", "unknown_reason": "repeat_disagreement", "reasoning": f"tie-break unknown: {[s['status'] for s in slots]}", "slots": slots, "agreed": False, "arbitrated": True}
        else:
            res = {"status": "UNKNOWN", "unknown_reason": slots[0].get("unknown_reason") or "insufficient_ledger_evidence", "reasoning": slots[0].get("reasoning") or "", "slots": slots, "agreed": False, "arbitrated": False}

        # Keep FAIL only when >=2 independent FAIL judge slots explicitly verified precondition_verified=True at high confidence.
        if explorer_unknown and res["status"] == "FAIL":
            fail_slots = [s for s in (res.get("slots") or []) if s.get("status") == "FAIL"]
            verified_high_fail = (
                len(fail_slots) >= 2
                and all(s.get("precondition_verified") is True for s in fail_slots)
                and all(_norm_conf(s.get("confidence")) == "high" for s in fail_slots)
            )
            if not verified_high_fail:
                res = {**res, "status": "UNKNOWN", "unknown_reason": "precondition_unverified_downgraded_fail", "agreed": False}
        final[aid] = res
    return final


def _load_decided_state_pass(state_pass_dir: Path, model_name: str) -> set[str]:
    decided: set[str] = set()
    mdir = state_pass_dir / model_name
    if not mdir.is_dir():
        return decided
    for p in mdir.glob("*.json"):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            for d in obj.get("diagnostics") or []:
                if isinstance(d, dict) and d.get("status") in {"PASS", "FAIL"} and d.get("atom_id"):
                    decided.add(str(d["atom_id"]))
        except Exception:
            pass
    return decided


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
    play_hint: str | None = None,
    retry_downgraded: bool = False,
) -> list[dict]:
    retry_reasons = {"judge_error"}
    if retry_downgraded:
        retry_reasons.add("precondition_unverified_downgraded_fail")
    pending, cached, fingerprints = prepare_batch(
        items, model_name, tid, out_root, retry_reasons=retry_reasons,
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
        lines.append(f"[{idx}] {it['atom_id']}: {chk} | expect: {exp[:170]}")
        w = (a.get("when") or "").strip()
        if w and w not in whens:
            whens.append(w)
        d_txt = (a.get("do") or "").strip()
        if d_txt and d_txt not in dos:
            dos.append(d_txt)

    parent_text = (pending[0].get("parent_text") or (pending[0]["atom"].get("source_quote") or "")).strip()
    composite_check = (
        f"Shared state/geometry/behavior exploration for parent {pid} ({len(pending)} sub-checks in ONE browser run).\n"
        f"CRITICAL HIGH-PRECISION PROTOCOL:\n"
        f"1. Turn 1: Enter active gameplay (`click(text=...)` or `keys=['Enter']`/`['Space']`) AND use `probe_js` "
        f"(using `closure_vars` from preflight!) to inspect internal objects/coordinates/weights/colliders/speeds that "
        f"`window.__arena_state` does not export!\n"
        f"2. If any sub-check verifies formulas/constants/tables or removed mechanics, call `read_function(name=...)` "
        f"or `probe_js` so the exact definitions are recorded in the host Ledger.\n"
        f"3. For interactive/spatial/threshold checks: use `precondition_hook` ONLY to set up the precondition "
        f"(e.g. position player 1.0m from exhibit 0, or advance stage/night counter) — NEVER directly set the tested outcome "
        f"flag (e.g. NEVER set `taken=true` when testing pickup; instead move near item and press real `E`!).\n"
        f"4. Call `probe_js` or `read` BEFORE AND AFTER every genuine input (`keys`/`hold`/`click`/`steer`) so the "
        f"host Ledger captures exact numerical before->after transitions (positions, distances, speeds, counts, scores).\n"
        f"5. Finish with `answer` once evidence is collected.\n"
        + "\n".join(lines)
    )
    norm_atom = {
        "atom_id": f"{tid}.{pid}.chunk{chunk_idx}",
        "check": composite_check[:3200],
        "expect": "\n".join(lines)[:1800],
        "do": "; ".join(dos)[:600],
        "when": "; ".join(whens)[:600],
        "contract": {
            "expected": "\n".join(lines)[:1200],
            "input_or_trigger": "; ".join(dos)[:400],
            "conditions": ["; ".join(whens)[:400]] if whens else [],
            "evidence": [{"kind": "state"}],
        },
    }

    stats = {"calls": 0, "total_in": 0, "total_out": 0}

    async def model_call(prompt, harness_id, timeout, images=None, call_role=None):
        stats["calls"] += 1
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
        assert _API_SEM is not None
        await _wait_if_cooling_down()
        async with _API_SEM:
            try:
                parsed, usage = await asyncio.to_thread(
                    _call_openai_sync, full_prompt, int(timeout or 150), effort, inv_dir / f"{call_name}.json"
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
            target="; ".join(whens[:3])[:300] or composite_check[:300],
            model_call=model_call,
            harness_id=HARNESS,
            timeout=120,
            shot_dir=shot_dir,
            budget={"max_turns": max_turns, "max_frames": 3600, "max_screenshots": 0, "max_wall_seconds": 180},
            skip_submission_audit=True,
            browser_pool=shared_pool,
            play_hint=play_hint,
            allow_precondition_hook=allow_hook,
        )
        entries = agent_res["ledger"]["entries"] if isinstance(agent_res.get("ledger"), dict) else (agent_res.get("ledger") or [])
        ledger_text, has_runtime = _format_ledger(entries)
        used_hook = bool(agent_res.get("used_hook"))
        exp_status = str(agent_res.get("status") or "UNKNOWN").upper()

        if not entries or not has_runtime:
            per_atom = {
                it["atom_id"]: {
                    "status": "UNKNOWN",
                    "unknown_reason": "no_runtime_evidence",
                    "reasoning": str(agent_res.get("error") or agent_res.get("claim") or "no runtime actions recorded")[:300],
                    "slots": [],
                    "agreed": False,
                }
                for it in pending
            }
        else:
            judge_items = [
                {
                    "atom_id": it["atom_id"],
                    "bucket": it["bucket"],
                    "when": it["atom"].get("when") or "",
                    "check": (it["atom"].get("check") or it["atom"].get("text") or "").strip(),
                    "expect": (it["atom"].get("expect") or "").strip(),
                }
                for it in pending
            ]
            per_atom = await dual_judge_ledger_batch(
                model_call=model_call,
                items=judge_items,
                parent_text=parent_text,
                ledger_text=ledger_text,
                explorer_unknown=(exp_status == "UNKNOWN"),
                timeout=150,
            )

        elapsed = round(time.monotonic() - t0, 1)
        out_recs = []
        for it in pending:
            aid = it["atom_id"]
            v = dict(per_atom[aid])
            # Accuracy invariant: precondition_hook can prove PASS, never FAIL.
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
                "batched_ledger_dual_judge": True,
                "status": v["status"],
                "agreed": v.get("agreed", False),
                "reason": v.get("unknown_reason") or v.get("reason"),
                "reasoning": (v.get("reasoning") or "")[:400],
                "slots": v.get("slots") or [],
                "explorer_status": exp_status,
                "explorer_turns": (agent_res.get("budget_used") or {}).get("turns"),
                "used_precondition_hook": used_hook,
                "stats": stats,
            }
            rf.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            out_recs.append(rec)

        st_summary = dict(Counter(r["status"] for r in out_recs))
        print(
            f"[LEDGER-BATCH {model_name:9s} {tid} {pid:12s} n={len(pending):2d} hook={int(used_hook)}] -> "
            f"{st_summary} ({elapsed:5.1f}s / {elapsed/len(pending):4.1f}s per atom, calls={stats['calls']}, ledger={len(entries)})",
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
        print(f"[LEDGER-ERR {model_name:9s} {tid} {pid}] {type(exc).__name__}: {exc}", flush=True)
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
    buckets = set(args.buckets.split(","))
    task_filter = set(args.tasks.split(",")) if args.tasks else None
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.runs_dir:
        runs_root = Path(args.runs_dir)
        for m in models:
            entries = discover_model_entries(runs_root, model_name=m)
            injected = inject_model_entries(all_items, m, entries)
            print(f"[RUNS-DISCOVERY {m}] discovered {len(entries)} tasks, injected {injected} atom entries from {runs_root}", flush=True)

    skip_dirs = [Path(d.strip()) for d in args.skip_decided_dirs.split(",") if d.strip()]
    decided_pairs_by_model = {m: (load_decided_atoms_from_dirs(skip_dirs, m) if skip_dirs else set()) for m in models}
    decided_by_model: dict[str, set[str]] = {}
    if args.skip_state_pass_decided and args.state_pass_dir:
        sp_dir = Path(args.state_pass_dir)
        for m in models:
            decided_by_model[m] = _load_decided_state_pass(sp_dir, m)

    jobs = []
    rem_counts: dict[tuple[str, str], int] = defaultdict(int)
    for m in models:
        skip_set = decided_by_model.get(m, set())
        skip_pairs = decided_pairs_by_model.get(m, set())
        by_parent: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for it in all_items:
            if it["bucket"] not in buckets:
                continue
            if task_filter and it["task_id"] not in task_filter:
                continue
            if it["atom_id"] in skip_set or (it["task_id"], it["atom_id"]) in skip_pairs:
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
        f"Launching LEDGER-BATCHED state/geom/audio eval: {len(jobs)} groups / {total_atoms} atoms "
        f"(buckets={sorted(buckets)}, models={models}, chunk={args.chunk_size}, exp={EXPLORER_EFFORT}, judge={JUDGE_EFFORT}, conc={args.concurrency})",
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
                        play_hint=ph, retry_downgraded=args.retry_downgraded,
                    )
                    results_all.extend(res)
                finally:
                    queue.task_done()

    t0 = time.monotonic()
    await asyncio.gather(*(_worker() for _ in range(args.concurrency)))
    wall = round(time.monotonic() - t0, 1)
    st_cnt = Counter(r.get("status") for r in results_all)
    print(f"\n=== LEDGER-BATCHED DONE {sorted(buckets)} {models} in {wall}s ({wall/max(1,len(results_all)):.2f}s/atom wall) | {dict(st_cnt)} ===", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", default="state_only,geometry,audio")
    ap.add_argument("--models", required=True)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--atoms-file", required=True)
    ap.add_argument("--runs-dir", default="", help="Optional directory containing new model run artifacts")
    ap.add_argument("--skip-decided-dirs", default="", help="Optional comma-separated Stage 1/2 dirs whose PASS/FAIL atoms will be skipped")
    ap.add_argument("--limits-file", default="", help="Optional runtime_limits.json path for DynamicConcurrencyGate")
    ap.add_argument("--state-pass-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-state-pass-decided", action="store_true", default=True)
    ap.add_argument("--chunk-size", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--api-concurrency", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--allow-hook", action="store_true")
    ap.add_argument("--retry-downgraded", action="store_true")
    ap.add_argument("--play-hints-file", default="")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
