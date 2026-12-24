#!/usr/bin/env python3
"""Rejudge the same saved evidence across judge providers and compare their verdicts."""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "runtime_module"))
sys.path.insert(0, str(REPO_ROOT / "authoring_module"))

from app.services.lean_assertion.cartographer import (  # noqa: E402
    LOADED_EVALUATOR_SHA256,
    _atomic_write_json,
    _extract_json,
    _file_sha256,
    _safe,
    judge_scenario_atoms,
    merge_scenario_verdicts,
)
from scripts.hardbench_release.build_entries_lock import (  # noqa: E402
    collect_stage1_evidence_manifest,
    compute_evidence_fingerprint,
    verify_locked_source,
)
from scripts.hardbench_release.codex_llm_caller import (  # noqa: E402
    TRANSPORT as CODEX_TRANSPORT,
    bind_output_root,
    channel_transport,
    codex_login_problem,
    judge_identity_of,
    make_codex_llm_caller,
)
from scripts.hardbench_release import source_evidence as s2v31  # noqa: E402
from scripts.hardbench_release.score_model_irt_dw2 import score_from_frozen  # noqa: E402

EFFORT_FALLBACK_CHAIN = ("max", "xhigh", "high", "medium", "low")


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def parse_effort_map(spec: str) -> dict[str, str | None]:
    """Parse --effort-map spec:
      - 'passthrough' (default): send effort verbatim
      - 'none': omit reasoning_effort from API payload
      - 'xhigh=high,max=high': remap specific effort values
    """
    s = (spec or "passthrough").strip()
    if not s or s.lower() == "passthrough":
        return {}
    if s.lower() == "none":
        return {"*": None}
    out: dict[str, str | None] = {}
    for part in s.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            val = v.strip()
            out[k.strip()] = None if val.lower() in {"none", ""} else val
    return out


def parse_temperature(spec: str) -> float | None:
    s = (spec or "0.0").strip().lower()
    if s in {"none", "omit", ""}:
        return None
    return float(s)


def _step_down_effort(effort: str) -> str:
    if effort in EFFORT_FALLBACK_CHAIN:
        idx = EFFORT_FALLBACK_CHAIN.index(effort)
        if idx + 1 < len(EFFORT_FALLBACK_CHAIN):
            return EFFORT_FALLBACK_CHAIN[idx + 1]
    return effort


def build_chat_payload(
    *,
    model: str,
    system_prompt: str,
    user_text: str,
    images: list[Path],
    effort: str,
    effort_map: dict[str, str | None],
    temperature: float | None,
    max_tokens: int,
    use_response_format: bool = True,
) -> dict[str, Any]:
    img_blocks: list[dict[str, Any]] = []
    for p in images:
        if not p.is_file():
            continue
        raw = p.read_bytes()
        mime = "image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        b64 = base64.b64encode(raw).decode("ascii")
        img_blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    user_content: str | list[dict[str, Any]]
    if img_blocks:
        user_content = [{"type": "text", "text": user_text}, *img_blocks]
    else:
        user_content = user_text

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if use_response_format:
        payload["response_format"] = {"type": "json_object"}

    if "*" in effort_map:
        mapped = effort_map["*"]
    else:
        mapped = effort_map.get(effort, effort)
    if mapped:
        payload["reasoning_effort"] = mapped
    return payload


def _extract_reasoning_tokens(usage: dict[str, Any]) -> int:
    details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        return int(details["reasoning_tokens"])
    if usage.get("reasoning_tokens") is not None:
        return int(usage["reasoning_tokens"])
    return 0


def _call_openai_json_once_portable(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    images: list[Path],
    effort: str,
    effort_map: dict[str, str | None],
    temperature: float | None,
    timeout: int,
    max_tokens: int,
    use_response_format: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    payload = build_chat_payload(
        model=model,
        system_prompt=system_prompt,
        user_text=user_text,
        images=images,
        effort=effort,
        effort_map=effort_map,
        temperature=temperature,
        max_tokens=max_tokens,
        use_response_format=use_response_format,
    )
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        doc = json.loads(resp.read().decode("utf-8", errors="replace"))
    choice = doc["choices"][0]
    msg = choice["message"]
    finish_reason = choice.get("finish_reason")
    usage = doc.get("usage") or {}
    content_str = msg.get("content") or ""
    if not content_str.strip():
        rtok = _extract_reasoning_tokens(usage)
        raise ValueError(
            f"Empty model response (finish_reason={finish_reason}, "
            f"prompt_tokens={usage.get('prompt_tokens')}, "
            f"completion_tokens={usage.get('completion_tokens')}, "
            f"reasoning_tokens={rtok}, max_tokens={max_tokens})"
        )
    try:
        parsed = _extract_json(content_str)
    except Exception as parse_exc:
        if finish_reason == "length":
            rtok = _extract_reasoning_tokens(usage)
            raise ValueError(
                f"Truncated JSON (finish_reason=length, "
                f"completion_tokens={usage.get('completion_tokens')}, "
                f"reasoning_tokens={rtok}, max_tokens={max_tokens}): {parse_exc}"
            ) from parse_exc
        raise
    return parsed, usage, finish_reason


def make_portable_llm_caller(
    *,
    base_url: str,
    api_key: str,
    model: str,
    api_concurrency: int = 8,
    max_rpm: float = 0.0,
    effort_map: dict[str, str | None] | None = None,
    max_tokens_cap: int = 65536,
    temperature: float | None = 0.0,
    use_response_format: bool = True,
):
    sem = asyncio.Semaphore(max(1, int(api_concurrency)))
    rpm_lock = asyncio.Lock()
    req_times: deque[float] = deque()
    rpm_cap = max(0, int(max_rpm))
    emap = effort_map or {}
    stats: dict[str, Any] = {
        "calls": 0,
        "errors": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "wall_seconds": 0.0,
        "image_calls": 0,
    }

    async def _wait_rpm() -> None:
        if rpm_cap <= 0:
            return
        while True:
            async with rpm_lock:
                now = time.monotonic()
                while req_times and (now - req_times[0]) >= 60.0:
                    req_times.popleft()
                if len(req_times) < rpm_cap:
                    req_times.append(now)
                    return
                sleep_s = max(0.05, 60.0 - (now - req_times[0]) + 0.05)
            await asyncio.sleep(min(sleep_s, 2.0))

    async def _call(
        system_prompt: str,
        user_text: str,
        images: list[Path] | None = None,
        effort: str = "high",
        timeout: int = 420,
        max_tokens: int = 16384,
        allow_effort_fallback: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        max_attempts = 3
        last_err: Exception | None = None
        cur_effort = effort
        cur_max_tokens = min(int(max_tokens), int(max_tokens_cap))
        for attempt in range(max_attempts):
            await _wait_rpm()
            t_call = time.monotonic()
            cur_temp = temperature if (temperature is None or attempt == 0) else min(1.0, temperature + 0.15)
            try:
                async with sem:
                    parsed, usage, _ = await asyncio.to_thread(
                        _call_openai_json_once_portable,
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        system_prompt=system_prompt,
                        user_text=user_text,
                        images=images or [],
                        effort=cur_effort,
                        effort_map=emap,
                        temperature=cur_temp,
                        timeout=timeout,
                        max_tokens=cur_max_tokens,
                        use_response_format=use_response_format,
                    )
                stats["calls"] += 1
                stats["image_calls"] += 1 if images else 0
                stats["wall_seconds"] += time.monotonic() - t_call
                stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                stats["reasoning_tokens"] += _extract_reasoning_tokens(usage)
                return parsed, usage
            except urllib.error.HTTPError as e:
                stats["errors"] += 1
                e.close()
                last_err = RuntimeError(f"HTTP {e.code}")
                print(f"[LLM-HTTP-ERR] attempt={attempt+1}/{max_attempts} HTTP {e.code}", flush=True)
                if e.code in {429, 500, 502, 503, 504} and attempt < max_attempts - 1:
                    backoff = min(25.0, (1.8 * (1.8 ** attempt)) + random.uniform(0.3, 1.4))
                    await asyncio.sleep(backoff)
                    continue
                raise last_err
            except Exception as e:
                stats["errors"] += 1
                last_err = e
                is_len = "finish_reason=length" in str(e)
                if is_len:
                    cur_max_tokens = min(int(max_tokens_cap), max(cur_max_tokens, 24576) + 8192)
                    if allow_effort_fallback:
                        cur_effort = _step_down_effort(cur_effort)
                print(f"[LLM-ERR] attempt={attempt+1}/{max_attempts} {type(e).__name__}: {e}", flush=True)
                if attempt < max_attempts - 1:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                raise
        assert last_err is not None
        raise last_err

    _call._judge_model = model  # type: ignore[attr-defined]
    _call._stats = stats  # type: ignore[attr-defined]
    return _call


def _has_slot_judge_error(rec: dict[str, Any]) -> bool:
    rsn = str(rec.get("reason") or rec.get("unknown_reason") or "")
    if "judge_error" in rsn or "scenario_execution_error" in rsn:
        return True
    slots = rec.get("slots") or []
    return any(isinstance(s, dict) and s.get("unknown_reason") == "judge_error" for s in slots)


def is_healthy_s1_task(task_dir: Path, expected_evidence_sha256: str = "") -> bool:
    """Return True iff Stage 1 summary & all atom results are healthy and match expected evidence_sha256."""
    sf = task_dir / "summary.json"
    if not sf.is_file():
        return False
    try:
        summ = json.loads(sf.read_text(encoding="utf-8"))
    except Exception:
        return False
    if expected_evidence_sha256:
        prov_ev = str((summ.get("provenance") or {}).get("evidence_sha256") or "")
        if prov_ev != expected_evidence_sha256:
            return False
    atoms_dir = task_dir / "atoms"
    rfs = list(atoms_dir.rglob("result.json")) if atoms_dir.is_dir() else []
    if not rfs:
        return False
    for rf in rfs:
        try:
            d = json.loads(rf.read_text(encoding="utf-8"))
        except Exception:
            return False
        if expected_evidence_sha256 and (d.get("provenance") or {}).get("evidence_sha256") != expected_evidence_sha256:
            return False
        if d.get("status") not in {"PASS", "FAIL", "UNKNOWN"} or _has_slot_judge_error(d):
            return False
    return True


def is_valid_s2_result(rf: Path, expected_evidence_sha256: str = "") -> bool:
    """Return True iff a Stage 2 result.json has no single-slot judge_error and matches evidence_sha256."""
    if not rf.is_file():
        return False
    try:
        d = json.loads(rf.read_text(encoding="utf-8"))
    except Exception:
        return False
    if d.get("status") not in {"PASS", "FAIL", "UNKNOWN"}:
        return False
    if expected_evidence_sha256:
        prov_ev = str((d.get("provenance") or {}).get("evidence_sha256") or "")
        if prov_ev != expected_evidence_sha256:
            return False
    slots = d.get("slots") or []
    if not slots:
        # Host fail-closed pure_visual gate has 2 slots; empty slots indicates a broken/incomplete write.
        return False
    if any(isinstance(s, dict) and s.get("unknown_reason") == "judge_error" for s in slots):
        return False
    return True


def load_locked_evidence_packs(
    entry_info: dict[str, Any],
    evidence_roots: list[str],
    model: str,
    tid: str,
    *,
    allow_evidence_drift: bool = False,
) -> tuple[str, list[tuple[Path, dict[str, Any]]]]:
    """Load frozen Stage 1 evidence_pack.json files and verify evidence_sha256 against lock."""
    locked_packs = entry_info.get("evidence_packs")
    locked_sha = str(entry_info.get("evidence_sha256") or "")

    if isinstance(locked_packs, list):
        live_manifest: list[dict[str, Any]] = []
        loaded: list[tuple[Path, dict[str, Any]]] = []
        for item in locked_packs:
            ep = Path(item["evidence_pack_path"])
            if not ep.is_file():
                raise SystemExit(f"Missing locked evidence_pack.json for {model}/{tid}: {ep}")
            pk = json.loads(ep.read_text(encoding="utf-8"))
            shots_dir = Path(item.get("shots_dir") or (ep.parent / "shots"))
            shot_entries: list[dict[str, str]] = []
            if shots_dir.is_dir():
                for sp in sorted(shots_dir.iterdir()):
                    if sp.is_file() and sp.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                        shot_entries.append({"file": sp.name, "sha256": _file_sha256(sp)})
            live_manifest.append(
                {
                    "scenario_id": str(item["scenario_id"]),
                    "evidence_pack_sha256": _file_sha256(ep),
                    "shots": shot_entries,
                }
            )
            loaded.append((shots_dir, s2v31.relocate_pack_shots(pk, shots_dir)))
        live_sha = compute_evidence_fingerprint(live_manifest)
        if locked_sha and live_sha != locked_sha and not allow_evidence_drift:
            raise SystemExit(
                f"Evidence SHA256 drift for {model}/{tid}: lock={locked_sha} vs disk={live_sha}. "
                "Frozen Stage 1 evidence changed since entries_lock.json was built; re-run build_entries_lock.py "
                "or pass --allow-evidence-drift to override."
            )
        return live_sha, loaded

    # Backward compatibility with v1 entries_lock.json (roots only)
    live_sha, packs_meta = collect_stage1_evidence_manifest(evidence_roots, model, tid)
    loaded = []
    for item in packs_meta:
        ep = Path(item["evidence_pack_path"])
        shots_dir = Path(item["shots_dir"])
        loaded.append((shots_dir, s2v31.relocate_pack_shots(json.loads(ep.read_text(encoding="utf-8")), shots_dir)))
    return live_sha, loaded


async def rejudge_stage1_task(
    model: str,
    tid: str,
    atoms: list[dict[str, Any]],
    pack_entries: list[tuple[Path, dict[str, Any]]],
    source_sha256: str,
    evidence_sha256: str,
    out_s1_root: Path,
    call_llm,
    *,
    judge_effort: str = "xhigh",
    force: bool = False,
) -> dict[str, Any]:
    task_dir = out_s1_root / _safe(model) / _safe(tid)
    summary_file = task_dir / "summary.json"
    if not force and is_healthy_s1_task(task_dir, expected_evidence_sha256=evidence_sha256):
        return json.loads(summary_file.read_text(encoding="utf-8"))

    atoms_map = {it["atom_id"]: it for it in atoms}
    atoms_sha = hashlib.sha256(
        json.dumps(sorted(atoms_map.keys()), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    t0 = time.monotonic()
    per_sc_verdicts: list[dict[str, dict[str, Any]]] = []
    if pack_entries:
        per_sc_verdicts = list(
            await asyncio.gather(
                *(
                    judge_scenario_atoms(
                        pk,
                        atoms_map,
                        call_llm,
                        judge_effort=judge_effort,
                        allowed_shot_dir=shot_dir,
                    )
                    for shot_dir, pk in pack_entries
                )
            )
        )
    merged = merge_scenario_verdicts(per_sc_verdicts) if per_sc_verdicts else {}

    provenance = {
        "mode": "level1_fixed_evidence_rejudge",
        "evaluator_sha256": LOADED_EVALUATOR_SHA256,
        "source_sha256": source_sha256,
        "atoms_sha256": atoms_sha,
        "evidence_sha256": evidence_sha256,
        "judge_model": getattr(call_llm, "_judge_model", "unknown"),
        "judge_effort": judge_effort,
        "frozen_scenarios_count": len(pack_entries),
    }

    final_cnt: Counter[str] = Counter()
    for it in atoms:
        aid = it["atom_id"]
        v = merged.get(aid) or {
            "status": "UNKNOWN",
            "reason": "not_covered_by_frozen_evidence" if pack_entries else "no_frozen_stage1_evidence",
            "reasoning": "No frozen Stage 1 scenario evidence pack covered this atom.",
            "slots": [],
            "agreed": False,
        }
        final_cnt[v.get("status") or "UNKNOWN"] += 1
        rf = task_dir / "atoms" / _safe(aid) / "result.json"
        rec = {
            "task_id": tid,
            "model": model,
            "atom_id": aid,
            "parent_id": it.get("parent_id"),
            "bucket": it.get("bucket"),
            "check": (it.get("atom") or {}).get("check") or (it.get("atom") or {}).get("text") or "",
            "route_a_v5_rejudge": True,
            "provenance": provenance,
            **v,
        }
        _atomic_write_json(rf, rec)

    wall = round(time.monotonic() - t0, 1)
    dec = final_cnt["PASS"] + final_cnt["FAIL"]
    summary = {
        "task_id": tid,
        "model": model,
        "route_a_version": "v5_fixed_evidence_rejudge",
        "provenance": provenance,
        "total_atoms": len(atoms),
        "scenarios": len(pack_entries),
        "wall_seconds": wall,
        "status_counts": dict(final_cnt),
        "decided_pct": round(dec / max(1, len(atoms)) * 100.0, 1),
    }
    _atomic_write_json(summary_file, summary)
    return summary


def select_smoke_task(
    lock: dict[str, Any], by_tid: dict[str, list[dict[str, Any]]], model: str
) -> str:
    """Pick a lightweight covered task that has both frozen screenshots and visual atoms."""
    mentries = lock["models"][model]["entries"]
    candidates: list[tuple[int, int, int, str]] = []
    for tid, info in mentries.items():
        atoms = by_tid.get(tid) or []
        if not atoms:
            continue
        has_vis = 1 if any(a.get("has_visual") or a.get("bucket") in {"pure_visual", "visual_hybrid"} for a in atoms) else 0
        shots = int(info.get("evidence_shot_count") or 0)
        # Prefer: has screenshots (1), has visual atom (1), smallest atom count (prefer 2..6)
        candidates.append((-(1 if shots > 0 else 0), -has_vis, abs(len(atoms) - 3), tid))
    if not candidates:
        raise SystemExit(f"Model '{model}' has no covered tasks in lock file for --smoke.")
    candidates.sort()
    return candidates[0][3]


def build_channels_from_args(args: argparse.Namespace) -> list[tuple[str, str, str, str, int, float]]:
    """Return list of (ch_name, base_url, api_key, model, api_conc, max_rpm).

    A Codex CLI channel (``--transport codex-cli``, or ``CHn_TRANSPORT=codex-cli`` in the env
    file) has base_url ``codex-cli`` and no key: it answers through the local ``codex exec`` login.
    """
    if getattr(args, "transport", "openai") == CODEX_TRANSPORT and not args.env_file:
        return [("CH1", CODEX_TRANSPORT, "", args.model or "gpt-6.1-terra", args.api_conc, 0.0)]
    if not args.env_file:
        api_key = os.environ.get("JUDGE_API_KEY", "").strip()
        if not (args.base_url and api_key and args.model):
            raise SystemExit("Set JUDGE_BASE_URL, JUDGE_API_KEY and JUDGE_MODEL or supply --env-file.")
        return [("CH1", args.base_url, api_key, args.model, args.api_conc, args.max_rpm)]
    env = load_env(Path(args.env_file))
    if args.channels:
        ch_names = [c.strip() for c in args.channels.split(",") if c.strip()]
    else:
        ch_names = []
        for idx in range(1, 9):
            cname = f"CH{idx}"
            if f"{cname}_MODEL" in env and (channel_transport(env, cname) == CODEX_TRANSPORT
                                            or (f"{cname}_BASE_URL" in env and f"{cname}_API_KEY" in env)):
                ch_names.append(cname)
    if not ch_names:
        raise SystemExit(f"No CH*_BASE_URL / CH*_API_KEY / CH*_MODEL found in {args.env_file}")
    out = []
    for c in ch_names:
        conc = int(env.get(f"{c}_CONCURRENCY", args.api_conc))
        rpm = float(env.get(f"{c}_MAX_RPM", args.max_rpm))
        if channel_transport(env, c) == CODEX_TRANSPORT:
            out.append((c, CODEX_TRANSPORT, "", env[f"{c}_MODEL"], conc, 0.0))
        else:
            out.append((c, env[f"{c}_BASE_URL"], env[f"{c}_API_KEY"], env[f"{c}_MODEL"], conc, rpm))
    return out


def make_channel_caller(
    ch_cfg: tuple[str, str, str, str, int, float],
    *,
    args: argparse.Namespace,
    effort_map: dict[str, str | None],
    temperature: float | None,
    use_response_format: bool,
    record_root: Path,
):
    """The judge caller for one channel. Codex channels ignore the payload options (effort map,
    temperature, response_format, max_tokens): the CLI takes the effort (capped at xhigh) only."""
    cname, burl, akey, mdl, conc, rpm = ch_cfg
    if burl == CODEX_TRANSPORT:
        return make_codex_llm_caller(
            model=mdl, binary=getattr(args, "codex_bin", "") or "codex", concurrency=conc,
            record_dir=record_root / "codex_calls" / cname,
            browse_source=getattr(args, "codex_source", "browse") == "browse",
            lean_context=getattr(args, "codex_context", "lean") == "lean",
        )
    return make_portable_llm_caller(
        base_url=burl, api_key=akey, model=mdl, api_concurrency=conc, max_rpm=rpm,
        effort_map=effort_map, max_tokens_cap=args.max_tokens_cap,
        temperature=temperature, use_response_format=use_response_format,
    )


def _merge_stats(target: dict[str, Any], delta: dict[str, Any]) -> None:
    for k in ("calls", "errors", "prompt_tokens", "completion_tokens", "reasoning_tokens", "image_calls"):
        target[k] = int(target.get(k, 0)) + int(delta.get(k, 0))
    # Codex callers also count cached input, source browsing and usage-limit waits.
    for k in ("cached_input_tokens", "workspace_calls", "commands", "sandbox_denied_commands",
              "discarded_tool_use", "usage_limit_waits"):
        if k in delta:
            target[k] = int(target.get(k, 0)) + int(delta.get(k, 0))
    target["wall_seconds"] = round(float(target.get("wall_seconds", 0.0)) + float(delta.get("wall_seconds", 0.0)), 2)


def verify_cached_rejudge(judge_root: Path, model: str, tid: str, source: str,
                          evidence: str, atoms: str, effort: str) -> None:
    s1 = judge_root / model / "stage1_rejudge" / _safe(model) / _safe(tid)
    s2 = judge_root / model / "stage2_rejudge" / model / tid
    expected = dict(source_sha256=source, evidence_sha256=evidence, atoms_sha256=atoms,
                    evaluator_sha256=LOADED_EVALUATOR_SHA256, judge_effort=effort)
    for path in [s1 / "summary.json", *s1.glob("atoms/*/result.json"), *s2.glob("*/result.json")]:
        if not path.is_file():
            continue
        record = json.loads(path.read_bytes())
        prov = record.get("provenance") or {}
        if (record.get("task_id") != tid or record.get("model") != model
                or any(prov.get(k) != v for k, v in expected.items())
                or (path.name == "result.json" and _safe(record.get("atom_id")) != path.parent.name)):
            raise ValueError(f"Stale cached rejudge at {path}. Use a fresh destination.")


async def run_rejudge(args: argparse.Namespace) -> int:
    lock = json.loads(Path(args.lock_file).read_text(encoding="utf-8"))
    if lock["evaluator_sha256"] != LOADED_EVALUATOR_SHA256:
        raise SystemExit(
            f"Evaluator SHA256 mismatch! lock={lock['evaluator_sha256']} vs loaded={LOADED_EVALUATOR_SHA256}. "
            "Re-run build_entries_lock.py or checkout the locked evaluator commit before re-judging."
        )

    manifest_path = Path(lock["manifest_path"])
    if not manifest_path.is_file():
        raise SystemExit(f"Missing locked manifest: {manifest_path}")
    live_manifest_sha = _file_sha256(manifest_path)
    if lock.get("manifest_sha256") and live_manifest_sha != lock["manifest_sha256"]:
        raise SystemExit(
            f"Manifest SHA256 drift! lock={lock['manifest_sha256']} vs disk={live_manifest_sha}."
        )

    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tid[r["task_id"]].append(r)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in lock["models"]:
            raise SystemExit(f"Model '{m}' not found in {args.lock_file}")

    task_filter = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    if args.smoke and not task_filter:
        smoke_tid = select_smoke_task(lock, by_tid, models[0])
        task_filter = {smoke_tid}
        models = [models[0]]

    channels = build_channels_from_args(args)
    identity = judge_identity_of([(CODEX_TRANSPORT if c[1] == CODEX_TRANSPORT else "openai", c[3]) for c in channels],
                                 source=getattr(args, "codex_source", "browse"),
                                 context=getattr(args, "codex_context", "lean"))
    for ch_cfg in channels:
        if ch_cfg[1] == CODEX_TRANSPORT:
            problem = codex_login_problem(getattr(args, "codex_bin", "") or "codex")
            if problem:
                raise SystemExit(f"Codex channel {ch_cfg[0]} is not usable: {problem}")
    emap = parse_effort_map(args.effort_map)
    temp_val = parse_temperature(args.temperature)
    use_rf = not args.no_response_format
    sha12 = LOADED_EVALUATOR_SHA256[:12]
    cmp_root = Path(args.cmp_root)
    judge_root = cmp_root / sha12 / _safe(args.judge_tag)
    bind_output_root(judge_root, identity)  # a judge tag holds one transport's verdicts only
    judge_root.mkdir(parents=True, exist_ok=True)

    print(
        f"=== FIXED-EVIDENCE RE-JUDGE ===\n"
        f"  judge_tag       : {args.judge_tag}\n"
        f"  evaluator_sha256: {LOADED_EVALUATOR_SHA256}\n"
        f"  manifest_sha256 : {live_manifest_sha}\n"
        f"  channels        : {[(c[0], c[3], c[4]) for c in channels]}\n"
        f"  effort_map      : {args.effort_map} -> {emap} | temperature={temp_val} | response_format={use_rf}\n"
        f"  output_root     : {judge_root}\n"
        f"  models          : {models} | task_filter={sorted(task_filter) if task_filter else 'ALL'}",
        flush=True,
    )

    work_units: list[tuple[str, str]] = []
    evidence_by_mt: dict[tuple[str, str], tuple[str, list[tuple[Path, dict[str, Any]]]]] = {}
    atoms_sha_by_tid: dict[str, str] = {}

    for m in models:
        minfo = lock["models"][m]
        mentries = minfo["entries"]
        for tid, info in sorted(mentries.items()):
            if task_filter and tid not in task_filter:
                continue
            # Verify per-task atoms_sha256
            if tid not in atoms_sha_by_tid:
                aids = sorted(r["atom_id"] for r in by_tid.get(tid, []))
                cur_asha = hashlib.sha256(json.dumps(aids, ensure_ascii=False).encode("utf-8")).hexdigest()
                locked_asha = str((lock.get("tasks", {}).get(tid) or {}).get("atoms_sha256") or "")
                if locked_asha and cur_asha != locked_asha:
                    raise SystemExit(f"Atoms SHA256 drift for {tid}: lock={locked_asha} vs manifest={cur_asha}")
                atoms_sha_by_tid[tid] = cur_asha
            # Verify source_sha256
            hp = Path(info["entry_html"])
            if not hp.is_file():
                raise SystemExit(f"Missing locked entry HTML for {m}/{tid}: {hp}")
            cur_sha = _file_sha256(hp)
            if cur_sha != info["source_sha256"]:
                raise SystemExit(f"Source SHA256 drift for {m}/{tid}: lock={info['source_sha256']} vs disk={cur_sha}")
            verify_locked_source(info)
            # Verify frozen Stage 1 evidence_sha256
            ev_sha, ev_packs = load_locked_evidence_packs(
                info, minfo["stage1_evidence_roots"], m, tid,
                allow_evidence_drift=args.allow_evidence_drift,
            )
            if not args.force or args.stage2_only:
                verify_cached_rejudge(judge_root, m, tid, cur_sha, ev_sha,
                                      atoms_sha_by_tid[tid], args.judge_effort)
            evidence_by_mt[(m, tid)] = (ev_sha, ev_packs)
            work_units.append((m, tid))

    if not work_units:
        raise SystemExit("No matching (model, task) units to re-judge.")
    print(
        f"[LOCK VERIFIED] {len(work_units)} (model, task) units passed manifest_sha256, atoms_sha256, "
        "source_sha256, evidence_sha256 & evaluator_sha256 checks.",
        flush=True,
    )

    run_stats: dict[str, Any] = {
        "judge_tag": args.judge_tag,
        "evaluator_sha256": LOADED_EVALUATOR_SHA256,
        "manifest_sha256": live_manifest_sha,
        "stage1": {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "wall_seconds": 0.0},
        "stage2": {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "wall_seconds": 0.0},
    }
    s1_tot: Counter[str] = Counter()
    s2_tot: Counter[str] = Counter()

    if not args.stage2_only:
        t0 = time.monotonic()
        q1: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        for u in work_units:
            q1.put_nowait(u)
        done_s1 = 0

        async def _s1_worker(ch_cfg: tuple[str, str, str, str, int, float]) -> None:
            nonlocal done_s1
            cname = ch_cfg[0]
            call_llm = make_channel_caller(ch_cfg, args=args, effort_map=emap, temperature=temp_val,
                                           use_response_format=use_rf, record_root=judge_root)

            async def _slot() -> None:
                nonlocal done_s1
                while True:
                    try:
                        m, tid = q1.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        minfo = lock["models"][m]
                        ev_sha, ev_packs = evidence_by_mt[(m, tid)]
                        summ = await rejudge_stage1_task(
                            m, tid, by_tid[tid], ev_packs,
                            minfo["entries"][tid]["source_sha256"],
                            ev_sha,
                            judge_root / m / "stage1_rejudge",
                            call_llm, judge_effort=args.judge_effort, force=args.force,
                        )
                        for k, v in (summ.get("status_counts") or {}).items():
                            s1_tot[k] += int(v)
                        done_s1 += 1
                        print(
                            f"[S1-REJUDGE {cname}] {done_s1}/{len(work_units)} {m}/{tid} -> {summ.get('status_counts')} "
                            f"(sc={summ.get('scenarios')}, {summ.get('wall_seconds')}s)",
                            flush=True,
                        )
                    except Exception as exc:
                        done_s1 += 1
                        s1_tot["EXC"] += 1
                        print(f"[S1-REJUDGE {cname}] ERR {m}/{tid}: {type(exc).__name__}: {exc}", flush=True)
                    finally:
                        q1.task_done()

            await asyncio.gather(*(_slot() for _ in range(max(1, args.task_conc))))
            _merge_stats(run_stats["stage1"], call_llm._stats)  # type: ignore[attr-defined]

        await asyncio.gather(*(_s1_worker(cfg) for cfg in channels))
        print(f"[S1-REJUDGE COMPLETE] wall={time.monotonic()-t0:.1f}s counts={dict(s1_tot)}", flush=True)

    if not args.stage1_only:
        t0 = time.monotonic()
        all_batches: list[tuple[str, str, list[dict[str, Any]]]] = []
        skipped_s1 = 0
        skipped_s2 = 0
        for m, tid in work_units:
            ev_sha, _ = evidence_by_mt[(m, tid)]
            s1_dir = judge_root / m / "stage1_rejudge" / _safe(m) / _safe(tid) / "atoms"
            s2_dir = judge_root / m / "stage2_rejudge"
            s1_decided = set()
            if s1_dir.is_dir():
                for rf in s1_dir.rglob("result.json"):
                    try:
                        d = json.loads(rf.read_text(encoding="utf-8"))
                        if d.get("status") in {"PASS", "FAIL"}:
                            s1_decided.add(d.get("atom_id"))
                    except Exception:
                        pass
            pending_atoms = []
            for it in by_tid[tid]:
                aid = it["atom_id"]
                if aid in s1_decided:
                    skipped_s1 += 1
                    continue
                rf2 = s2_dir / m / tid / _safe(aid) / "result.json"
                if not args.force and is_valid_s2_result(rf2, expected_evidence_sha256=ev_sha):
                    skipped_s2 += 1
                    continue
                if rf2.is_file():
                    rf2.unlink(missing_ok=True)
                pending_atoms.append(it)
            by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for it in pending_atoms:
                by_p[str(it.get("parent_id") or "")].append(it)
            cur: list[dict[str, Any]] = []
            for pid in sorted(by_p):
                for i in range(0, len(by_p[pid]), args.batch_size):
                    chunk = by_p[pid][i : i + args.batch_size]
                    if cur and len(cur) + len(chunk) > args.batch_size:
                        all_batches.append((m, tid, cur))
                        cur = []
                    cur.extend(chunk)
            if cur:
                all_batches.append((m, tid, cur))

        print(
            f"[S2-REJUDGE] pending_atoms={sum(len(b) for _, _, b in all_batches)} across {len(all_batches)} batches "
            f"| skipped_s1_decided={skipped_s1} skipped_s2_existing={skipped_s2}",
            flush=True,
        )
        if all_batches:
            q2: asyncio.Queue[tuple[str, str, list[dict[str, Any]]]] = asyncio.Queue()
            for item in all_batches:
                q2.put_nowait(item)
            done_b = 0

            async def _s2_worker(ch_cfg: tuple[str, str, str, str, int, float]) -> None:
                nonlocal done_b
                cname = ch_cfg[0]
                call_llm = make_channel_caller(ch_cfg, args=args, effort_map=emap, temperature=temp_val,
                                               use_response_format=use_rf, record_root=judge_root)

                async def _slot() -> None:
                    nonlocal done_b
                    while True:
                        try:
                            m, tid, batch = q2.get_nowait()
                        except asyncio.QueueEmpty:
                            return
                        try:
                            minfo = lock["models"][m]
                            ev_sha, _ = evidence_by_mt[(m, tid)]
                            hp = Path(minfo["entries"][tid]["entry_html"])
                            ra_roots = [Path(r) for r in minfo["stage1_evidence_roots"]]
                            expected_dirs = {shots.parent.resolve() for shots, _ in evidence_by_mt[(m, tid)][1]}
                            actual_dirs = {pack.parent.resolve() for root in ra_roots
                                           for base in (root / m / tid, root / _safe(m) / _safe(tid))
                                           for pack in (base / "scenarios").glob("*/evidence_pack.json")}
                            if actual_dirs != expected_dirs:
                                raise ValueError(f"Stage 2 evidence set differs from lock for {m}/{tid}")
                            live_ev, _ = load_locked_evidence_packs(minfo["entries"][tid], minfo["stage1_evidence_roots"], m, tid)
                            if live_ev != ev_sha or _file_sha256(hp) != minfo["entries"][tid]["source_sha256"]:
                                raise ValueError(f"Stage 2 evidence/source drift for {m}/{tid}")
                            verify_locked_source(minfo["entries"][tid])
                            s2_dir = judge_root / m / "stage2_rejudge"
                            res = await s2v31.judge_smart_batch(
                                m, tid, batch, hp, ra_roots, s2_dir, call_llm,
                                judge_effort=args.judge_effort,
                                max_source_chars=args.max_source_chars,
                                tag_label=f"rejudge_{args.judge_tag}",
                            )
                            # Stamp evidence_sha256 & atoms_sha256 into written S2 provenance
                            for it in batch:
                                rf2 = s2_dir / m / tid / _safe(it["atom_id"]) / "result.json"
                                if rf2.is_file():
                                    try:
                                        rec = json.loads(rf2.read_text(encoding="utf-8"))
                                        prov = rec.setdefault("provenance", {})
                                        prov["evidence_sha256"] = ev_sha
                                        prov["atoms_sha256"] = atoms_sha_by_tid[tid]
                                        _atomic_write_json(rf2, rec)
                                    except Exception:
                                        pass
                            for st in res.values():
                                s2_tot[st] += 1
                            done_b += 1
                            if done_b % 10 == 0 or done_b == len(all_batches):
                                print(
                                    f"[S2-REJUDGE {cname}] batch {done_b}/{len(all_batches)} ({m}/{tid}, {len(batch)}a) "
                                    f"| totals={dict(s2_tot)} | elapsed={time.monotonic()-t0:.0f}s",
                                    flush=True,
                                )
                        except Exception as exc:
                            done_b += 1
                            s2_tot["EXC"] += len(batch)
                            print(f"[S2-REJUDGE {cname}] ERR {m}/{tid}: {type(exc).__name__}: {exc}", flush=True)
                        finally:
                            q2.task_done()

                await asyncio.gather(*(_slot() for _ in range(max(1, args.batch_conc))))
                _merge_stats(run_stats["stage2"], call_llm._stats)  # type: ignore[attr-defined]

            await asyncio.gather(*(_s2_worker(cfg) for cfg in channels))
            print(f"[S2-REJUDGE COMPLETE] wall={time.monotonic()-t0:.1f}s counts={dict(s2_tot)}", flush=True)

    _atomic_write_json(judge_root / "run_metrics.json", run_stats)

    if args.smoke:
        m0, t0_id = work_units[0]
        ev_sha, ev_packs = evidence_by_mt[(m0, t0_id)]
        tot_shots = sum(len(pk.get("shots") or []) for _, pk in ev_packs)
        g1_ok = (run_stats["stage1"]["calls"] + run_stats["stage2"]["calls"]) > 0
        image_calls = run_stats["stage1"].get("image_calls", 0) + run_stats["stage2"].get("image_calls", 0)
        # Screenshots in the packs are not enough: they must reach the judge (dead paths send none).
        g2_ok = tot_shots > 0 and image_calls > 0 and run_stats["stage1"]["errors"] == 0
        g3_ok = run_stats["stage2"]["errors"] == 0
        print(
            f"\n=== SMOKE 3-GATE REPORT ({m0}/{t0_id}, shots={tot_shots}, ev_sha={ev_sha[:12]}) ===\n"
            f"  Gate 1 (JSON / effort / params) : {'PASS' if g1_ok else 'FAIL'} "
            f"(calls={run_stats['stage1']['calls'] + run_stats['stage2']['calls']})\n"
            f"  Gate 2 (Multimodal image_url)   : {'PASS' if g2_ok else 'CHECK'} "
            f"(image_calls={image_calls}, s1_errors={run_stats['stage1']['errors']}, s1_counts={dict(s1_tot)})\n"
            f"  Gate 3 (520KB Stage 2 window)   : {'PASS' if g3_ok else 'FAIL'} "
            f"(s2_errors={run_stats['stage2']['errors']}, s2_counts={dict(s2_tot)})\n"
            f"  Usage  : prompt={run_stats['stage1']['prompt_tokens'] + run_stats['stage2']['prompt_tokens']} "
            f"completion={run_stats['stage1']['completion_tokens'] + run_stats['stage2']['completion_tokens']} "
            f"reasoning={run_stats['stage1']['reasoning_tokens'] + run_stats['stage2']['reasoning_tokens']}",
            flush=True,
        )
        if not (g1_ok and g2_ok and g3_ok):
            return 1
    return int(any(counts["EXC"] or counts["ERROR_RETRY"] for counts in (s1_tot, s2_tot)))


def _load_stage_records(root_dir: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], set[str], set[str], dict[str, set[str]], int]:
    recs: dict[tuple[str, str], dict[str, Any]] = {}
    shas: set[str] = set()
    judges: set[str] = set()
    ev_by_tid: dict[str, set[str]] = defaultdict(set)
    judge_errs = 0
    if not root_dir.is_dir():
        return recs, shas, judges, ev_by_tid, judge_errs
    for rf in root_dir.rglob("result.json"):
        try:
            d = json.loads(rf.read_text(encoding="utf-8"))
        except Exception:
            continue
        aid, st = d.get("atom_id"), d.get("status")
        tid = str(d.get("task_id") or "")
        pr = d.get("provenance") or {}
        if pr.get("evaluator_sha256"):
            shas.add(str(pr["evaluator_sha256"])[:12])
        if pr.get("judge_model"):
            judges.add(str(pr["judge_model"]))
        if pr.get("evidence_sha256") and tid:
            ev_by_tid[tid].add(str(pr["evidence_sha256"])[:12])
        if _has_slot_judge_error(d):
            judge_errs += 1
        if aid and st and tid:
            k = (tid, aid)
            if k in recs:
                raise ValueError(f"Duplicate judgment at {rf}")
            recs[k] = d
    return recs, shas, judges, ev_by_tid, judge_errs


def _load_rejudge_bundle(judge_dir: Path, model: str) -> dict[str, Any]:
    s1_recs, s1_shas, s1_jm, s1_ev, s1_err = _load_stage_records(judge_dir / model / "stage1_rejudge")
    s2_recs, s2_shas, s2_jm, s2_ev, s2_err = _load_stage_records(judge_dir / model / "stage2_rejudge")
    merged: dict[tuple[str, str], dict[str, Any]] = dict(s2_recs)
    for aid, rec in s1_recs.items():
        if rec.get("status") in {"PASS", "FAIL"} or aid not in merged:
            merged[aid] = rec
    ev_merged: dict[str, set[str]] = defaultdict(set)
    for d in (s1_ev, s2_ev):
        for tid, s in d.items():
            ev_merged[tid].update(s)
    return {
        "s1": s1_recs,
        "s2": s2_recs,
        "merged": merged,
        "shas": s1_shas | s2_shas,
        "judges": s1_jm | s2_jm,
        "ev_by_tid": dict(ev_merged),
        "judge_errors": s1_err + s2_err,
    }


def _avg_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def compute_spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    rx, ry = _avg_ranks(xs), _avg_ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return (num / den) if den > 1e-12 else None


def compute_kendall_tau(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    den = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return ((concordant - discordant) / den) if den > 1e-12 else None


def _stage_agreement_str(recs_a: dict[tuple[str, str], dict[str, Any]], recs_b: dict[tuple[str, str], dict[str, Any]], valid_aids: set[tuple[str, str]]) -> str:
    common = sorted(set(recs_a) & set(recs_b) & valid_aids)
    if not common:
        return "N=0"
    agree = sum(1 for a in common if recs_a[a].get("status") == recs_b[a].get("status"))
    both_dec = sum(
        1 for a in common if recs_a[a].get("status") in {"PASS", "FAIL"} and recs_b[a].get("status") in {"PASS", "FAIL"}
    )
    flips = sum(
        1
        for a in common
        if {recs_a[a].get("status"), recs_b[a].get("status")} == {"PASS", "FAIL"}
    )
    return f"N={len(common)} agree={agree/len(common)*100:.1f}% flips={flips}/{both_dec}"


def run_compare(args: argparse.Namespace) -> int:
    lock = json.loads(Path(args.lock_file).read_text(encoding="utf-8"))
    if lock.get("manifest_sha256") and _file_sha256(Path(lock["manifest_path"])) != lock["manifest_sha256"]:
        raise ValueError("Manifest differs from the evidence lock")
    rows = json.loads(Path(lock["manifest_path"]).read_text(encoding="utf-8"))
    use_irt = all("frozen_irt_beta" in r and "frozen_scheme_weight" in r for r in rows)
    reg = float(rows[0].get("irt_calibration_reg", 0.50)) if rows else 0.50
    row_by_aid = {(r["task_id"], r["atom_id"]): r for r in rows}
    if len(row_by_aid) != len(rows):
        raise ValueError("Duplicate task/atom in manifest")
    valid_aids = set(row_by_aid)
    sha12 = (args.evaluator_sha12 or LOADED_EVALUATOR_SHA256[:12]).strip()
    cmp_root = Path(args.cmp_root)
    j_a, j_b = args.compare
    dir_a = cmp_root / sha12 / _safe(j_a)
    dir_b = cmp_root / sha12 / _safe(j_b)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    print(f"=== CROSS-JUDGE ALIGNMENT REPORT (sha12={sha12}) ===")
    print(f"  Judge A: {j_a} ({dir_a})")
    print(f"  Judge B: {j_b} ({dir_b})")

    tot_cm: Counter[tuple[str, str]] = Counter()
    by_bucket_a: Counter[str] = Counter()
    by_bucket_b: Counter[str] = Counter()
    by_bucket_tot: Counter[str] = Counter()
    disagreements: list[dict[str, Any]] = []
    scores_a_vec: list[float] = []
    scores_b_vec: list[float] = []
    ev_mismatches: list[str] = []
    total_jerr_a = total_jerr_b = 0

    for m in models:
        ba = _load_rejudge_bundle(dir_a, m)
        bb = _load_rejudge_bundle(dir_b, m)
        total_jerr_a += ba["judge_errors"]
        total_jerr_b += bb["judge_errors"]

        # Verify evidence_sha256 alignment per task
        for tid in sorted(set(ba["ev_by_tid"]) & set(bb["ev_by_tid"])):  # type: ignore[arg-type]
            if ba["ev_by_tid"][tid] != bb["ev_by_tid"][tid]:
                ev_mismatches.append(f"{m}/{tid}: A={sorted(ba['ev_by_tid'][tid])} vs B={sorted(bb['ev_by_tid'][tid])}")

        ma, mb = ba["merged"], bb["merged"]
        common = sorted(set(ma) & set(mb) & valid_aids)
        if not common:
            print(f"\n[{m}] No overlapping atoms found between {j_a} and {j_b}.")
            continue
        cm = Counter((ma[a]["status"], mb[a]["status"]) for a in common)
        tot_cm.update(cm)
        for a in common:
            bkt = row_by_aid[a].get("bucket", "unknown")
            by_bucket_tot[bkt] += 1
            sa_st, sb_st = ma[a]["status"], mb[a]["status"]
            if sa_st in {"PASS", "FAIL"}:
                by_bucket_a[bkt] += 1
            if sb_st in {"PASS", "FAIL"}:
                by_bucket_b[bkt] += 1
            if {sa_st, sb_st} == {"PASS", "FAIL"}:
                disagreements.append(
                    {
                        "model": m,
                        "task_id": row_by_aid[a]["task_id"],
                        "atom_id": row_by_aid[a]["atom_id"],
                        "bucket": bkt,
                        "verdict_a": sa_st,
                        "verdict_b": sb_st,
                        "reasoning_a": str(ma[a].get("reasoning") or ""),
                        "reasoning_b": str(mb[a].get("reasoning") or ""),
                        "attached_shots_a": (ma[a].get("provenance") or {}).get("attached_shots") or [],
                        "attached_shots_b": (mb[a].get("provenance") or {}).get("attached_shots") or [],
                    }
                )

        agree = sum(v for (x, y), v in cm.items() if x == y)
        both_dec = cm[("PASS", "PASS")] + cm[("FAIL", "FAIL")] + cm[("PASS", "FAIL")] + cm[("FAIL", "PASS")]
        flips = cm[("PASS", "FAIL")] + cm[("FAIL", "PASS")]
        flip_rate = (flips / both_dec * 100.0) if both_dec else 0.0
        sub_rows = [row_by_aid[a] for a in common]
        if use_irt:
            sa = score_from_frozen(sub_rows, [ma[a]["status"] for a in common], reg=reg)
            sb = score_from_frozen(sub_rows, [mb[a]["status"] for a in common], reg=reg)
            scores_a_vec.append(sa["irt_dw2_pct"])
            scores_b_vec.append(sb["irt_dw2_pct"])

        s1_str = _stage_agreement_str(ba["s1"], bb["s1"], valid_aids)
        s2_str = _stage_agreement_str(ba["s2"], bb["s2"], valid_aids)
        print(
            f"\n[{m}] N={len(common)} | shaA={sorted(ba['shas'])} shaB={sorted(bb['shas'])} | "
            f"jmA={sorted(ba['judges'])} jmB={sorted(bb['judges'])}"
        )
        print(
            f"  Merged : Agree={agree}/{len(common)} ({agree/len(common)*100:.1f}%) | "
            f"BothDecided={both_dec} | PASS<->FAIL flips={flips} ({flip_rate:.1f}%)"
        )
        print(f"  Stage1 : {s1_str} | Stage2 : {s2_str}")
        if use_irt:
            print(
                f"  {j_a}: IRT-DW2={sa['irt_dw2_pct']:.2f}% (Dec={sa['decided_pct']:.1f}%, theta={sa['theta']:+.3f}) | "
                f"{j_b}: IRT-DW2={sb['irt_dw2_pct']:.2f}% (Dec={sb['decided_pct']:.1f}%, theta={sb['theta']:+.3f})"
            )

    if ev_mismatches:
        print(f"\n[WARNING] Evidence SHA256 mismatches detected ({len(ev_mismatches)}):")
        for mm in ev_mismatches[:10]:
            print(f"  - {mm}")

    n_all = sum(tot_cm.values())
    if n_all:
        labels = ["PASS", "FAIL", "UNKNOWN"]
        po = sum(tot_cm[(l, l)] for l in labels) / n_all
        pe = sum(
            (sum(tot_cm[(l, c)] for c in labels) / n_all) * (sum(tot_cm[(r, l)] for r in labels) / n_all)
            for l in labels
        )
        kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-9 else 1.0
        both_dec = tot_cm[("PASS", "PASS")] + tot_cm[("FAIL", "FAIL")] + tot_cm[("PASS", "FAIL")] + tot_cm[("FAIL", "PASS")]
        flips = tot_cm[("PASS", "FAIL")] + tot_cm[("FAIL", "PASS")]
        pass_a = sum(tot_cm[("PASS", c)] for c in labels) / n_all * 100.0
        pass_b = sum(tot_cm[(r, "PASS")] for r in labels) / n_all * 100.0
        print(f"\n=== AGGREGATE (N={n_all}) ===")
        print(
            f"  Overall agreement={po*100:.1f}% | Cohen's kappa={kappa:.3f} | "
            f"PASS<->FAIL flip={flips}/{both_dec} ({flips/max(1,both_dec)*100:.1f}%) | "
            f"PASS bias ({j_b}-{j_a})={pass_b - pass_a:+.2f}pp"
        )
        rho = compute_spearman_rho(scores_a_vec, scores_b_vec)
        tau = compute_kendall_tau(scores_a_vec, scores_b_vec)
        if rho is not None and tau is not None:
            print(f"  Rank correlation ({len(scores_a_vec)} models): Spearman rho={rho:.3f} | Kendall tau={tau:.3f}")
        print(f"  Judge errors: {j_a}={total_jerr_a} | {j_b}={total_jerr_b}")
        print(f"  3x3 Confusion Matrix (rows={j_a}, cols={j_b}):")
        print(f"    {'':10s} {'PASS':>8s} {'FAIL':>8s} {'UNKNOWN':>8s}")
        for r in labels:
            print(f"    {r:10s} {tot_cm[(r,'PASS')]:8d} {tot_cm[(r,'FAIL')]:8d} {tot_cm[(r,'UNKNOWN')]:8d}")
        print("  Decided% by bucket:")
        for bkt, cnt in by_bucket_tot.most_common():
            print(f"    {bkt:20s} (N={cnt:3d}): {j_a}={by_bucket_a[bkt]/cnt*100:5.1f}% vs {j_b}={by_bucket_b[bkt]/cnt*100:5.1f}%")

        # Print cost/latency summary if run_metrics.json exists
        for label, droot in ((j_a, dir_a), (j_b, dir_b)):
            mf = droot / "run_metrics.json"
            if mf.is_file():
                try:
                    mdata = json.loads(mf.read_text(encoding="utf-8"))
                    s1m, s2m = mdata.get("stage1") or {}, mdata.get("stage2") or {}
                    pt = int(s1m.get("prompt_tokens", 0)) + int(s2m.get("prompt_tokens", 0))
                    ct = int(s1m.get("completion_tokens", 0)) + int(s2m.get("completion_tokens", 0))
                    wt = float(s1m.get("wall_seconds", 0.0)) + float(s2m.get("wall_seconds", 0.0))
                    print(f"  Metrics [{label}]: prompt_tokens={pt} completion_tokens={ct} api_wall_s={wt:.1f}s")
                except Exception:
                    pass

        out_dir = cmp_root / sha12 / f"compare_{_safe(j_a)}_vs_{_safe(j_b)}"
        dis_path = out_dir / "disagreements.json"
        _atomic_write_json(dis_path, disagreements)
        print(f"  Exported {len(disagreements)} PASS<->FAIL disagreements -> {dis_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock-file", required=True)
    ap.add_argument("--cmp-root", default="results/rejudge")
    ap.add_argument("--models", required=True, help="Comma-separated submitted model names")
    ap.add_argument("--tasks", default="", help="Optional comma-separated task IDs filter, e.g. T901,T902")
    ap.add_argument("--judge-tag", default="", help="Short output tag for this judge run, e.g. judge_a")
    ap.add_argument("--env-file", default="", help="Multi-channel env file (CH1_BASE_URL/CH1_API_KEY/CH1_MODEL...)")
    ap.add_argument("--channels", default="", help="Optional subset of channels, e.g. CH1,CH2,CH3")
    ap.add_argument("--transport", choices=["openai", CODEX_TRANSPORT], default="openai",
                    help="codex-cli: judge through the local Codex CLI login (with --model), no API key")
    ap.add_argument("--codex-bin", default="", help="Codex CLI binary for codex-cli channels (default: codex)")
    ap.add_argument("--codex-source", choices=["paste", "browse"], default="browse",
                    help="Stage 2 source for codex-cli judges: paste the selected files into the prompt (as the "
                         "API judges get them) or let Codex read them in a sandboxed directory")
    ap.add_argument("--codex-context", choices=["lean", "full"], default="lean",
                    help="codex-cli judges: lean = one-line judge instructions, no skills/apps/multi-agent blocks, "
                         "no tools without a workspace; full = Codex's own agent context")
    ap.add_argument("--base-url", default=os.environ.get("JUDGE_BASE_URL", "").strip())
    ap.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "").strip())
    ap.add_argument("--api-conc", type=int, default=15)
    ap.add_argument("--max-rpm", type=float, default=0.0)
    ap.add_argument("--task-conc", type=int, default=6)
    ap.add_argument("--batch-conc", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--judge-effort", default="xhigh")
    ap.add_argument("--effort-map", default="passthrough", help="passthrough | none | xhigh=high,max=high")
    ap.add_argument("--temperature", default="0.0", help="Float temperature or 'none' to omit from payload")
    ap.add_argument("--no-response-format", action="store_true", help="Omit response_format=json_object from payload")
    ap.add_argument("--max-source-chars", type=int, default=520000)
    ap.add_argument("--max-tokens-cap", type=int, default=65536)
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--stage2-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Auto-select 1 visual task and run 3-gate smoke check")
    ap.add_argument("--allow-evidence-drift", action="store_true", help="Allow Stage 1 evidence_sha256 drift")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--compare", nargs=2, metavar=("JUDGE_A", "JUDGE_B"), help="Compare two judge tags")
    ap.add_argument("--evaluator-sha12", default="", help="Optional sha12 override for --compare")
    args = ap.parse_args()

    if args.compare:
        return run_compare(args)
    if not args.judge_tag:
        raise SystemExit("--judge-tag is required unless --compare is used.")
    return asyncio.run(run_rejudge(args))


if __name__ == "__main__":
    raise SystemExit(main())
