"""Judge a visual requirement from a screenshot taken at a scripted point.

A single frame only supports conclusions about what is visible at that
moment. Requirements involving motion need a sequence of frames.
"""
from __future__ import annotations

VISUAL_PROMPT = """You judge ONE visual requirement of a browser game from ONE screenshot.

Answer only what the requirement asks. Polarity and precondition rules:
- FIRST verify the visible game mode / screen / phase / precondition (check corner HUD labels like `MODE: CAMPAIGN` vs `MODE: OPERATION`, mission title, clock, or active state). If the requirement applies to a specific mode or precondition (e.g. "in Operation / 行动中" or "in Grand Relay" or "during 18:00-21:00") and the screenshot visibly shows a DIFFERENT mode/precondition (e.g. `MODE: CAMPAIGN` or `Valley Run`), you MUST answer "unknown" — NEVER answer "no" (FAIL) based on a wrong mode or unreached precondition!
- Answer "yes" ONLY when the required mode/precondition holds AND the requirement AS WRITTEN is CLEARLY SATISFIED by the screenshot (for a negative requirement like "no overlapping HUD text", answer "yes" when there is NO overlap, and "no" when overlap IS visible).
- Answer "no" ONLY when the screenshot clearly shows the REQUIRED mode/moment/region AND clearly VIOLATES the requirement as written.
- Answer "unknown" if the screenshot does not show the required mode, region, or moment, OR if the requirement is conditional ("when X happens, Y appears") and the screenshot does not clearly show that condition X has occurred -- absence of Y before X happens is NOT a failure. Do not guess, and do not infer motion or behaviour that a single frame cannot show.

Requirement (verbatim from the rubric): {check}
Context (the parent rubric it belongs to): {parent_text}
What the evidence must show: {expect}

Reply with JSON only:
{{"answer": "yes" | "no" | "unknown",
 "what_is_visible": "one sentence describing only what is on screen",
 "missing": "what would be needed to decide (empty when answer is yes/no)",
 "confidence": "high" | "medium" | "low"}}"""

VISUAL_SEQUENCE_PROMPT = """You judge ONE visual requirement of a browser game from a CHRONOLOGICAL SEQUENCE of {count} screenshots (ordered earliest to latest).

Answer only what the requirement asks based on what actually happens across these frames. Polarity and precondition rules:
- FIRST verify the visible game mode / mission / precondition in HUD labels. If the frames clearly show a DIFFERENT mode/mission than what the requirement specifies (e.g. Campaign instead of Operation, or Valley Run instead of Grand Relay), you MUST answer "unknown" — NEVER answer "no" (FAIL) from a wrong mode!
- Answer "yes" ONLY when the required mode/precondition holds AND the requirement AS WRITTEN is CLEARLY SATISFIED across these frames (for a negative requirement like "no clipping", answer "yes" when no clipping occurs and "no" when clipping IS visible).
- Answer "no" ONLY when the sequence clearly covers the REQUIRED mode/trigger/moment AND clearly VIOLATES the requirement.
- Answer "unknown" if the sequence does not cover the required mode, moment, trigger, action, motion, or outcome -- absence of an effect when the trigger never clearly happened is NOT a failure. Do not guess or invent events not visible in the sequence.

Requirement (verbatim from the rubric): {check}
Context (the parent rubric it belongs to): {parent_text}
What the evidence must show: {expect}

Reply with JSON only:
{{"answer": "yes" | "no" | "unknown",
 "what_is_visible": "one sentence describing what is visible across the chronological frames",
 "missing": "what would be needed to decide (empty when answer is yes/no)",
 "confidence": "high" | "medium" | "low"}}"""


VISUAL_PRESENCE_PROMPT = """You answer ONE visual presence question about ONE screenshot of a browser game.

Answer strictly whether the described element or condition IS VISIBLE in the screenshot (do NOT invert polarity yourself):
- Answer "yes" ONLY when the described element/condition IS CLEARLY VISIBLE in the screenshot.
- Answer "no" ONLY when the screenshot clearly shows the required region/moment AND the described element/condition is CLEARLY NOT visible.
- Answer "unknown" if the screenshot does not show the required region or the required moment, OR if a precondition has not occurred. Do not guess, and do not infer motion or behaviour that a single frame cannot show.

Element/condition to check for presence: {check}
Context (the parent rubric it belongs to): {parent_text}
What the evidence must show: {expect}

Reply with JSON only:
{{"answer": "yes" | "no" | "unknown",
 "what_is_visible": "one sentence describing only what is on screen",
 "missing": "what would be needed to decide (empty when answer is yes/no)",
 "confidence": "high" | "medium" | "low"}}"""

VISUAL_SEQUENCE_PRESENCE_PROMPT = """You answer ONE visual presence question from a CHRONOLOGICAL SEQUENCE of {count} screenshots (ordered earliest to latest).

Answer strictly whether the described element or condition OCCURS / IS VISIBLE across these frames (do NOT invert polarity yourself):
- Answer "yes" ONLY when the described element/condition CLEARLY OCCURS in these frames.
- Answer "no" ONLY when the sequence clearly covers the required trigger/moment AND the described element/condition CLEARLY DOES NOT occur.
- Answer "unknown" if the sequence does not cover the required moment, trigger, action, motion, or outcome. Do not guess or invent events not visible in the sequence.

Element/condition to check for presence: {check}
Context (the parent rubric it belongs to): {parent_text}
What the evidence must show: {expect}

Reply with JSON only:
{{"answer": "yes" | "no" | "unknown",
 "what_is_visible": "one sentence describing what is visible across the chronological frames",
 "missing": "what would be needed to decide (empty when answer is yes/no)",
 "confidence": "high" | "medium" | "low"}}"""


def visual_prompt(*, check: str, parent_text: str = "", expect: str = "", image_count: int = 1,
                  atom_says_present: bool = True, action_log: str = "") -> str:
    if not atom_says_present:
        template = VISUAL_SEQUENCE_PRESENCE_PROMPT if image_count > 1 else VISUAL_PRESENCE_PROMPT
    else:
        template = VISUAL_SEQUENCE_PROMPT if image_count > 1 else VISUAL_PROMPT
    base = template.format(
        count=image_count,
        check=check,
        parent_text=(parent_text or "")[:800],
        expect=(expect or "")[:400],
    )
    if action_log:
        base += (
            "\n\nHost-recorded input/clock/state timeline (verified by browser harness, NOT model opinion — "
            "note that clicking a button does NOT prove the target mode was entered unless the visible HUD or "
            "host-recorded state confirms it):\n"
            + action_log[:1000]
        )
    return base


def _norm_confidence(value) -> str | None:
    if value is None:
        return None
    norm = str(value).strip().lower()
    return norm if norm in {"high", "medium", "low"} else None


def verdict_from_answer(answer: dict, *, atom_says_present: bool = True) -> dict:
    """Map a yes/no/unknown answer onto the atom's PASS/FAIL/UNKNOWN vocabulary.

    ``atom_says_present`` is the polarity of the query:
      * ``True`` (default): requirement-as-written query (``VISUAL_PROMPT``) where ``yes`` means
        the requirement holds (PASS) and ``no`` means it is violated (FAIL).
      * ``False``: presence query (``VISUAL_PRESENCE_PROMPT``) for a forbidden condition, where
        ``yes`` means the forbidden condition IS visible (FAIL) and ``no`` means absent (PASS).
    """
    value = (answer or {}).get("answer")
    if isinstance(value, str):
        value = value.strip().lower()
    confidence = _norm_confidence((answer or {}).get("confidence"))
    if value not in {"yes", "no", "unknown"}:
        return {"status": "UNKNOWN", "unknown_reason": "invalid_visual_answer",
                "reasoning": f"vision model did not answer yes/no/unknown: {value!r}"}
    if value == "unknown":
        return {"status": "UNKNOWN", "unknown_reason": "insufficient_visual_evidence",
                "reasoning": (answer.get("missing") or "the screenshot does not show the required state")[:400]}
    satisfied = (value == "yes") == atom_says_present
    # Low confidence on a decisive answer is kept, but flagged so aggregation can weight it.
    return {"status": "PASS" if satisfied else "FAIL",
            "reasoning": f"vision: {value} (confidence {confidence}); visible: "
                         f"{(answer.get('what_is_visible') or '')[:300]}",
            "visual_confidence": confidence}


async def dual_judge_visual(*, model_call, harness_id: str, timeout: int, images: list[str],
                            check: str, parent_text: str = "", expect: str = "",
                            atom_says_present: bool = True, repeats: int = 2,
                            arbitration_repeats: int = 0, action_log: str = "") -> dict:
    """Run ``repeats`` independent VLM judgments concurrently over the same frozen screenshot(s).

    Every call sees the exact same prompt and frozen PNGs with no prior verdict or agent opinion.
    A decisive PASS/FAIL is published only when ALL independent slots agree on that exact status
    and at least one slot is not ``low`` confidence; any disagreement, error, or UNKNOWN
    downgrades to UNKNOWN (``repeat_disagreement`` on split).

    When ``repeats == 2`` and ``arbitration_repeats >= 1`` and the first two slots produce a clean
    decisive split (one PASS vs one FAIL, with no UNKNOWN or VLM error), a single independent
    tie-break slot runs over the same frozen screenshot(s). A 2/3 majority is accepted only when
    neither winning slot has ``low`` confidence and at least one winning slot has ``high``
    confidence; otherwise the verdict remains UNKNOWN (``repeat_disagreement``).
    """
    import asyncio
    from app.services.lean_assertion import parse_model_json

    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if arbitration_repeats < 0:
        raise ValueError("arbitration_repeats must be >= 0")
    if not images:
        return {"status": "UNKNOWN", "unknown_reason": "capture_failed",
                "reasoning": "no frozen screenshot supplied for independent visual judgment",
                "slots": [], "agreed": False}
    frozen_images = list(images)[:6]
    prompt = visual_prompt(check=check, parent_text=parent_text, expect=expect,
                           image_count=len(frozen_images), atom_says_present=atom_says_present,
                           action_log=action_log)

    async def _run_slot(slot_index: int) -> dict:
        try:
            reply = await model_call(
                {"messages": [{"role": "user", "content": prompt}]},
                harness_id, timeout, images=frozen_images)
            parsed = reply if isinstance(reply, dict) else parse_model_json(reply, "visual dual judge")
            verdict = verdict_from_answer(parsed, atom_says_present=atom_says_present)
            return {"slot": slot_index, "status": verdict["status"],
                    "unknown_reason": verdict.get("unknown_reason"),
                    "reasoning": verdict.get("reasoning", "")[:400],
                    "answer": parsed.get("answer") if isinstance(parsed, dict) else None,
                    "confidence": verdict.get("visual_confidence")}
        except Exception as error:  # noqa: BLE001 - fail closed when any slot cannot run
            return {"slot": slot_index, "status": "UNKNOWN",
                    "unknown_reason": "vlm_error",
                    "reasoning": f"{type(error).__name__}: {error}"[:300]}

    slots = list(await asyncio.gather(*(_run_slot(i) for i in range(1, repeats + 1))))
    statuses = [slot["status"] for slot in slots]
    if len(slots) == repeats and len(set(statuses)) == 1 and statuses[0] in {"PASS", "FAIL"}:
        confs = [_norm_confidence(slot.get("confidence")) for slot in slots]
        if all(c == "low" for c in confs):
            return {"status": "UNKNOWN", "unknown_reason": "low_visual_confidence",
                    "reasoning": f"all independent visual slots reported low confidence for {statuses[0]}",
                    "slots": slots, "agreed": False, "arbitrated": False}
        return {"status": statuses[0], "unknown_reason": None,
                "reasoning": slots[0]["reasoning"],
                "slots": slots, "agreed": True, "arbitrated": False}
    # Allow a third vote on a split only when neither slot had a transport or parse error.
    has_vlm_error = any(s.get("unknown_reason") in {"vlm_error", "invalid_visual_answer"} for s in slots)
    decisive_set = {s for s in statuses if s in {"PASS", "FAIL"}}
    can_arbitrate = (
        repeats == 2
        and arbitration_repeats >= 1
        and not has_vlm_error
        and (set(statuses) == {"PASS", "FAIL"} or (len(decisive_set) == 1 and "UNKNOWN" in statuses))
    )
    if can_arbitrate:
        had_unknown_primary = "UNKNOWN" in statuses
        tie_slot = await _run_slot(3)
        slots.append(tie_slot)
        if tie_slot["status"] in {"PASS", "FAIL"}:
            winner = tie_slot["status"]
            winners = [s for s in slots if s["status"] == winner]
            confidences = [_norm_confidence(s.get("confidence")) for s in winners]
            valid_confs = all(c in {"high", "medium"} for c in confidences)
            # When one primary slot explicitly refused with UNKNOWN, overriding it requires
            # BOTH winning slots to be "high" confidence (never 1 high + 1 medium/None).
            conf_ok = (all(c == "high" for c in confidences) if had_unknown_primary
                       else (valid_confs and any(c == "high" for c in confidences)))
            if len(winners) >= 2 and conf_ok:
                best = next((s for s in winners if _norm_confidence(s.get("confidence")) == "high"), winners[0])
                return {"status": winner, "unknown_reason": None,
                        "reasoning": best["reasoning"],
                        "slots": slots, "agreed": True, "arbitrated": True}
        return {"status": "UNKNOWN", "unknown_reason": "repeat_disagreement",
                "reasoning": f"independent visual judgments disagreed after arbitration: {[s['status'] for s in slots]}",
                "slots": slots, "agreed": False, "arbitrated": True}
    decisive = {s for s in statuses if s in {"PASS", "FAIL"}}
    if len(decisive) > 1 or (decisive and "UNKNOWN" in statuses):
        return {"status": "UNKNOWN", "unknown_reason": "repeat_disagreement",
                "reasoning": f"independent visual judgments disagreed: {statuses}",
                "slots": slots, "agreed": False, "arbitrated": False}
    first_reason = next((s.get("unknown_reason") for s in slots if s.get("unknown_reason")), None)
    return {"status": "UNKNOWN", "unknown_reason": first_reason or "insufficient_visual_evidence",
            "reasoning": slots[0]["reasoning"] if slots else "no visual judgment produced",
            "slots": slots, "agreed": False, "arbitrated": False}


BATCH_VISUAL_PROMPT = """You independently judge MULTIPLE visual/hybrid requirements of a 3D browser game from a CHRONOLOGICAL SEQUENCE of {count} frozen screenshot(s) (ordered earliest to latest) AND the host-recorded action/state timeline below.

For EACH item in `ITEMS`, judge ONLY from what is visibly shown in the screenshots and objectively recorded in the host timeline:
- FIRST verify whether the required mode / phase / precondition holds (check corner HUD labels, mission title, clock, or host-recorded state). If the screenshots clearly show a DIFFERENT mode/screen (e.g. DUEL instead of MASTER DUEL, Campaign instead of Operation, Day instead of Night) or the precondition was NEVER reached, you MUST set `"precondition_verified": false` and `"answer": "unknown"` — NEVER answer "no" (FAIL) for a wrong mode or unreached precondition!
- POLARITY RULE FOR NEGATIVE/ABSENCE REQUIREMENTS: If the requirement says something must NOT exist / was REMOVED / has NO clutter or overlap (e.g. "训练场已移除/不再存在", "no overlapping text"), answer `"yes"` when the forbidden element is ABSENT (requirement satisfied!), and `"no"` ONLY when the forbidden element IS visibly present. Never invert polarity by answering "no" just because you don't see the removed element!
- Answer "yes" ONLY when the required precondition holds AND the requirement as written is CLEARLY SATISFIED.
- Answer "no" ONLY when the screenshots clearly cover the REQUIRED mode/moment/region AND clearly VIOLATE the requirement as written.
- Answer "unknown" if the screenshots do not show the required state, moment, or region, or if a dynamic/motion check cannot be verified from these frames.

Parent rubric context:
{parent_text}

Host-recorded input/clock/state timeline (verified by browser harness, NOT model opinion — clicking a button does NOT prove a mode was entered unless HUD or host state confirms it):
{action_log}

ITEMS TO JUDGE:
{items_block}

Reply with ONE JSON object ONLY in this exact schema:
{{
  "results": {{
    "<atom_id>": {{
      "precondition_verified": true | false,
      "answer": "yes" | "no" | "unknown",
      "what_is_visible": "one concise sentence describing only what is on screen",
      "missing": "what would be needed if unknown (empty string when yes/no)",
      "confidence": "high" | "medium" | "low"
    }}
  }}
}}"""


def order_screenshots_chronologically(entries: list[dict], candidate_paths: list[str], *, limit: int = 6) -> list[str]:
    """Order screenshot paths strictly by their earliest ledger index so sequence judges
    always observe frames from earliest to latest (never reversed by citation order)."""
    order_map: dict[str, int] = {}
    for idx, entry in enumerate(entries or []):
        if not isinstance(entry, dict) or entry.get("kind") != "screenshot":
            continue
        payload = entry.get("payload")
        sp = payload.get("path") if isinstance(payload, dict) else (payload if isinstance(payload, str) else None)
        if sp and sp not in order_map:
            order_map[sp] = idx
    deduped: list[str] = []
    for sp in candidate_paths or []:
        if sp and sp not in deduped:
            deduped.append(sp)
    deduped.sort(key=lambda sp: order_map.get(sp, 10**9))
    return deduped[-max(1, int(limit)):]


async def dual_judge_visual_batch(
    *,
    model_call,
    harness_id: str,
    timeout: int,
    images: list[str],
    items: list[dict],
    parent_text: str = "",
    action_log: str = "",
    repeats: int = 2,
    arbitration_repeats: int = 1,
    explorer_unknown: bool = False,
) -> dict[str, dict]:
    """Run independent batched dual visual judgments over shared chronological screenshots.

    Each item in ``items`` must contain ``atom_id`` and ``check`` (and optional ``expect``, ``when``).
    Applies the same consensus, confidence, and 3rd-slot tie-break arbitration rules as
    ``dual_judge_visual``, while sending only ONE batched VLM call per independent slot.
    When ``explorer_unknown=True`` (the shared explorer could not verify every precondition),
    any ``FAIL`` verdict is downgraded fail-closed to ``UNKNOWN`` while clear unanimous ``PASS``
    verdicts remain admissible.
    """
    import asyncio
    from collections import Counter
    from app.services.lean_assertion import parse_model_json

    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if arbitration_repeats < 0:
        raise ValueError("arbitration_repeats must be >= 0")
    if not items:
        return {}
    if not images:
        return {
            str(it["atom_id"]): {
                "status": "UNKNOWN",
                "unknown_reason": "capture_failed",
                "reasoning": "no frozen screenshot supplied for independent visual judgment",
                "slots": [],
                "agreed": False,
                "arbitrated": False,
            }
            for it in items
        }

    frozen_images = list(images)[:6]

    def _build_prompt(subset: list[dict]) -> str:
        items_block = "\n".join(
            f"- \"{it['atom_id']}\" | when={str(it.get('when') or '')[:120]} | "
            f"check={str(it.get('check') or '')[:200]} | expect={str(it.get('expect') or '')[:220]}"
            for it in subset
        )
        return BATCH_VISUAL_PROMPT.format(
            count=len(frozen_images),
            parent_text=(parent_text or "")[:700],
            action_log=(action_log or "(none)")[:2800],
            items_block=items_block,
        )

    async def _run_slot(slot_index: int, subset: list[dict]) -> dict[str, dict]:
        prompt = _build_prompt(subset)
        try:
            reply = await model_call(
                {"messages": [{"role": "user", "content": prompt}]},
                harness_id,
                timeout,
                images=frozen_images,
            )
            parsed = reply if isinstance(reply, dict) else parse_model_json(reply, "batched visual dual judge")
            raw_results = parsed.get("results") if isinstance(parsed, dict) else None
            if not isinstance(raw_results, dict):
                raw_results = {}
            out: dict[str, dict] = {}
            for it in subset:
                aid = str(it["atom_id"])
                row = raw_results.get(aid) or raw_results.get(f"atom_id={aid}")
                if row is None and len(subset) == 1 and len(raw_results) == 1:
                    row = next(iter(raw_results.values()))
                verdict = verdict_from_answer(row if isinstance(row, dict) else {}, atom_says_present=True)
                out[aid] = {
                    "slot": slot_index,
                    "status": verdict["status"],
                    "unknown_reason": verdict.get("unknown_reason"),
                    "reasoning": verdict.get("reasoning", "")[:400],
                    "answer": row.get("answer") if isinstance(row, dict) else None,
                    "confidence": verdict.get("visual_confidence"),
                    "precondition_verified": (
                        bool(row.get("precondition_verified"))
                        if isinstance(row, dict) and isinstance(row.get("precondition_verified"), bool)
                        else None
                    ),
                }
            return out
        except Exception as error:  # noqa: BLE001 - fail closed when slot errors
            return {
                str(it["atom_id"]): {
                    "slot": slot_index,
                    "status": "UNKNOWN",
                    "unknown_reason": "vlm_error",
                    "reasoning": f"{type(error).__name__}: {error}"[:300],
                    "answer": None,
                    "confidence": None,
                }
                for it in subset
            }

    primary_maps = list(await asyncio.gather(*(_run_slot(i, items) for i in range(1, repeats + 1))))

    need_tie: list[dict] = []
    if repeats == 2 and arbitration_repeats >= 1:
        for it in items:
            aid = str(it["atom_id"])
            s1, s2 = primary_maps[0][aid], primary_maps[1][aid]
            has_err = any(s.get("unknown_reason") in {"vlm_error", "invalid_visual_answer"} for s in (s1, s2))
            if has_err:
                continue
            statuses = [s1["status"], s2["status"]]
            decisive_set = {s for s in statuses if s in {"PASS", "FAIL"}}
            if set(statuses) == {"PASS", "FAIL"} or (len(decisive_set) == 1 and "UNKNOWN" in statuses):
                need_tie.append(it)

    tie_map = await _run_slot(3, need_tie) if need_tie else {}

    final: dict[str, dict] = {}
    for it in items:
        aid = str(it["atom_id"])
        slots = [m[aid] for m in primary_maps]
        primary_statuses = [s["status"] for s in slots]
        if len(slots) == repeats and len(set(primary_statuses)) == 1 and primary_statuses[0] in {"PASS", "FAIL"}:
            confs = [_norm_confidence(s.get("confidence")) for s in slots]
            if any(s.get("precondition_verified") is False for s in slots):
                res = {
                    "status": "UNKNOWN",
                    "unknown_reason": "precondition_unverified",
                    "reasoning": f"slot(s) reported precondition_verified=false for {primary_statuses[0]}",
                    "slots": slots,
                    "agreed": False,
                    "arbitrated": False,
                }
            elif all(c == "low" for c in confs):
                res = {
                    "status": "UNKNOWN",
                    "unknown_reason": "low_visual_confidence",
                    "reasoning": f"all independent visual slots reported low confidence for {primary_statuses[0]}",
                    "slots": slots,
                    "agreed": False,
                    "arbitrated": False,
                }
            else:
                res = {
                    "status": primary_statuses[0],
                    "unknown_reason": None,
                    "reasoning": slots[0]["reasoning"],
                    "slots": slots,
                    "agreed": True,
                    "arbitrated": False,
                }
        elif aid in tie_map:
            had_unknown_primary = "UNKNOWN" in primary_statuses
            tie_slot = tie_map[aid]
            slots = slots + [tie_slot]
            if tie_slot["status"] in {"PASS", "FAIL"}:
                winner = tie_slot["status"]
                winners = [s for s in slots if s["status"] == winner]
                confs = [_norm_confidence(s.get("confidence")) for s in winners]
                valid_confs = all(c in {"high", "medium"} for c in confs)
                # Keep 2-vs-1 FAIL strictly high+high (never downgrade precision on FAIL);
                # allow high+medium only for no-conflict 2-vs-1 PASS.
                if winner == "FAIL":
                    conf_ok = all(c == "high" for c in confs)
                else:
                    conf_ok = valid_confs and any(c == "high" for c in confs)
                if len(winners) >= 2 and conf_ok and not any(s.get("precondition_verified") is False for s in slots):
                    best = next((s for s in winners if _norm_confidence(s.get("confidence")) == "high"), winners[0])
                    res = {
                        "status": winner,
                        "unknown_reason": None,
                        "reasoning": best["reasoning"],
                        "slots": slots,
                        "agreed": True,
                        "arbitrated": True,
                    }
                else:
                    res = {
                        "status": "UNKNOWN",
                        "unknown_reason": "repeat_disagreement",
                        "reasoning": f"independent visual judgments disagreed after arbitration: {[s['status'] for s in slots]}",
                        "slots": slots,
                        "agreed": False,
                        "arbitrated": True,
                    }
            else:
                res = {
                    "status": "UNKNOWN",
                    "unknown_reason": "repeat_disagreement",
                    "reasoning": f"independent visual judgments disagreed after arbitration: {[s['status'] for s in slots]}",
                    "slots": slots,
                    "agreed": False,
                    "arbitrated": True,
                }
        else:
            decisive = {s for s in primary_statuses if s in {"PASS", "FAIL"}}
            if len(decisive) > 1 or (decisive and "UNKNOWN" in primary_statuses):
                res = {
                    "status": "UNKNOWN",
                    "unknown_reason": "repeat_disagreement",
                    "reasoning": f"independent visual judgments disagreed: {primary_statuses}",
                    "slots": slots,
                    "agreed": False,
                    "arbitrated": False,
                }
            else:
                first_reason = next((s.get("unknown_reason") for s in slots if s.get("unknown_reason")), None)
                res = {
                    "status": "UNKNOWN",
                    "unknown_reason": first_reason or "insufficient_visual_evidence",
                    "reasoning": slots[0]["reasoning"] if slots else "no visual judgment produced",
                    "slots": slots,
                    "agreed": False,
                    "arbitrated": False,
                }

        # Fail-closed anti-false-FAIL safeguard when the shared explorer reported UNKNOWN.
        # Keep FAIL ONLY when every agreeing FAIL judge slot explicitly verified the precondition
        # (`precondition_verified: true`) with high confidence; otherwise fail-closed to UNKNOWN.
        if explorer_unknown and res["status"] == "FAIL":
            fail_slots = [s for s in (res.get("slots") or []) if s.get("status") == "FAIL"]
            verified_high_fail = (
                len(fail_slots) >= 2
                and all(s.get("precondition_verified") is True for s in fail_slots)
                and all(_norm_confidence(s.get("confidence")) == "high" for s in fail_slots)
            )
            if not verified_high_fail:
                res = {
                    "status": "UNKNOWN",
                    "unknown_reason": "precondition_unverified_downgraded_fail",
                    "reasoning": f"explorer_unknown_guard: {res['reasoning'][:300]}",
                    "slots": res["slots"],
                    "agreed": False,
                    "arbitrated": res.get("arbitrated", False),
                }
        final[aid] = res

    return final


__all__ = [
    "VISUAL_PROMPT",
    "BATCH_VISUAL_PROMPT",
    "visual_prompt",
    "verdict_from_answer",
    "order_screenshots_chronologically",
    "dual_judge_visual",
    "dual_judge_visual_batch",
]
