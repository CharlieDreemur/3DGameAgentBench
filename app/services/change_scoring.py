"""Change suite 计分。

与 app.services.scoring 的单轮总分不同，这里按 change 协议把一轮 checkpoint 拆成三个分量：

- new —— 本轮新生效判据（含 replace 重新引入）的通过率，测"新需求做对没有"；
- reg —— 回归判据（前轮引入且仍生效）的通过率，测"旧功能弄坏没有"；
- rem —— 缺席检查（撤回判据/字段）的通过率，测"撤回的功能删干净没有"。

合成权重 new 0.4 / reg 0.4 / rem 0.2。某分量无判据可计（空集，或相关判据行全部
not_evaluated）时该分量为 None，合成时剔除其权重、剩余权重按比例重归一；
三个分量都为 None 时 score 为 None（无法度量，不记 0）。

终态质量与轨迹质量分开报：trajectory_score 给每轮均值 + 终态轮分数，
把"一路稳过"与"最后蒙对"区分开。

纯函数模块，无外部依赖，便于单测。
"""
from __future__ import annotations

# 协议第 4 节规定的分量权重
W_NEW, W_REG, W_REM = 0.4, 0.4, 0.2


_NON_MEASURED_EVIDENCE = frozenset({
    "not_evaluated",
    "undiscover",
    "spec_unavailable",
    "adapter_withheld",
})


def _dedupe_rows(judge_rows: list[dict] | None) -> list[dict]:
    """Keep one row per criterion_id (last wins) so duplicate rows cannot skew pass rates."""
    by_id: dict[str, dict] = {}
    for r in (judge_rows or []):
        cid = r.get("criterion_id")
        if cid is not None:
            by_id[cid] = r
    return list(by_id.values())


def _pass_rate(judge_rows: list[dict], ids: list[str]) -> float | None:
    """judge_rows 中 criterion_id ∈ ids 的行的通过率。

    非测量型 evidence_type（not_evaluated / undiscover / spec_unavailable / adapter_withheld）
    移出分母，并按 criterion_id 去重。
    ids 为空集、或这些判据全部未实际评判（分母为 0）时返回 None。
    """
    wanted = set(ids or [])
    if not wanted:
        return None
    evaluated = [r for r in _dedupe_rows(judge_rows)
                 if r.get("criterion_id") in wanted
                 and r.get("evidence_type") not in _NON_MEASURED_EVIDENCE]
    if not evaluated:
        return None
    return sum(1 for r in evaluated if r.get("passed")) / len(evaluated)


def checkpoint_score(judge_rows: list[dict], new_ids: list[str],
                     regression_ids: list[str], absence_results: list[dict]) -> dict:
    """一轮 checkpoint 的计分。

    参数：
        judge_rows: judge_run 返回行 [{"criterion_id", "passed", "evidence_type"}...]。
        new_ids: 本轮新生效判据 id（change_spec.new_ids）。
        regression_ids: 回归判据 id（change_spec.regression_ids）。
        absence_results: 缺席检查结果 [{"assertion_id", "verdict"}...]，
            只对明确决定（PASS / FAIL）的检查计分；执行器异常或未验证的 UNVERIFIED / SKIP
            不计入模型零分（全部未验证时 rem=None）。

    返回 {score, new, reg, rem, judged, full_rewrite}。
    full_rewrite 由调用方（runner 的 diff 度量）填入，此处固定 None 占位。
    """
    deduped = _dedupe_rows(judge_rows)
    new = _pass_rate(deduped, new_ids)
    reg = _pass_rate(deduped, regression_ids)
    unverified_new = bool(new_ids) and new is None
    unverified_reg = bool(regression_ids) and reg is None
    unverified_absence = False
    if absence_results:
        # Deduplicate by assertion_id (last wins) so duplicate entries cannot skew rem.
        deduped_abs: list[dict] = []
        seen_abs: dict[str, int] = {}
        for a in absence_results:
            aid = a.get("assertion_id")
            if aid is not None:
                if aid in seen_abs:
                    deduped_abs[seen_abs[aid]] = a
                else:
                    seen_abs[aid] = len(deduped_abs)
                    deduped_abs.append(a)
            else:
                deduped_abs.append(a)
        decided_abs = [a for a in deduped_abs if a.get("verdict") in {"PASS", "FAIL"}]
        if decided_abs:
            rem = sum(1 for a in decided_abs if a.get("verdict") == "PASS") / len(decided_abs)
        else:
            rem = None
            unverified_absence = True
    else:
        rem = None

    parts = [(W_NEW, new), (W_REG, reg), (W_REM, rem)]
    available = [(w, v) for w, v in parts if v is not None]
    # Do not silently renormalize when a planned non-empty component (new / reg / absence) was
    # completely unverified; the checkpoint score stays None (unmeasured) instead of inflating.
    if not available or unverified_new or unverified_reg or unverified_absence:
        score = None
    else:
        score = sum(w * v for w, v in available) / sum(w for w, _ in available)

    judged = sum(1 for r in deduped if r.get("evidence_type") not in _NON_MEASURED_EVIDENCE)
    return {"score": score, "new": new, "reg": reg, "rem": rem,
            "judged": judged, "full_rewrite": None}


def trajectory_score(checkpoints: list[dict]) -> dict:
    """整条 change 链的轨迹分。

    参数 checkpoints: 每轮一个 dict，键：
        score（checkpoint_score 的 score，可为 None）、stalled、full_rewrite。

    返回 {trajectory, final, per_checkpoint, stalled, full_rewrites}：
        trajectory: 所有轮均有有效 score 时的均值；任一轮缺分（None）时为 None，避免跳过缺轮虚高；
        final: 最后一轮的 score（终态质量，与轨迹质量分开报）；
        per_checkpoint: 各轮 score 原样列出；
        stalled: 任一轮标了 stalled 即 True；
        full_rewrites: full_rewrite 为 True 的轮数。
    """
    scores = [c.get("score") for c in (checkpoints or [])]
    all_scored = bool(scores) and all(s is not None for s in scores)
    return {
        "trajectory": (sum(scores) / len(scores)) if all_scored else None,
        "final": scores[-1] if scores else None,
        "per_checkpoint": scores,
        "stalled": any(c.get("stalled") for c in (checkpoints or [])),
        "full_rewrites": sum(1 for c in (checkpoints or []) if c.get("full_rewrite")),
    }
