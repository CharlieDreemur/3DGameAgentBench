"""Check a supplied scoring package against the evidence it already contains."""
from __future__ import annotations

import re

QUOTED = re.compile(r'[“"「『]([^”"」』]{1,60})[”"」』]')
REQUIREMENT = re.compile(r'判定标准[：:]|评分点[：:]')
METADATA = re.compile(r'would_fail|uncovered_defects|same_cohort|hidden_source|；【')


def _requirement(text) -> str:
    """条款正文：从"评分点/判定标准"起，到元数据前止。"""
    body = " ".join(str(text or "").split())
    match = REQUIREMENT.search(body)
    if match:
        body = body[match.start():]
    cut = METADATA.search(body)
    return body[:cut.start()] if cut else body


def _parents(task: dict):
    """每轮的父条款和隐藏父条款，读取包内保留的原始证据。"""
    for round_ in task.get("rounds") or []:
        for parent in (round_.get("hidden_parents") or []) + (round_.get("parents") or []):
            evidence = (parent.get("hidden_source") or {}).get("evidence")
            if evidence:
                yield round_.get("round"), parent, evidence


def transcription_findings(task: dict) -> list[dict]:
    """父条款与原始证据不一致的地方，按严重度排好。

    verbatim_without_literal: 标题要求"逐字"，正文却没给出要比对的字面值。
    lost_literal: 原始证据要求逐字显示某个字符串，转写后的正文里它不见了。
    """
    findings = []
    for round_, parent, evidence in _parents(task):
        transcribed = _requirement(parent.get("parent_text"))
        original = _requirement(evidence)
        literals = set(QUOTED.findall(original))
        kept = set(QUOTED.findall(transcribed))
        for literal in sorted(literals - kept):
            findings.append({
                "criterion_id": parent.get("parent_id"), "round": round_,
                "kind": "lost_literal", "literal": literal,
                "detail": (f"原始证据要求逐字显示 {literal!r}，交付的父条款里没有它；"
                           "按父条款拆出的原子会检查另一段文字。")})
        if "逐字" in transcribed and not kept:
            findings.append({
                "criterion_id": parent.get("parent_id"), "round": round_,
                "kind": "verbatim_without_literal",
                "detail": "父条款要求逐字，却没给出要比对的字面值；原子只能自行编一个。"})
    return findings
