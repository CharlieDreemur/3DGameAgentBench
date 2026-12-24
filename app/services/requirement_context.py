"""Source-bound excerpts that explain a frozen atom without adding requirements."""
from __future__ import annotations

import hashlib


def requirement_context_by_atom(spec):
    """Validate once, before paid judgments; the full specification binds the sources."""
    rows = spec.get("requirement_context", [])
    if not isinstance(rows, list):
        raise ValueError("requirement_context must be a list")
    atom_ids = {atom["id"] for parent in spec["detailed_rubrics"]["rubrics"]
                for atom in parent["atoms"]}
    contexts = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("requirement context must be an object")
        source, excerpts, targets = row.get("source_text"), row.get("excerpts"), row.get("atom_ids")
        if (not isinstance(source, str) or not source.strip()
                or hashlib.sha256(source.encode("utf-8")).hexdigest() != row.get("source_sha256")):
            raise ValueError("requirement context source hash mismatch")
        if (not isinstance(excerpts, list) or not excerpts
                or any(not isinstance(text, str) or not text.strip() or text not in source
                       for text in excerpts)):
            raise ValueError("requirement context excerpts must be exact source quotes")
        if (not isinstance(targets, list) or not targets
                or any(not isinstance(atom_id, str) or atom_id not in atom_ids for atom_id in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("requirement context must target known atoms exactly once")
        for atom_id in targets:
            contexts.setdefault(atom_id, []).append({
                "source_sha256": row["source_sha256"], "excerpts": list(excerpts),
            })
    return {
        atom_id: {
            "purpose": "Interpret the existing frozen atom only. These original requirement excerpts "
                       "are not implementation evidence and do not add scoring obligations. "
                       "When this atom requires all/full/complete coverage, enumerate every applicable "
                       "element explicitly listed in these sources and compare each with the selected "
                       "implementation evidence before deciding PASS. Distinguish observed, definitely "
                       "missing, and unreadable/unobserved elements; a partial list of visible items "
                       "does not establish completeness. An instruction about an action used in a later "
                       "game phase is not automatically excluded from a requirement to show all controls. "
                       "Do not import unrelated requirements. Briefly identify each checked element "
                       "and any missing or unverified element with its evidence.",
            "sources": sources,
        }
        for atom_id, sources in contexts.items()
    }
