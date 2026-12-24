"""Read LLM-authored semantics; never classify natural language in host code."""
from typing import Literal, get_args

ClaimType = Literal[
    "static_fact", "runtime_behavior", "visual_appearance", "quantitative_runtime",
    "exact_geometry", "audio_behavior",
]

CLASSIFICATION_GUIDANCE = """
SEMANTIC CLASSIFICATION:
dimension and optional claim_type are authored semantic metadata, not evidence or a
verdict. Read the complete requirement, conditions, target and expected fact. A UI
label saying "audio off" is a rendered-text requirement, not a sound requirement.
Position/coordinate wording alone does not demand a separate geometry channel.
Judge the frozen evidence requirements; never silently replace or weaken them.
Older atoms may omit claim_type. Omission is NOT approval that a source-only claim
is static: independently check its meaning before judging. Source can establish an
implementation constraint, but cannot alone prove actual movement, appearance,
sound or runtime timing. If the frozen contract cannot support its actual claim,
return UNKNOWN and explain the evidence/specification mismatch. A declared
static_fact does not override contradictory requirement text.
"""


def declared_claim_type(atom):
    value = atom.get("claim_type")
    if value is None:
        return "declared_evidence"
    if value not in get_args(ClaimType):
        raise ValueError("unknown declared claim_type")
    return value


def evidence_semantics_gap(atom, selected_evidence):
    """Check explicit metadata consistency, not the semantic truth of that metadata."""
    claim = declared_claim_type(atom)
    kinds = set(selected_evidence)
    template = atom.get("template") or {}
    if kinds and kinds <= {"source", "code"}:
        if (claim not in {"static_fact", "declared_evidence"}
                or (claim == "declared_evidence"
                    and (template.get("throughout") or template.get("temporal_mode") is not None))):
            return "Source-only evidence cannot establish rendered or runtime behavior declared by the specification."
    if claim == "visual_appearance" and not kinds & {"image", "video"}:
        return "Declared rendered appearance requires image/video evidence."
    if claim == "audio_behavior" and "audio" not in kinds:
        return "Declared sound behavior requires audio evidence."
    return None
