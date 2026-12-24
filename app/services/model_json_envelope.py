"""Parse one complete JSON object with a recorded short model preface.

No semantic/schema repair. Raw bytes remain archived. Multiple objects, trailing
text, embedded JSON fragments and a long/structured preface are rejected.
"""
import hashlib
import json
import re


def parse_model_object(text):
    raw = text.strip()
    try:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError('model response must be one JSON object')
        return value, None
    except json.JSONDecodeError:
        pass
    if raw.startswith('```'):
        match = re.fullmatch(r'```(?:json)?\s*\n([\s\S]*?)\n```', raw)
        if not match:
            raise ValueError('invalid fenced JSON envelope')
        body = match.group(1)
        value = json.loads(body)
        if not isinstance(value, dict):
            raise ValueError('model response must be one JSON object')
        return value, {'kind': 'single_json_fence', 'raw_sha256': hashlib.sha256(text.encode()).hexdigest()}
    start = raw.find('{')
    prefix = raw[:start] if start >= 0 else ''
    if (not prefix.strip() or len(prefix) > 500 or any(c in prefix for c in '{}[]`')
            or len(prefix.splitlines()) > 4):
        raise ValueError('not a single object with a bounded plain preface')
    value, end = json.JSONDecoder().raw_decode(raw[start:])
    if raw[start + end:].strip() or not isinstance(value, dict):
        raise ValueError('trailing content or non-object JSON')
    return value, {'kind': 'bounded_plain_preface_single_object', 'prefix': prefix,
                   'raw_sha256': hashlib.sha256(text.encode()).hexdigest(),
                   'body_sha256': hashlib.sha256(raw[start:start + end].encode()).hexdigest(),
                   'schema_or_semantics_modified': False}
