"""Canonical casing for named native keys; character keys retain their case."""

_SPECIAL_KEYS = {key.casefold(): key for key in (
    "Alt", "Backspace", "Control", "Delete", "End", "Enter", "Escape", "Home",
    "Insert", "Meta", "PageDown", "PageUp", "Shift", "Space", "Tab",
    "ArrowDown", "ArrowLeft", "ArrowRight", "ArrowUp",
)}
_CODE_ALIASES = {
    "keyspace": "Space",
    "spacebar": "Space",
    "comma": ",",
    "period": ".",
    "slash": "/",
    "backslash": "\\",
    "minus": "-",
    "equal": "=",
    "bracketleft": "[",
    "bracketright": "]",
    "semicolon": ";",
    "quote": "'",
    "backquote": "`",
}
for _ch in "abcdefghijklmnopqrstuvwxyz":
    _CODE_ALIASES[f"key{_ch}"] = _ch
for _d in "0123456789":
    _CODE_ALIASES[f"digit{_d}"] = _d


def _canonical_part(part: str) -> str:
    folded = part.strip().casefold()
    if folded in _SPECIAL_KEYS:
        return _SPECIAL_KEYS[folded]
    if folded in _CODE_ALIASES:
        return _CODE_ALIASES[folded]
    return part


def canonical_browser_key(key: str) -> str:
    """Normalize known special-key names and Web KeyboardEvent.code aliases, including chords."""
    return "+".join(_canonical_part(part) for part in key.split("+"))
