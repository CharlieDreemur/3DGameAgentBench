#!/usr/bin/env python3
"""Build draft.json from Arena folder-import source.md without calling a model."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROUND_HEADER = re.compile(r"^# Source round (\d+): (.+)$", re.MULTILINE)
GAME_HEADER = re.compile(r"^# Game folder: (.+)$", re.MULTILINE)


def _version() -> str:
    return "folder-draft 1.0"


def parse_source(text: str) -> dict:
    game = GAME_HEADER.search(text)
    title = (game.group(1).strip() if game else "imported-game") or "imported-game"
    matches = list(ROUND_HEADER.finditer(text))
    if not matches:
        raise SystemExit("folder-draft: no source rounds found")
    rounds = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        prompt = text[start:end].strip()
        if not prompt:
            raise SystemExit(f"folder-draft: empty round {match.group(1)}")
        rounds.append({
            "turn_type": "build" if index == 0 else "add",
            "prompt": prompt,
        })
    return {"title": title, "rounds": rounds}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--version"]:
        print(_version())
        return 0
    source = Path("source.md")
    if not source.is_file():
        print("folder-draft: source.md missing", file=sys.stderr)
        return 1
    payload = parse_source(source.read_text(encoding="utf-8"))
    Path("draft.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
