"""Local smoke test. The runner passes plain text on stdin. No model is involved."""

import hashlib
import sys
from pathlib import Path


def main() -> None:
    digest = hashlib.sha256(sys.stdin.buffer.read()).hexdigest()
    output = Path("index.html")
    if output.is_symlink():
        raise ValueError("Probe output must be a regular file")
    output.write_text(
        '<!doctype html><meta charset="utf-8"><title>Runner probe</title>'
        '<h1>Offline runner probe</h1>'
        f'<p>Prompt SHA-256 <code>{digest}</code></p>',
        encoding="utf-8",
    )
    print(f"Offline probe wrote index.html for {digest}")


if __name__ == "__main__":
    main()
