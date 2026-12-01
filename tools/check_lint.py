"""Zero-dependency Python AST and line-length linter (<= 100 chars).

Checks every Python module under src/, tests/, experiments/, tools/, and app/
for valid AST syntax, missing module docstrings in src/, trailing whitespace,
and line-length compliance.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "tests", "experiments", "tools", "app")
MAX_LINE_LEN = 100


def main() -> int:
    violations: list[str] = []
    files_checked = 0

    for rel_dir in SCAN_DIRS:
        base = ROOT / rel_dir
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            files_checked += 1
            rel = py_file.relative_to(ROOT)
            text = py_file.read_text(encoding="utf-8")
            try:
                tree = ast.parse(text, filename=str(rel))
            except SyntaxError as exc:
                violations.append(f"{rel}:{exc.lineno}: syntax error: {exc.msg}")
                continue

            if rel_dir == "src" and ast.get_docstring(tree) is None:
                violations.append(f"{rel}:1: missing module docstring")

            for lineno, line in enumerate(text.splitlines(), start=1):
                if len(line) > MAX_LINE_LEN:
                    violations.append(
                        f"{rel}:{lineno}: line length {len(line)} exceeds {MAX_LINE_LEN}"
                    )
                if line.endswith(" ") or line.endswith("\t"):
                    violations.append(f"{rel}:{lineno}: trailing whitespace")

    if violations:
        for item in violations:
            print(f"LINT FAIL: {item}", file=sys.stderr)
        return 1

    print(f"Lint passed across {files_checked} Python files (max line length {MAX_LINE_LEN}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
