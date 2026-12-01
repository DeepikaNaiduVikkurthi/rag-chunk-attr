"""Verify every metric in docs/metrics.json directly against anchored phrases in README.md.

Never concatenates README.md with CHANGELOG.md or ADRs so a stale README figure
cannot pass via a copy in another file. Also verifies all listed ADR and
changelog documents exist on disk.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "docs" / "metrics.json"


def _normalize_whitespace(text: str) -> str:
    """Collapse internal line wraps so short anchor phrases survive markdown wrapping."""
    return re.sub(r"\s+", " ", text)


def _format_variants(value: int | float) -> list[str]:
    """Allow both integer-like formatting (1,200 / 1200) and exact float decimals."""
    variants = [str(value)]
    if isinstance(value, int) and value >= 1000:
        variants.append(f"{value:,}")
    if isinstance(value, float):
        if value.is_integer():
            variants.append(f"{value:.1f}")
            variants.append(f"{value:.2f}")
            variants.append(str(int(value)))
        else:
            variants.append(f"{value:.2f}")
    return list(dict.fromkeys(variants))


def main() -> int:
    if not METRICS_PATH.is_file():
        print(f"RECEIPTS FAIL: missing {METRICS_PATH}", file=sys.stderr)
        return 1

    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics: dict[str, int | float] = payload["metrics"]
    anchors: dict[str, list[str]] = payload["anchors"]
    checked_docs: list[str] = payload["checked_documents"]

    missing_docs = [doc for doc in checked_docs if not (ROOT / doc).is_file()]
    if missing_docs:
        for doc in missing_docs:
            print(f"RECEIPTS FAIL: checked document missing on disk: {doc}", file=sys.stderr)
        return 1

    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    normalized_readme = _normalize_whitespace(readme_text)

    failures: list[str] = []
    for key, value in metrics.items():
        patterns = anchors.get(key)
        if not patterns:
            failures.append(f"metric '{key}' ({value}) has no anchor phrase defined")
            continue

        matched = False
        for val_str in _format_variants(value):
            for pat in patterns:
                expected = _normalize_whitespace(pat.format(val_str))
                if expected in normalized_readme:
                    matched = True
                    break
            if matched:
                break

        if not matched:
            sample = patterns[0].format(value)
            failures.append(
                f"metric '{key}' = {value} not found in README.md (expected e.g. '{sample}')"
            )

    if failures:
        for msg in failures:
            print(f"RECEIPTS FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"Receipts verified: all {len(metrics)} metrics matched anchored phrases "
        f"directly in README.md; all {len(checked_docs)} checked documents exist."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
