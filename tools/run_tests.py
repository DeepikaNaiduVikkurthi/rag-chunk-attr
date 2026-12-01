"""Zero-dependency unittest runner with AST-based line coverage and JUnit XML.

Standardizes test execution across offline sandboxes and Python 3.11-3.13 CI
matrices without requiring third-party pytest or coverage plugins.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import trace
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src" / "rag_chunk_attr"


def _executable_lines(py_file: Path) -> set[int]:
    """Extract executable statement line numbers via Python AST."""
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    lines: set[int] = set()

    doc_lines: set[int] = set()
    main_guard_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                expr = node.body[0]
                end_ln = getattr(expr, "end_lineno", expr.lineno)
                for ln in range(expr.lineno, end_ln + 1):
                    doc_lines.add(ln)
        if isinstance(node, ast.If):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"
            ):
                end_ln = getattr(node, "end_lineno", node.lineno)
                for ln in range(node.lineno, end_ln + 1):
                    main_guard_lines.add(ln)

    skip_types = (
        ast.Module,
        ast.Import,
        ast.ImportFrom,
        ast.ClassDef,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.AnnAssign,
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not isinstance(node, skip_types):
            if node.lineno not in doc_lines and node.lineno not in main_guard_lines:
                lines.add(node.lineno)
    return lines


def _write_junit(result: unittest.TestResult, total: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suite = ET.Element(
        "testsuite",
        name="rag-chunk-attr",
        tests=str(total),
        failures=str(len(result.failures)),
        errors=str(len(result.errors)),
        skipped=str(len(result.skipped)),
    )
    for test, msg in result.failures:
        tc = ET.SubElement(suite, "testcase", name=str(test))
        fail = ET.SubElement(tc, "failure")
        fail.text = msg
    for test, msg in result.errors:
        tc = ET.SubElement(suite, "testcase", name=str(test))
        err = ET.SubElement(tc, "error")
        err.text = msg
    tree = ET.ElementTree(suite)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _discover_and_run() -> unittest.TestResult:
    for mod_name in list(sys.modules):
        if mod_name == "rag_chunk_attr" or mod_name.startswith("rag_chunk_attr."):
            del sys.modules[mod_name]
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=1)
    return runner.run(suite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run unittest suite with line coverage.")
    parser.add_argument("--junit", default="reports/junit.xml")
    parser.add_argument("--coverage-json", default="reports/coverage.json")
    parser.add_argument("--min-coverage", type=float, default=95.0)
    args = parser.parse_args(argv)

    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))

    tracer = trace.Trace(count=True, trace=False)
    result = tracer.runfunc(_discover_and_run)
    counts = tracer.results().counts

    executed_by_file: dict[Path, set[int]] = {}
    for (filename, lineno), hits in counts.items():
        if hits > 0:
            resolved = Path(filename).resolve()
            executed_by_file.setdefault(resolved, set()).add(lineno)

    file_stats: dict[str, dict[str, float | int]] = {}
    total_exec = 0
    total_hit = 0
    for py_file in sorted(SRC_DIR.glob("*.py")):
        resolved = py_file.resolve()
        exec_lines = _executable_lines(resolved)
        hit_lines = exec_lines & executed_by_file.get(resolved, set())
        total_exec += len(exec_lines)
        total_hit += len(hit_lines)
        pct = round(100.0 * len(hit_lines) / len(exec_lines), 2) if exec_lines else 100.0
        file_stats[str(py_file.relative_to(ROOT))] = {
            "executable_lines": len(exec_lines),
            "covered_lines": len(hit_lines),
            "coverage_pct": pct,
        }

    overall_pct = round(100.0 * total_hit / total_exec, 2) if total_exec else 100.0
    _write_junit(result, result.testsRun, ROOT / args.junit)

    cov_path = ROOT / args.coverage_json
    cov_path.parent.mkdir(parents=True, exist_ok=True)
    cov_payload = {
        "tests_total": result.testsRun,
        "tests_passed": result.testsRun - len(result.failures) - len(result.errors),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "executable_lines": total_exec,
        "covered_lines": total_hit,
        "coverage_line_pct": overall_pct,
        "files": file_stats,
    }
    cov_path.write_text(json.dumps(cov_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"Tests: {result.testsRun} run | "
        f"Failures: {len(result.failures)} | Errors: {len(result.errors)} | "
        f"Line coverage: {overall_pct:.2f}% ({total_hit}/{total_exec})"
    )

    if not result.wasSuccessful():
        return 1
    if overall_pct < args.min_coverage:
        print(
            f"Coverage {overall_pct:.2f}% is below minimum {args.min_coverage:.2f}%",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
