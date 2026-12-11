"""Run the existing unittest suite and record its numeric results."""

import json
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from src.config import RESULTS_DIR, ROOT

TEST_REPORT_PATH = RESULTS_DIR / "test_report.json"


class _CountingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = 0

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed += 1


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False) as temporary:
        pending = Path(temporary.name)
        json.dump(report, temporary, indent=2)
        temporary.write("\n")
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main() -> int:
    start = perf_counter()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2, resultclass=_CountingResult).run(suite)
    _write_report(TEST_REPORT_PATH, {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "tests_run": result.testsRun,
        "passed": result.passed,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "expected_failures": len(result.expectedFailures),
        "unexpected_successes": len(result.unexpectedSuccesses),
        "successful": result.wasSuccessful(),
        "seconds": round(perf_counter() - start, 3),
    })
    print(f"Recorded test results in {TEST_REPORT_PATH}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
