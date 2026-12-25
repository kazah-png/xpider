"""Run the unit suite once, with an optional GitHub Actions job summary."""

import os
from pathlib import Path
import unittest


class CountingResult(unittest.TextTestResult):
    """Count successful test callbacks, not a subtraction from testsRun."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = 0

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed += 1


def write_summary(path, result, status):
    rows = (
        ("Tests started", result.testsRun),
        ("Passed", result.passed),
        ("Skip reports", len(result.skipped)),
        ("Failure reports", len(result.failures)),
        ("Error reports", len(result.errors)),
        ("Expected failures", len(result.expectedFailures)),
        ("Unexpected successes", len(result.unexpectedSuccesses)),
    )
    lines = [
        "## Unit tests", "",
        f"**{status}**", "",
        "| Result | Count |", "| --- | ---: |",
        *(f"| {label} | {count} |" for label, count in rows),
        "",
        "Counts are from this job only. Subtests and class/module fixtures "
        "can report more than one outcome per started test; the rows need "
        "not sum to the start count. This is not a compatibility measure "
        "or the result of the later benchmark and packaging steps.", "",
    ]
    with Path(path).open("a", encoding="utf-8") as summary:
        summary.write("\n".join(lines) + "\n")


def main():
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(
        verbosity=2, resultclass=CountingResult,
    ).run(suite)

    if not result.wasSuccessful():
        status, code = "Failed", 1
    elif result.testsRun == 0 and not result.skipped:
        status, code = "No tests ran", 5
    else:
        status, code = "Completed without unexpected failures", 0
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        write_summary(summary, result, status)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
