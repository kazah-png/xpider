"""Exercise the actual CI entry point against isolated unittest inventories."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CISummaryTests(unittest.TestCase):
    def run_fixture(self, source, summary=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "tests"
            tests.mkdir()
            (tests / "test_fixture.py").write_text(
                textwrap.dedent(source), encoding="utf-8",
            )
            location = root / "previous summary.md"
            location.write_text("# Previous step\n\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            env.pop("GITHUB_STEP_SUMMARY", None)
            if summary:
                env["GITHUB_STEP_SUMMARY"] = str(location)
            process = subprocess.run(
                [sys.executable, "-m", "scripts.run_tests"], cwd=root,
                env=env, capture_output=True, text=True, timeout=30,
            )
            return process, location.read_text(encoding="utf-8")

    def assert_counts(self, report, started, passed, skipped=0, failed=0,
                      errors=0, expected=0, unexpected=0):
        self.assertTrue(report.startswith("# Previous step\n\n"))
        for name, count in (
            ("Tests started", started), ("Passed", passed),
            ("Skip reports", skipped), ("Failure reports", failed),
            ("Error reports", errors), ("Expected failures", expected),
            ("Unexpected successes", unexpected),
        ):
            self.assertIn(f"| {name} | {count} |\n", report)

    def test_pass_skip_and_expected_failure(self):
        process, report = self.run_fixture("""
            import unittest
            class Cases(unittest.TestCase):
                def test_pass(self):
                    pass
                @unittest.skip("fixture skip")
                def test_skip(self):
                    pass
                @unittest.expectedFailure
                def test_expected(self):
                    self.fail("expected")
        """)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("test_pass", process.stderr)
        self.assertIn("fixture skip", process.stderr)
        self.assertIn("**Completed without unexpected failures**", report)
        self.assert_counts(report, 3, 1, skipped=1, expected=1)

    def test_failures_errors_and_unexpected_success_are_not_masked(self):
        process, report = self.run_fixture("""
            import unittest
            class Cases(unittest.TestCase):
                def test_pass(self):
                    pass
                def test_bad(self):
                    self.fail("ordinary failure")
                def test_error(self):
                    raise ValueError("fixture error")
                @unittest.expectedFailure
                def test_unexpected(self):
                    pass
        """)
        self.assertEqual(process.returncode, 1, process.stderr)
        self.assertIn("ordinary failure", process.stderr)
        self.assertIn("fixture error", process.stderr)
        self.assertIn("**Failed**", report)
        self.assert_counts(report, 4, 1, failed=1, errors=1, unexpected=1)

    def test_subtest_and_fixture_reports_are_not_subtracted_from_starts(self):
        process, report = self.run_fixture("""
            import unittest
            class Cases(unittest.TestCase):
                def test_many(self):
                    for i in range(3):
                        with self.subTest(i=i):
                            if i == 0:
                                self.skipTest("one subtest")
                            else:
                                self.fail("subtest failure")
                def test_pass(self):
                    pass
            class BrokenFixture(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise RuntimeError("class setup")
                def test_not_started(self):
                    pass
        """)
        self.assertEqual(process.returncode, 1, process.stderr)
        self.assertIn("class setup", process.stderr)
        self.assert_counts(report, 2, 1, skipped=1, failed=2, errors=1)

    def test_discovery_error_is_reported(self):
        process, report = self.run_fixture("raise RuntimeError('import error')")
        self.assertEqual(process.returncode, 1, process.stderr)
        self.assertIn("import error", process.stderr)
        self.assert_counts(report, 1, 0, errors=1)

    def test_empty_suite_fails_instead_of_reporting_success(self):
        process, report = self.run_fixture("# no test cases")
        self.assertEqual(process.returncode, 5, process.stderr)
        self.assertIn("**No tests ran**", report)
        self.assert_counts(report, 0, 0)

    def test_class_level_skip_is_not_an_empty_suite(self):
        process, report = self.run_fixture("""
            import unittest
            class Cases(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise unittest.SkipTest("fixture unavailable")
                def test_not_started(self):
                    pass
        """)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assert_counts(report, 0, 0, skipped=1)

    def test_summary_is_optional(self):
        process, report = self.run_fixture("""
            import unittest
            class Cases(unittest.TestCase):
                def test_pass(self):
                    pass
        """, summary=False)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("test_pass", process.stderr)
        self.assertEqual(report, "# Previous step\n\n")
