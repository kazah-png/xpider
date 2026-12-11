"""The progress estimate must stay internally consistent with the docs."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from xpider_emu.progress import TRACKS, render_markdown, render_table, total_percent


ROOT = Path(__file__).resolve().parents[1]


class ProgressTests(unittest.TestCase):
    def test_weights_and_completions_are_in_range(self):
        self.assertEqual(sum(track.weight for track in TRACKS), 100)
        for track in TRACKS:
            self.assertGreaterEqual(track.completion, 0, track.name)
            self.assertLessEqual(track.completion, 100, track.name)
            self.assertTrue(track.note, track.name)

    def test_total_is_the_weighted_sum(self):
        expected = sum(track.weight * track.completion for track in TRACKS) / 100
        self.assertAlmostEqual(total_percent(), expected)
        total = f"{total_percent():.1f}%"
        self.assertTrue(0 < total_percent() < 100)
        self.assertIn(f"Total estimated progress: {total}", render_table())
        self.assertIn(f"Total estimated progress: {total}", render_markdown())

    def test_docs_and_readme_agree_with_the_estimate(self):
        total = f"{total_percent():.1f}%"
        doc = (ROOT / "docs" / "progress.md").read_text(encoding="utf-8")
        self.assertIn(f"Total estimated progress: {total}", doc)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(total.replace("%", "%25"), readme)

    def test_cli_subcommand_matches_the_module(self):
        result = subprocess.run([sys.executable, "-m", "xpider_emu", "progress"],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Total estimated progress: {total_percent():.1f}%",
                      result.stdout)

    def test_command_line_modes(self):
        for flag, needle in (("--markdown", "| Subsystem |"),
                             ("--json", '"total_percent"')):
            with self.subTest(flag=flag):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / "progress.py"), flag],
                    cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(needle, result.stdout)
        payload = json.loads(subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "progress.py"), "--json"],
            cwd=ROOT, capture_output=True, text=True, timeout=30).stdout)
        self.assertEqual(payload["total_percent"], round(total_percent(), 1))
        self.assertEqual(len(payload["tracks"]), len(TRACKS))


if __name__ == "__main__":
    unittest.main()
