"""Public, cache-free checks for replay and the optional cache-rebuild interface."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "revision_diagnostic" / "routing_equal_budget.py"
spec = importlib.util.spec_from_file_location("routing_replay_for_tests", SCRIPT)
routing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(routing)


class TestRoutingCLI(unittest.TestCase):
    def test_public_replay_from_another_cwd_reads_frozen_result(self):
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.check_output([sys.executable, "-B", str(SCRIPT)], cwd=cwd)
            self.assertFalse(list(Path(cwd).iterdir()))
        expected = SCRIPT.with_suffix(".json").read_bytes()
        self.assertEqual(json.loads(result), json.loads(expected))

    def test_rebuild_is_separate_repeat_safe_and_preserves_csv_newlines(self):
        for newline in (b"\n", b"\r\n"):
            with self.subTest(newline=newline), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                archived = root / "routing_page_scores.csv"
                archived.write_bytes(b"rank,alarm" + newline + b"99,99" + newline)
                sentinel = archived.read_bytes()
                dest = root / "rebuilt"
                rows = [{"rank": 1, "alarm": 0}]
                hashes = {"cache.json": "unchanged"}
                result = {"pages": 1}
                with patch.object(routing, "CSV", archived), \
                        patch.object(routing, "rebuild", return_value=(rows, hashes)) as build, \
                        patch.object(routing, "analyze", return_value=result), \
                        contextlib.redirect_stdout(io.StringIO()) as stdout:
                    routing.main(["--project", str(root), "--out-dir", str(dest)])
                    self.assertEqual(json.loads(stdout.getvalue()), result)
                    self.assertEqual((dest / archived.name).read_bytes(), b"rank,alarm" + newline + b"1,0" + newline)
                    self.assertEqual(json.loads((dest / "routing_source_hashes.json").read_text()), hashes)
                    self.assertEqual(json.loads((dest / "routing_equal_budget.json").read_text()), result)
                    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                        routing.main(["--project", str(root), "--out-dir", str(dest)])
                    build.assert_called_once()
                self.assertEqual(archived.read_bytes(), sentinel)

    def test_missing_private_inputs_create_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--project", tmp],
                                    cwd=tmp, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("original project and caches", result.stderr)
            self.assertFalse(list(Path(tmp).iterdir()))
