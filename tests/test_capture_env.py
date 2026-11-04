import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch
import subprocess

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("capture_env", ROOT / "scripts/capture_env.py")
capture_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture_env)


class CaptureEnvTests(unittest.TestCase):
    def test_missing_command(self):
        with patch.object(capture_env.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(capture_env.run_command(["missing"]), {"available": False})

    def test_timeout(self):
        with patch.object(capture_env.subprocess, "run", side_effect=subprocess.TimeoutExpired("cmd", 15)):
            self.assertEqual(capture_env.run_command(["cmd"])["timeout_seconds"], 15)

    def test_error_diagnostics_are_not_captured(self):
        completed = subprocess.CompletedProcess(["cmd"], 1, stdout="private path", stderr="private detail")
        with patch.object(capture_env.subprocess, "run", return_value=completed):
            value = capture_env.run_command(["cmd"])
            self.assertNotIn("stdout", value)
            self.assertNotIn("stderr", value)


if __name__ == "__main__":
    unittest.main()
