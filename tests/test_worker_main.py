# SPDX-License-Identifier: Apache-2.0
"""Exit codes and error output of the shared worker entry point."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / "MONAIPhysioUSDViewer/MONAIPhysioLib"


def run_worker(body: str) -> subprocess.CompletedProcess[str]:
    """Run run_worker(main) in a new interpreter, as the modules start workers."""
    script = (
        f"import sys\nsys.path.insert(0, {str(LIBRARY)!r})\n"
        "from worker_main import run_worker\n"
        f"def main():\n    {body}\n"
        "run_worker(main)\n"
        "print('not reached')\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        timeout=60, check=False,
    )


class WorkerMainTests(unittest.TestCase):
    def test_success_exits_zero(self) -> None:
        result = run_worker("print('done')")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "done\n")

    def test_error_prints_traceback_and_exits_one(self) -> None:
        result = run_worker("raise RuntimeError('boom')")
        self.assertEqual(result.returncode, 1)
        self.assertIn("RuntimeError: boom", result.stderr)
        self.assertNotIn("not reached", result.stdout)

    def test_system_exit_keeps_its_code(self) -> None:
        result = run_worker("sys.exit(3)")
        self.assertEqual(result.returncode, 3)
        self.assertNotIn("Traceback", result.stderr)

    def test_atexit_hooks_run(self) -> None:
        result = run_worker("import atexit; atexit.register(print, 'hook ran')")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "hook ran\n")

    def test_exits_at_once_when_nothing_reads_its_output(self) -> None:
        # A thread that goes on would keep an interpreter that exits normally.
        script = (
            "import atexit, sys, threading, time\n"
            f"sys.path.insert(0, {str(LIBRARY)!r})\n"
            "from worker_main import run_worker\n"
            "def main():\n"
            "    atexit.register(open(sys.argv[1], 'w').write, 'hook ran')\n"
            "    threading.Thread(target=time.sleep, args=(60,)).start()\n"
            "    sys.stdin.read()\n"
            "    print('nobody reads this', flush=True)\n"
            "run_worker(main)\n"
        )
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        hook = Path(folder.name) / "hook.txt"
        process = subprocess.Popen(
            [sys.executable, "-c", script, str(hook)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        self.addCleanup(process.kill)
        process.stdout.close()  # as when Slicer is gone
        process.stdin.close()  # lets main go on
        self.assertEqual(process.wait(timeout=30), 1)
        self.assertEqual(hook.read_text(), "hook ran")

    @unittest.skipUnless(importlib.util.find_spec("joblib"), "needs joblib")
    def test_joblib_workers_and_folders_are_cleaned_up(self) -> None:
        # As in TotalSegmentator's resampling: a process pool given an array
        # large enough to be passed through a temporary memory-mapped folder.
        # Idle workers left running would hold the output open past the
        # timeout, and unremoved folders make joblib's resource tracker warn.
        result = run_worker(
            "import numpy as np; from joblib import Parallel, delayed; "
            "a = np.ones((128, 128, 128)); "
            "print(sum(Parallel(n_jobs=2)(delayed(np.sum)(a) for _ in range(4))))"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(float(result.stdout), 4.0 * 128**3)
        self.assertNotIn("resource_tracker", result.stderr)


if __name__ == "__main__":
    unittest.main()
