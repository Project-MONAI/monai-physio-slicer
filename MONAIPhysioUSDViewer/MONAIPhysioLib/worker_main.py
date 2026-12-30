"""Entry point shared by the worker scripts that the modules run in PythonSlicer."""

from __future__ import annotations

import atexit
import gc
import os
import sys
import traceback
from collections.abc import Callable

# The environment variable with which VTK on Windows prints its report of
# objects alive at exit (vtkDebugLeaks) to the error output instead of
# showing it in a message box.
LEAK_REPORT_TO_OUTPUT = "DASHBOARD_TEST_FROM_CTEST"


def stop_joblib_workers() -> None:
    """Stop joblib's worker processes, as normal interpreter exit would.

    TotalSegmentator resamples with joblib's process pool, whose idle workers
    would otherwise outlive this process for up to 5 minutes, keeping its
    output open.
    """
    reusable = sys.modules.get("joblib.externals.loky.reusable_executor")
    # loky keeps its one reusable executor in this module global.
    executor = getattr(reusable, "_executor", None)
    if executor is None:
        return
    terminate = getattr(executor, "terminate", None)
    if terminate is not None:  # joblib's executor, which also removes its folders
        terminate()
    else:
        executor.shutdown(wait=True)


def print_error() -> None:
    """Print the traceback, which raises an error itself once Slicer is gone."""
    try:
        traceback.print_exc()
    except OSError:
        pass


def run_worker(main: Callable[[], None]) -> None:
    """Run main, print any error, and exit without interpreter teardown.

    Joining threads and tearing down modules are skipped because background
    threads from heavy dependencies can keep the process (and the Slicer GUI)
    waiting. The rest of a normal exit still happens: joblib's workers are
    stopped and the atexit hooks run (joblib removes its temporary folders
    there; without them its resource tracker warns about leaked folders).
    The error and the frames it references are released and garbage is
    collected, so their VTK objects are deleted: Slicer's VTK reports objects
    still alive at exit in a "vtkDebugLeaks has detected LEAKS!" dialog.

    That dialog waits for a click, in a worker that has no one watching: the
    process then never exits, and the module shows the run as busy (seen
    with the 3D aortic flow step, which leaves one VTK array alive). So VTK
    is told to print the report instead (LEAK_REPORT_TO_OUTPUT), in this
    process and those it starts.

    Once Slicer is gone, nothing reads the worker's output, and printing raises
    an error, also in this function. The rest is still done.
    """
    os.environ.setdefault(LEAK_REPORT_TO_OUTPUT, "1")
    code = 0
    try:
        try:
            main()
        except SystemExit as error:  # argparse usage errors and --help
            code = error.code if isinstance(error.code, int) else int(bool(error.code))
        except BaseException:  # noqa: BLE001 - every failure is reported, then exit 1
            code = 1
            print_error()
        try:
            stop_joblib_workers()
        except Exception:  # noqa: BLE001 - cleanup must not change the exit status
            print_error()
        atexit._run_exitfuncs()  # prints, rather than raises, a hook's error
        gc.collect()
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code)
