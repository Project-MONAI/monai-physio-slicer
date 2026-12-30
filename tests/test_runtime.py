# SPDX-License-Identifier: Apache-2.0
"""Test interpreter selection and package protection without changing Python."""

import contextlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import numpy as np
import vtk


path = (
    Path(__file__).resolve().parents[1]
    / "MONAIPhysioUSDViewer/MONAIPhysioLib/runtime.py"
)
spec = importlib.util.spec_from_file_location("extension_runtime", path)
assert spec is not None and spec.loader is not None
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class RuntimeTests(unittest.TestCase):
    def test_monai_physio_version_check(self) -> None:
        def installed(version):
            def lookup(name):
                if version is None:
                    raise runtime.importlib.metadata.PackageNotFoundError(name)
                return version
            return patch.object(runtime.importlib.metadata, "version", lookup)

        self.assertEqual(runtime.REQUIREMENT, "monai-physio==2026.12.1")
        for version, problem in (
            (None, "not installed"),
            ("2026.9.1", "2026.9.1 is installed"),
            ("2026.11.3", "2026.11.3 is installed"),
            ("2026.12.0", "2026.12.0 is installed"),
            ("2026.12.1", None),
            ("2026.12.2", "2026.12.2 is installed"),
            ("2027.1.0", "2027.1.0 is installed"),
        ):
            with self.subTest(version=version), installed(version):
                result = runtime.monai_physio_problem()
                if problem is None:
                    self.assertIsNone(result)
                else:
                    self.assertIn(problem, result)

    def test_finds_python_slicer_without_external_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            (home / "bin").mkdir()
            name = "PythonSlicer.exe" if sys.platform == "win32" else "PythonSlicer"
            executable = home / "bin" / name
            executable.touch()
            app = types.SimpleNamespace(
                slicerHome=str(home), applicationDirPath=lambda: str(home)
            )
            with patch.dict(sys.modules, {"slicer": types.SimpleNamespace(app=app)}):
                self.assertEqual(runtime.python_slicer(), executable)
                executable.unlink()
                with self.assertRaises(FileNotFoundError):
                    runtime.python_slicer()

    def test_constraints_preserve_existing_versions(self) -> None:
        versions = {"numpy": np.__version__, "vtk": vtk.vtkVersion.GetVTKVersion()}

        def version(name: str) -> str:
            if name in versions:
                return versions[name]
            raise runtime.importlib.metadata.PackageNotFoundError(name)

        with patch.object(runtime.importlib.metadata, "version", side_effect=version):
            self.assertEqual(runtime.bundled_constraints(), [
                f"numpy=={np.__version__}",
                f"vtk=={vtk.vtkVersion.GetVTKVersion()}",
                "torch<2.16",
            ])
            versions["torch"] = "2.14.1+cu132"
            self.assertIn("torch==2.14.1+cu132", runtime.bundled_constraints())
            versions["torch"] = "2.16.0+cu132"
            with self.assertRaisesRegex(RuntimeError, "below 2.16"):
                runtime.bundled_constraints()

    def test_offered_torch_builds_are_below_the_limit(self) -> None:
        limit = tuple(map(int, runtime.TORCH_LIMIT.split(".")))
        for build in runtime.TORCH_BUILDS:
            self.assertLess(tuple(map(int, build.split("."))), limit)

    def test_missing_distribution_metadata_blocks_setup(self) -> None:
        with patch.object(
            runtime.importlib.metadata, "version",
            side_effect=runtime.importlib.metadata.PackageNotFoundError,
        ):
            with self.assertRaisesRegex(RuntimeError, "cannot protect"):
                runtime.bundled_constraints()

    def test_conflicting_loaded_version_blocks_setup(self) -> None:
        with patch.object(runtime.importlib.metadata, "version", return_value="0.0"):
            with self.assertRaisesRegex(RuntimeError, "differs from pip metadata"):
                runtime.bundled_constraints()

    def test_antspyx_is_installed_without_its_numpy_pin(self) -> None:
        metadata = {
            "monai-physio": [
                "numpy>=1.24", "scipy>=1.10.0", "antspyx>=0.6.1",
                "pytest>=7; extra == 'dev'", "pywin32; sys_platform == 'nowhere'",
            ],
            "antspyx": ["pandas", "numpy<2.4.0", "scipy<1.16", "webcolors>=1"],
        }
        calls: list = []

        def requires(name):
            return metadata[name]

        with patch.object(runtime.importlib.metadata, "requires", requires):
            self.assertEqual(
                runtime.requirements_of("monai-physio", skip=("antspyx",)),
                ["numpy>=1.24", "scipy>=1.10.0"],
            )
            self.assertEqual(
                runtime.requirements_of("antspyx", unpin=("numpy", "scipy")),
                ["pandas", "numpy", "scipy", "webcolors>=1"],
            )
            runtime.install_monai_physio(Path("c.txt"), calls.append)

        constraints = ["-c", "c.txt"]
        self.assertEqual(calls, [
            [*constraints, runtime.REQUIREMENT, "--no-deps"],
            [*constraints, "numpy>=1.24", "scipy>=1.10.0"],
            [*constraints, "antspyx>=0.6.1", "--no-deps"],
            [*constraints, "pandas", "numpy", "scipy", "webcolors>=1"],
        ])
        # No step may hand pip the antspyx pins that conflict with Slicer.
        self.assertFalse(any("<2.4" in a or "<1.16" in a for c in calls for a in c))

    def test_testing_mode_never_installs(self) -> None:
        app = types.SimpleNamespace(testingEnabled=lambda: True)
        with patch.dict(sys.modules, {"slicer": types.SimpleNamespace(app=app)}):
            with patch.object(runtime, "bundled_constraints") as constraints:
                self.assertFalse(runtime.ensure_native_dependencies())
                constraints.assert_not_called()

    def run_setup(self, torch: Optional[str], flow: bool, answer: bool = True):
        """Run setup with a fake Slicer; return pip's calls and the questions."""
        calls: list = []
        questions: list = []

        def confirm(text: str, windowTitle: str) -> bool:
            questions.append(text)
            return answer

        util = types.SimpleNamespace(
            pip_install=lambda args: calls.append(args[2:]),
            confirmYesNoDisplay=confirm,
        )
        slicer = types.SimpleNamespace(
            app=types.SimpleNamespace(testingEnabled=lambda: False), util=util
        )
        requires = {
            "monai-physio": [
                "scipy", "scikit-image>=0.26.0; extra == 'aorta'",
                "monai-physio[netgen]; extra == 'aorta'",
                "netgen-mesher; extra == 'netgen'", "pytest; extra == 'dev'",
            ],
            "antspyx": [],
        }
        with patch.dict(sys.modules, {"slicer": slicer}), patch.object(
            runtime, "installed_torch", return_value=torch
        ), patch.object(runtime, "install_torch_scatter"), patch.object(
            runtime, "bundled_constraints", return_value=["numpy==2"]
        ), patch.object(
            runtime.importlib.metadata, "requires", side_effect=requires.get
        ):
            done = runtime.ensure_native_dependencies(
                None, log=lambda m: None, flow=flow
            )
        self.assertEqual(done, answer)
        return calls, questions

    def test_flow_setup_asks_once_and_adds_the_flow_packages(self) -> None:
        plain, _ = self.run_setup("2.14.1+cu132", flow=False)
        for torch, cudss in (
            ("2.14.1+cu132", "nvidia-cudss-cu13"), ("2.12.1+cu126", "nvidia-cudss-cu12"),
        ):
            with self.subTest(torch=torch):
                calls, questions = self.run_setup(torch, flow=True)
                self.assertEqual(calls[:-1], plain)
                self.assertEqual(
                    calls[-1], ["scikit-image>=0.26.0", "netgen-mesher", cudss]
                )
                self.assertEqual(len(questions), 1)
                self.assertIn("LGPL-2.1", questions[0])
        calls, _ = self.run_setup("2.14.1+cu132", flow=True, answer=False)
        self.assertEqual(calls, [])

    def test_setup_updates_another_monai_physio(self) -> None:
        def installed(version: Optional[str]):
            def lookup(name: str) -> str:
                if name != "monai-physio":
                    return "1.0"
                if version is None:
                    raise runtime.importlib.metadata.PackageNotFoundError(name)
                return version
            return patch.object(runtime.importlib.metadata, "version", lookup)

        for flow in (False, True):
            with self.subTest(flow=flow), installed("2026.12.0"):
                calls, (question,) = self.run_setup("2.14.1+cu132", flow=flow)
                self.assertEqual(calls[0], ["monai-physio==2026.12.1", "--no-deps"])
                self.assertIn("2026.12.0 is updated to 2026.12.1", question)
        for version in (None, "2026.12.1"):
            with self.subTest(version=version), installed(version):
                _, (question,) = self.run_setup("2.14.1+cu132", flow=False)
                self.assertNotIn("is updated to", question)

    def test_flow_setup_needs_a_cuda_build_before_installing(self) -> None:
        for torch in (None, "2.14.1+cpu", "2.14.1"):
            with self.subTest(torch=torch):
                with self.assertRaisesRegex(RuntimeError, "not a CUDA 12 or 13"):
                    self.run_setup(torch, flow=True)


class ViewerTests(unittest.TestCase):
    """The USD viewer's packages and its process, with a stand-in for Slicer."""

    REQUIRES = [
        "usd-core>=26.11",
        "newton<1.10,>=1.9.0; extra == 'view'",
        "imgui-bundle>=1.93.0; extra == 'view'",
        "monai-physio[view]; extra == 'view-rtx'",
        "newton[rtx]<1.10,>=1.9.0; extra == 'view-rtx'",
    ]

    def setUp(self) -> None:
        self.versions = {
            "monai-physio": runtime.MONAI_PHYSIO_VERSION, "usd-core": "26.11", "imgui-bundle": "1.92.0",
            "numpy": np.__version__, "vtk": vtk.vtkVersion.GetVTKVersion(),
        }

        def version(name: str) -> str:
            if name in self.versions:
                return self.versions[name]
            raise runtime.importlib.metadata.PackageNotFoundError(name)

        self.installed: list = []
        util = types.SimpleNamespace(
            pip_install=self.installed.append,
            confirmYesNoDisplay=lambda text, **kwargs: self.answer,
            startupEnvironment=lambda: dict(os.environ, FROM_SLICER="yes"),
            WaitCursor=contextlib.nullcontext,
        )
        self.answer = True
        app = types.SimpleNamespace(
            testingEnabled=lambda: False, temporaryPath=tempfile.gettempdir(),
            processEvents=lambda flags: None,
        )
        slicer = types.SimpleNamespace(app=app, util=util)
        qt = types.SimpleNamespace(
            QEventLoop=types.SimpleNamespace(ExcludeUserInputEvents=1)
        )
        for patcher in (
            patch.dict(sys.modules, {"slicer": slicer, "qt": qt}),
            patch.object(runtime.importlib.metadata, "version", version),
            patch.object(
                runtime.importlib.metadata, "requires", lambda name: self.REQUIRES
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_missing_packages_are_named(self) -> None:
        self.assertRegex(
            runtime.view_dependency_problem() or "",
            r"needs newton<1.10,>=1.9.0, imgui-bundle>=1.93.0\. Click 'Set up",
        )
        self.versions.update({"newton": "1.9.0", "imgui-bundle": "1.93.101"})
        self.assertIsNone(runtime.view_dependency_problem())

    def test_setup_adds_the_viewer_packages(self) -> None:
        self.versions["torch-scatter"] = "2.1.2"
        with patch.object(runtime, "install_monai_physio"), patch.object(
            runtime, "prepare_viewer"
        ):
            self.assertTrue(runtime.ensure_native_dependencies(log=lambda m: None))
            self.assertEqual(self.installed, [])
            self.assertTrue(
                runtime.ensure_native_dependencies(log=lambda m: None, view=True)
            )
        (arguments,) = self.installed
        self.assertEqual(
            (arguments[0], arguments[2:]),
            ("-c", ["newton<1.10,>=1.9.0", "imgui-bundle>=1.93.0"]),
        )

    def set_up_viewer(self, code: str, **options: bool) -> tuple[bool, list, list]:
        """Run setup with a Python program in place of the viewer's command.

        Returns setup's answer, its log, and the commands that were started with
        the number of pip runs before each."""
        self.versions["torch-scatter"] = "2.1.2"
        popen = runtime.subprocess.Popen
        started: list = []
        messages: list = []

        def start(command: list, **kwargs):
            started.append((command[1:], len(self.installed)))
            return popen([sys.executable, "-c", code], **kwargs)

        with patch.object(runtime, "install_monai_physio"), patch.object(
            runtime, "python_slicer", lambda: Path(sys.executable)
        ), patch.object(runtime.subprocess, "Popen", start):
            done = runtime.ensure_native_dependencies(log=messages.append, **options)
        return done, messages, started

    def test_setup_prepares_the_viewer_after_installing(self) -> None:
        done, messages, started = self.set_up_viewer("print('Compiled')", view=True)
        self.assertTrue(done)
        self.assertEqual(
            started, [(["-u", "-m", "monai_physio.cli.view", "--prepare"], 1)]
        )
        self.assertEqual(messages[-1], "The USD viewer is prepared.")

    def test_setup_survives_a_failed_preparation(self) -> None:
        done, messages, started = self.set_up_viewer(
            "import sys; print('Error: no CUDA GPU'); sys.exit(1)", view=True
        )
        self.assertTrue(done)
        self.assertEqual(len(started), 1)
        self.assertRegex(messages[-1], "could not be prepared.*Error: no CUDA GPU")
        with patch.object(
            runtime, "start_preparation", side_effect=FileNotFoundError("no Python")
        ):
            done, messages, _ = self.set_up_viewer("", view=True)
        self.assertTrue(done)
        self.assertRegex(messages[-1], "could not be prepared.*no Python")

    def test_nothing_is_prepared_without_the_viewer_or_consent(self) -> None:
        done, _, started = self.set_up_viewer("")
        self.assertEqual((done, started), (True, []))
        self.answer = False
        done, _, started = self.set_up_viewer("", view=True)
        self.assertEqual((done, started, self.installed), (False, [], []))

    def test_another_monai_physio_is_refused(self) -> None:
        self.versions["monai-physio"] = "2026.12.0"
        self.assertIn("2026.12.0 is installed", runtime.view_dependency_problem())

    def test_the_viewer_is_a_process_that_writes_to_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            runtime, "python_slicer", lambda: Path(sys.executable)
        ), patch.object(
            runtime.subprocess, "Popen", wraps=runtime.subprocess.Popen
        ) as popen:
            log = Path(directory) / "view.log"
            # Whether or not monai-physio is installed, a missing file fails.
            with open(log, "wb") as output:
                process = runtime.start_viewer(Path(directory) / "none.usd", output)
            self.assertNotEqual(process.wait(timeout=120), 0)
            self.assertTrue(log.read_text(encoding="utf-8").strip())
        (command,), options = popen.call_args
        self.assertEqual(
            command[1:],
            ["-u", "-m", "monai_physio.cli.view",
             str((Path(directory) / "none.usd").resolve()), "--play"],
        )
        self.assertEqual(options["env"]["FROM_SLICER"], "yes")
        self.assertEqual(options["cwd"], tempfile.gettempdir())


@unittest.skipUnless(importlib.util.find_spec("psutil"), "needs psutil")
class KillWorkerTests(unittest.TestCase):
    """A worker is the child of a launcher, and can have children of its own."""

    # Each process starts the next one, says so, and waits.
    CHAIN = (
        "import subprocess, sys, time\n"
        "depth = int(sys.argv[1])\n"
        "if depth:\n"
        "    subprocess.Popen([sys.executable, '-c', sys.argv[2], str(depth - 1),\n"
        "                      sys.argv[2]])\n"
        "else:\n"
        "    print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )

    @staticmethod
    def runs(process: Any) -> bool:
        """Whether it runs; an ended one can remain as a zombie."""
        return process.is_running() and process.status() != "zombie"

    def test_the_processes_below_the_launcher_end_too(self) -> None:
        import psutil

        launcher = subprocess.Popen(
            [sys.executable, "-c", self.CHAIN, "2", self.CHAIN],
            stdout=subprocess.PIPE,
        )
        self.addCleanup(launcher.stdout.close)
        self.addCleanup(launcher.wait)
        self.addCleanup(launcher.kill)
        self.assertEqual(launcher.stdout.readline().strip(), b"ready")
        below = psutil.Process(launcher.pid).children(recursive=True)
        self.assertGreaterEqual(len(below), 2)
        for process in below:
            self.addCleanup(lambda p=process: p.is_running() and p.kill())
        runtime.kill_worker(
            types.SimpleNamespace(processId=lambda: launcher.pid, kill=launcher.kill)
        )
        self.assertNotEqual(launcher.wait(timeout=10), 0)
        self.assertEqual([p for p in below if self.runs(p)], [])

    def test_no_process_is_started_while_they_are_listed(self) -> None:
        import psutil

        # Starts a process when it is told to.
        launcher = subprocess.Popen(
            [sys.executable, "-c",
             "import subprocess, sys, time\n"
             "print('ready', flush=True)\n"
             "sys.stdin.readline()\n"
             "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])\n"
             "time.sleep(60)\n"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        for cleanup in (
            launcher.stdin.close, launcher.stdout.close, launcher.wait, launcher.kill
        ):
            self.addCleanup(cleanup)
        self.assertEqual(launcher.stdout.readline().strip(), b"ready")
        list_children = psutil.Process.children
        top = psutil.Process(launcher.pid)
        started = []

        def children(process: psutil.Process, *args, **kwargs) -> list:
            """List them, and then let the launcher start one more, if it can."""
            found = list_children(process, *args, **kwargs)
            if process == top:
                before = list_children(top, recursive=True)
                launcher.stdin.write(b"\n")
                launcher.stdin.flush()
                end = time.monotonic() + 1
                while not started and time.monotonic() < end:
                    time.sleep(0.05)
                    started.extend(set(list_children(top, recursive=True)) - set(before))
            return found

        with patch.object(psutil.Process, "children", children):
            runtime.kill_worker(types.SimpleNamespace(
                processId=lambda: launcher.pid, kill=launcher.kill
            ))
        left = [p for p in started if self.runs(p)]
        for process in left:
            process.kill()
        self.assertEqual(left, [])

    def test_the_launcher_is_killed_without_psutil(self) -> None:
        killed = []
        with patch.dict(sys.modules, {"psutil": None}):
            runtime.kill_worker(types.SimpleNamespace(kill=lambda: killed.append(1)))
        self.assertEqual(killed, [1])

    def test_nothing_else_is_killed_when_no_process_runs(self) -> None:
        import psutil

        killed = []
        with patch.object(psutil.Process, "kill", lambda p: killed.append(p)):
            runtime.kill_worker(
                types.SimpleNamespace(processId=lambda: 0, kill=lambda: None)
            )
            ended = subprocess.Popen([sys.executable, "-c", ""])
            ended.wait()
            runtime.kill_worker(
                types.SimpleNamespace(processId=lambda: ended.pid, kill=lambda: None)
            )
        self.assertEqual(killed, [])


class TorchChoiceTests(unittest.TestCase):
    """PyTorch menu entries and the install commands they produce."""

    def fake_slicer(self) -> tuple[types.SimpleNamespace, list]:
        calls: list = []
        util = types.SimpleNamespace(
            pip_install=lambda args: calls.append(("pip", list(args))),
            _executePythonModule=lambda m, args: calls.append((m, list(args))),
        )
        return types.SimpleNamespace(util=util), calls

    def test_choices_mark_blackwell_and_missing_scatter_wheels(self) -> None:
        choices = dict((build, label) for label, build in runtime.torch_choices())
        self.assertIn("2.11.0+cu128", choices)
        self.assertIn("Blackwell", choices["2.11.0+cu128"])
        self.assertNotIn("torch-scatter", choices["2.11.0+cu128"])
        # Neither PyG nor this extension's release has a wheel for these.
        self.assertIn("no prebuilt torch-scatter", choices["2.11.0+cu130"])
        self.assertTrue(runtime.has_torch_scatter_wheel("2.12.1+cu126"))
        with self.assertRaises(ValueError):
            runtime._torch_install_arguments("2.12.1+cu128")

    def test_release_wheels_fill_pyg_gaps_on_windows_cp312(self) -> None:
        with patch.object(runtime.sys, "platform", "win32"), patch.object(
            runtime.sys, "version_info", (3, 12, 10)
        ):
            self.assertEqual(
                runtime.release_torch_scatter_wheel("2.14.1+cu132"),
                f"{runtime.RELEASE_URL}/"
                "torch_scatter-2.1.2+pt214cu132-cp312-cp312-win_amd64.whl",
            )
            self.assertIsNone(runtime.release_torch_scatter_wheel("2.11.0+cu130"))
            self.assertTrue(runtime.has_torch_scatter_wheel("2.13.0+cpu"))
            slicer, calls = self.fake_slicer()
            with patch.dict(sys.modules, {"slicer": slicer}):
                self.assertTrue(runtime.install_torch_scatter(
                    "2.14.1+cu132", force=True, log=lambda m: None
                ))
            (_, args), = calls
            self.assertTrue(args[0].endswith("+pt214cu132-cp312-cp312-win_amd64.whl"))
            self.assertIn("--force-reinstall", args)
        with patch.object(runtime.sys, "platform", "linux"):
            self.assertIsNone(runtime.release_torch_scatter_wheel("2.14.1+cu132"))
            self.assertFalse(runtime.has_torch_scatter_wheel("2.14.1+cu132"))

    def test_pip_fallback_forces_then_fills_dependencies(self) -> None:
        slicer, calls = self.fake_slicer()
        modules = {"slicer": slicer, "PyTorchUtils": None}
        with patch.dict(sys.modules, modules):
            sys.modules.pop("torch", None)
            runtime.install_torch("2.11.0+cu128", log=lambda m: None)
        forced, filled, scatter = (args for _, args in calls)
        self.assertEqual(forced[:2], ["torch==2.11.0+cu128", "torchvision==0.26.0+cu128"])
        for flag in ("--force-reinstall", "--no-cache-dir", "--no-deps"):
            self.assertIn(flag, forced)
            self.assertNotIn(flag, filled)
        self.assertIn("https://download.pytorch.org/whl/cu128", forced)
        self.assertIn("https://data.pyg.org/whl/torch-2.11.0+cu128.html", scatter)

    def test_pytorch_extension_installs_with_light_the_torch(self) -> None:
        slicer, calls = self.fake_slicer()
        extension = types.SimpleNamespace(PyTorchUtilsLogic=lambda: types.SimpleNamespace(
            _installLightTheTorch=lambda: None
        ))
        ltt = types.ModuleType("light_the_torch")
        modules = {"slicer": slicer, "PyTorchUtils": extension,
                   "light_the_torch": ltt, "light_the_torch._patch": ltt}
        with patch.dict(sys.modules, modules):
            sys.modules.pop("torch", None)
            runtime.install_torch("2.12.1+cpu", log=lambda m: None)
        (m1, forced), (m2, filled), (pip, scatter) = calls
        self.assertEqual((m1, m2, pip), ("light_the_torch", "light_the_torch", "pip"))
        self.assertEqual(forced[:3], ["install", "torch==2.12.1", "torchvision==0.27.1"])
        self.assertIn("--pytorch-computation-backend=cpu", forced)
        self.assertIn("--force-reinstall", forced)
        self.assertNotIn("--force-reinstall", filled)
        # data.pyg.org names pages by minor version.
        self.assertIn("https://data.pyg.org/whl/torch-2.12.0+cpu.html", scatter)

    def test_loaded_torch_blocks_replacement(self) -> None:
        slicer, calls = self.fake_slicer()
        with patch.dict(sys.modules, {"slicer": slicer, "torch": types.ModuleType("torch")}):
            with self.assertRaisesRegex(RuntimeError, "already loaded"):
                runtime.install_torch("2.11.0+cu128")
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
