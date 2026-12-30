# SPDX-License-Identifier: Apache-2.0
"""Aortic flow worker: step scheduling, labels, inflow, flow and Slicer views."""

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import motion_network_stub as stub

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "MONAIPhysioUSDViewer/MONAIPhysioLib"
sys.path.insert(0, str(LIB))
sys.path.insert(0, str(LIB.parent))
spec = importlib.util.spec_from_file_location("aorta_flow_worker", LIB / "aorta_flow_worker.py")
assert spec is not None and spec.loader is not None
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
import aorta_flow_views as views  # noqa: E402

HAS_CUDA = False
if importlib.util.find_spec("torch"):
    import torch

    HAS_CUDA = torch.cuda.is_available()
HAS_AORTA = all(importlib.util.find_spec(n) for n in ("skimage", "netgen", "warp"))


def reference_lv_volumes(frames: int) -> "list[float]":
    """One beat of Tutorials 19-21's reference LV volume curve
    (parameters_chest_3d_ct.reference_lv_volumes_ml): 72 to 40.5 mL."""
    import numpy as np

    phase_knots = np.array([0.0, 0.09, 0.45, 0.57, 0.81, 0.90, 1.0])
    volume_knots = np.array([72.0, 72.0, 40.5, 40.5, 64.0, 64.0, 72.0])
    phase = np.arange(frames) / frames
    segment = np.searchsorted(phase_knots, phase, side="right") - 1
    start, end = phase_knots[segment], phase_knots[segment + 1]
    blend = (1.0 - np.cos(np.pi * (phase - start) / (end - start))) / 2.0
    low, high = volume_knots[segment], volume_knots[segment + 1]
    return list(low + (high - low) * blend)


class SchedulingTests(unittest.TestCase):
    def arguments(self, image: Path, out: Path, *extra: str) -> list[str]:
        return ["--image", str(image), "--name", "Chest", "--weights-dir", "w",
                "--output-dir", str(out), *extra]

    def run_main(self, argv: list[str]) -> list[str]:
        """Run main with every step stubbed: each writes its outputs."""
        ran: list[str] = []

        def child(step: str, child_argv: list[str]) -> None:
            ran.append(step)
            model = (child_argv[child_argv.index("--model") + 1]
                     if "--model" in child_argv else "1d")
            layout = worker.Layout(Path(argv[argv.index("--output-dir") + 1]),
                                   "Chest", model)
            for path in layout.outputs(step):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")

        with patch.object(worker, "run_step_in_child", side_effect=child), patch.object(
            worker, "collect_result", return_value={}
        ), contextlib.redirect_stdout(io.StringIO()):
            worker.main(argv)
        return ran

    def test_reuse_reruns_only_changed_steps_and_their_dependents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / "ct.nrrd", Path(tmp) / "out"
            image.write_bytes(b"ct")
            base = self.arguments(image, out, "--reuse")
            self.assertEqual(self.run_main(base), list(worker.STEPS))
            self.assertTrue((out / "result.json").exists())
            # Nothing changed: nothing runs.
            self.assertEqual(self.run_main(base), [])
            # Another flow model: only the flow.
            self.assertEqual(self.run_main(base + ["--model", "fsi"]), ["flow"])
            # New pressures: only the flow of that model.
            self.assertEqual(
                self.run_main(base + ["--model", "fsi", "--systolic", "120"]), ["flow"]
            )
            # A new heart rate: the heart and everything after it. The default
            # segmenters take the aorta from the heart step's labels.
            self.assertEqual(
                self.run_main(base + ["--model", "fsi", "--systolic", "120",
                                      "--heart-rate", "70"]),
                ["heart", "inflow", "aorta", "flow"],
            )
            # A missing output reruns its step and those that read it.
            (out / "inflow" / "inflow.json").unlink()
            self.assertEqual(
                self.run_main(base + ["--model", "fsi", "--systolic", "120",
                                      "--heart-rate", "70"]),
                ["inflow", "flow"],
            )
            # Older Slicer views rerun the flow alone.
            with patch.object(worker, "VIEWS_VERSION", worker.VIEWS_VERSION + 1):
                self.assertEqual(
                    self.run_main(base + ["--model", "fsi", "--systolic", "120",
                                          "--heart-rate", "70"]),
                    ["flow"],
                )
            # Without --reuse every step runs.
            self.assertEqual(self.run_main(base[:-1]), list(worker.STEPS))

            # A changed CT reruns everything.
            image.write_bytes(b"another ct")
            self.assertEqual(self.run_main(base), list(worker.STEPS))
    def step_process(self, code: str, grace_s: float = 1.0) -> tuple[str, float]:
        """Run code as a step's child process: its passed-on output and the
        seconds wait_for_step took."""
        import time

        out = io.StringIO()
        start = time.monotonic()
        with contextlib.redirect_stdout(out):
            worker.wait_for_step([sys.executable, "-u", "-c", code], "flow", grace_s)
        return out.getvalue(), time.monotonic() - start

    def test_a_finished_step_does_not_wait_for_its_process(self) -> None:
        done = f"print('written', flush=True); print({worker.STEP_DONE!r}, flush=True)"
        # A process that exits: its output is passed on, without the marker.
        out, _ = self.step_process(done)
        self.assertEqual(out.split(), ["written"])
        # One that finishes its step but does not exit is stopped after the
        # grace period.
        out, seconds = self.step_process(done + "; import time; time.sleep(120)")
        self.assertIn("finished, but its process", out)
        self.assertIn("it was stopped", out)
        self.assertLess(seconds, 30.0)
        # One that cannot be stopped is left behind.
        import subprocess

        left: list[subprocess.Popen] = []

        def no_kill(process: subprocess.Popen) -> None:
            left.append(process)
            raise PermissionError("access denied")

        with patch.object(subprocess.Popen, "kill", no_kill):
            out, seconds = self.step_process(done + "; import time; time.sleep(120)")
        self.assertIn("could not be stopped", out)
        self.assertLess(seconds, 30.0)
        for process in left:
            process.terminate()
            process.wait(timeout=10.0)
            process.stdout.close()
        # A failure, also after the step finished, is an error; a process
        # still working is waited for beyond the grace period.
        with self.assertRaisesRegex(RuntimeError, "exit code 3"):
            self.step_process("import sys; sys.exit(3)")
        with self.assertRaisesRegex(RuntimeError, "exit code 4"):
            self.step_process(done + "; import sys; sys.exit(4)")
        out, seconds = self.step_process(
            "import time; time.sleep(3); print('late', flush=True)", grace_s=0.5
        )
        self.assertEqual(out.split(), ["late"])
        self.assertGreater(seconds, 2.5)

    def test_separate_aorta_segmenter_does_not_follow_the_heart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / "ct.nrrd", Path(tmp) / "out"
            image.write_bytes(b"ct")
            base = self.arguments(image, out, "--reuse", "--aorta-segmenter", "nvsegment")
            self.run_main(base)
            self.assertEqual(
                self.run_main(base + ["--heart-rate", "70"]), ["heart", "inflow", "flow"]
            )

    def test_failed_step_is_not_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / "ct.nrrd", Path(tmp) / "out"
            image.write_bytes(b"ct")
            with patch.object(
                worker, "run_step_in_child", side_effect=RuntimeError("failed")
            ), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                worker.main(self.arguments(image, out, "--reuse"))
            self.assertEqual(json.loads((out / "steps.json").read_text()), {})

    def test_argument_checks(self) -> None:
        for bad in (["--diastolic", "120"], ["--heart-rate", "0"],
                    ["--model", "2d"], ["--aorta-segmenter", "simpleware"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                worker.main(["--image", "ct", "--weights-dir", "w",
                             "--output-dir", "o", *bad])
        with self.assertRaises(ValueError):
            worker.main(["--image", "ct", "--weights-dir", "w", "--output-dir", "o",
                         "--frames", "1"])

    def test_segmenter_lists_match_the_module(self) -> None:
        from MONAIPhysioLib.segmenters import AORTA_SEGMENTERS, HEART_SEGMENTERS

        self.assertEqual(tuple(k for k, _ in AORTA_SEGMENTERS), worker.AORTA_SEGMENTERS)
        self.assertEqual(tuple(k for k, _ in HEART_SEGMENTERS), worker.HEART_SEGMENTERS)


@unittest.skipUnless(stub.HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class LabelAndInflowTests(unittest.TestCase):
    def test_pascal_per_mmhg_matches_monai_physio(self) -> None:
        from monai_physio import ProcessFlowBoundaries

        self.assertEqual(views.MMHG_PA, ProcessFlowBoundaries.MMHG_PA)

    def test_aorta_labels_of_each_segmenter(self) -> None:
        import itk
        import numpy as np
        from monai_physio import SegmentChestTotalSegmentator, SegmentNVSegmentCTMRI

        for name, segmenter in (
            ("totalsegmentator", SegmentChestTotalSegmentator),
            ("nvsegment", SegmentNVSegmentCTMRI),
        ):
            taxonomy = segmenter(log_level=40).taxonomy
            names = worker.AORTA_NAMES[name]
            source = np.zeros((4, 4, 4), np.uint8)
            for i, organ in enumerate(names["aorta"]):
                source[0, 0, i] = taxonomy.label_id(organ)
            source[1, 0, 0] = taxonomy.label_id(names["BCT"])
            source[1, 1, 0] = taxonomy.label_id(names["LSA"])
            # Any other organ is dropped.
            used = {taxonomy.label_id(o) for o in names["aorta"]} | {
                taxonomy.label_id(names[b]) for b in worker.BRANCH_IDS}
            source[3, 3, 3] = next(i for i in range(1, 256) if i not in used)
            image = itk.image_from_array(source)
            image.SetSpacing([0.5, 0.5, 2.0])
            labels, branches = worker.aorta_labelmap(image, taxonomy, name)
            out = itk.array_from_image(labels)
            self.assertTrue(np.all(out[0, 0, : len(names["aorta"])] == worker.AORTA_ID))
            self.assertEqual((out[1, 0, 0], out[1, 1, 0], out[3, 3, 3]), (2, 4, 0))
            self.assertEqual(branches, ["BCT", "LSA"])
            self.assertEqual(tuple(labels.GetSpacing()), (0.5, 0.5, 2.0))
        # The licensed TotalSegmentator root label is part of the aorta.
        self.assertIn("highres_aorta", worker.AORTA_NAMES["totalsegmentator"]["aorta"])
        with self.assertRaisesRegex(RuntimeError, "no aorta"):
            worker.aorta_labelmap(
                itk.image_from_array(np.zeros((2, 2, 2), np.uint8)),
                SegmentNVSegmentCTMRI(log_level=40).taxonomy, "nvsegment",
            )

    def test_inflow_of_the_reference_curve(self) -> None:
        import numpy as np

        inflow = worker.lv_inflow_series(reference_lv_volumes(50), 60.0)
        self.assertAlmostEqual(inflow["interval_s"], 1.0 / 50)
        self.assertAlmostEqual(inflow["stroke_volume_ml"], 31.5, places=1)
        self.assertAlmostEqual(inflow["ejection_fraction"], 31.5 / 72.0, places=3)
        flow = np.asarray(inflow["inflow_m3_s"])
        volume = np.asarray(inflow["lv_volume_ml"])
        # Inflow only while the LV empties, and it carries the stroke volume.
        self.assertTrue(np.all(flow[np.roll(volume, -1) >= volume] == 0.0))
        self.assertAlmostEqual(flow.sum() * inflow["interval_s"] * 1e6, 31.5, places=1)

    def test_flow_frames_match_the_heart_phase(self) -> None:
        """The flow workflows evaluate the inflow at simulated time +
        inflow_start_s, so that sum is the time on the heartbeat's axis."""
        import numpy as np
        from monai_physio import ProcessFlowBoundaries
        from monai_physio.aorta import AortaFlowParameters

        inflow = worker.lv_inflow_series(reference_lv_volumes(50), 60.0)
        start_s = worker.inflow_start_s(inflow)
        # The simulation starts in the filling before the ejection, which
        # here wraps from the end of the series.
        self.assertLess(start_s, 0.0)
        self.assertGreater(start_s, -0.5)
        series, interval_s = np.asarray(inflow["inflow_m3_s"]), inflow["interval_s"]
        simulated = np.arange(0.0, 1.0, 0.005)
        flow = ProcessFlowBoundaries.inlet_flow(
            simulated + start_s, series, interval_s,
            AortaFlowParameters().inflow_smoothing_s,
        )[0]
        peak_phase = (start_s + simulated[np.argmax(flow)]) % 1.0
        # At the peak inflow the heart is in the fastest interval of its
        # ejection, not near its smallest volume.
        self.assertEqual(int(peak_phase / interval_s), int(np.argmax(series)))

    def test_inflow_step_warps_the_left_ventricle(self) -> None:
        import itk
        import numpy as np

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        layout = worker.Layout(root, "Chest", "1d")
        mesh = stub.write_fit(
            layout.heart, root / "ct.mha", "Chest_heart.json",
            "Chest_heart_ssm_surface.vtp", "Chest_heart_mask.mha",
        )
        # The LV (Simpleware id 1) is a sphere inside the heart wall (6).
        heart = itk.array_from_image(stub.sphere_mask()) > 0
        lv = itk.array_from_image(stub.sphere_mask(15.0)) > 0
        labels = np.where(heart, 6, 0).astype(np.uint8)
        labels[lv] = worker.LV_ID
        itk.imwrite(stub.on_grid(labels), str(layout.heart_labelmap))
        args = argparse.Namespace(weights_dir=root, name="Chest", heart_rate=60.0)
        # The heart shrinks by up to 6 mm over the beat (stages 0 to 0.98).
        with stub.radial_network(mesh, mm_per_stage=-6.0), contextlib.redirect_stdout(
            io.StringIO()
        ):
            worker.run_inflow(args, layout)
        inflow = json.loads(layout.inflow_json.read_text())
        volumes = np.asarray(inflow["lv_volume_ml"])
        self.assertEqual(len(volumes), worker.INFLOW_STAGES)
        # Stage 0 does not move: exactly the segmented LV's voxels.
        self.assertAlmostEqual(volumes[0], lv.sum() * stub.SPACING**3 / 1000.0)
        # The LV shrinks with the heart. Nearest-neighbor warps of a 15 mm
        # sphere on 5 mm voxels add or drop whole voxels, so the curve may
        # rise by a few voxels between stages, but by no more.
        self.assertLess(volumes[-1], 0.5 * volumes[0])
        self.assertLess(np.diff(volumes).max(), 0.1 * volumes[0])
        flow = np.asarray(inflow["inflow_m3_s"])
        self.assertGreater(flow.max(), 0.0)
        # Every warped LV is on the cropped grid around the heart, and the
        # stage surfaces were removed.
        self.assertEqual(len(list(layout.inflow.glob("*.vtp"))), 0)
        warped = itk.imread(inflow["lv_files"][0])
        self.assertLess(itk.size(warped)[0], stub.SIZE + 1)

    def test_inflow_needs_a_left_ventricle(self) -> None:
        import itk
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            layout = worker.Layout(Path(tmp), "Chest", "1d")
            layout.heart.mkdir()
            itk.imwrite(stub.on_grid(np.full((4, 4, 4), 6, np.uint8)),
                        str(layout.heart_labelmap))
            args = argparse.Namespace(weights_dir=Path(tmp), name="Chest",
                                      heart_rate=60.0)
            with self.assertRaisesRegex(RuntimeError, "no left ventricle"):
                worker.run_inflow(args, layout)

    @unittest.skipUnless(HAS_AORTA, "needs MONAI-Physio's aorta extra")
    def test_flow_workflows_take_the_tutorial_settings(self) -> None:
        from monai_physio.aorta import AortaFlowParameters

        parameters = AortaFlowParameters()
        one = worker.flow_workflow("1d", parameters, ["BCT", "LSA"])
        self.assertEqual(one.aorta_label_ids, (worker.AORTA_ID,))
        self.assertEqual(dict(one.branch_label_ids), {"BCT": 2, "LSA": 4})
        self.assertEqual(one.beats, 3)
        three = worker.flow_workflow("3d", parameters, [])
        self.assertEqual(
            (three.dt_s, three.element_size_mm, three.frame_interval_s),
            (0.005, 2.0, 0.03),
        )
        fsi = worker.flow_workflow("fsi", parameters, ["BCT"])
        self.assertEqual((fsi.dt_s, fsi.spacing_mm), (0.0025, 1.25))


def box_mesh(length: float = 40.0, side: float = 20.0) -> dict:
    """A tetrahedral box along x with its outward boundary faces, the x = 0
    face tagged as the root (10), the x = length face as an outlet (11)."""
    import numpy as np
    import pyvista as pv

    grid = pv.ImageData(dimensions=(9, 5, 5), spacing=(length / 8, side / 4, side / 4),
                        origin=(100.0, -50.0, 200.0)).triangulate()
    tets = np.asarray(grid.cells_dict[pv.CellType.TETRA])
    surface = grid.extract_surface().triangulate()
    faces = np.asarray(surface.regular_faces)
    original = np.asarray(surface.point_data["vtkOriginalPointIds"])
    faces = original[faces]
    centroid = np.asarray(grid.points)[faces].mean(axis=1)
    regions = np.zeros(len(faces), np.int64)
    regions[np.isclose(centroid[:, 0], 100.0)] = 10
    regions[np.isclose(centroid[:, 0], 100.0 + length)] = 11
    return {
        "mesh": {"points_mm": np.asarray(grid.points), "tetrahedra": tets,
                 "boundary_faces": faces, "boundary_regions": regions},
        "ports": {"root": {"label_id": 10, "normal": [-1.0, 0.0, 0.0]}},
    }


@unittest.skipUnless(stub.HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class ViewTests(unittest.TestCase):
    def test_3d_views_on_a_known_field(self) -> None:
        import itk
        import numpy as np
        import pyvista as pv

        box = box_mesh()
        points = box["mesh"]["points_mm"]
        n = len(points)
        # Linear in y, so linear tetrahedra interpolate it exactly; the extra
        # rows stand for the P2 edge nodes, which the views do not use.
        def velocity(p):
            return np.column_stack([0.5 + 0.01 * (p[:, 1] + 50.0), 0.0 * p[:, 0],
                                    0.0 * p[:, 0]])
        frames = {
            "times_s": np.array([2.0, 2.03]),
            "velocity_m_s": np.stack([
                np.vstack([velocity(points), np.full((7, 3), 99.0)])] * 2),
            "pressure_pa": np.full((2, n), 100.0 * views.MMHG_PA),
            "displacement_m": np.stack([np.zeros((n, 3)), np.tile([0, 0, 1e-3], (n, 1))]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            files = views.write_views_3d(box["mesh"], frames, box["ports"], Path(tmp),
                                         0.03)
            np.testing.assert_allclose(files["times_s"], [0.0, 0.03])
            # The first frame's simulated time places the frames in the heartbeat.
            self.assertAlmostEqual(files["start_s"], 2.0)
            lumen = pv.read(files["lumen"][1])
            # FSI: the points move by the wall displacement (1 mm in z).
            np.testing.assert_allclose(np.asarray(lumen.points), points + [0, 0, 1])
            np.testing.assert_allclose(lumen.point_data["pressure_mmhg"], 100.0)
            np.testing.assert_allclose(lumen.point_data["displacement_m"],
                                       np.tile([0, 0, 1e-3], (n, 1)))
            field = itk.imread(files["velocity"][0])
            spacing = np.asarray(field.GetSpacing())
            np.testing.assert_allclose(spacing, views.FIELD_SPACING_MM)
            np.testing.assert_array_equal(itk.array_from_matrix(field.GetDirection()),
                                          np.eye(3))
            array = itk.array_from_image(field)  # k, j, i, 3
            k, j, i = np.indices(array.shape[:3])
            grid_points = np.asarray(field.GetOrigin()) + np.stack([i, j, k], -1) * spacing
            inside = (
                (grid_points[..., 0] > 100.5) & (grid_points[..., 0] < 139.5)
                & (grid_points[..., 1] > -49.5) & (grid_points[..., 1] < -30.5)
                & (grid_points[..., 2] > 200.5) & (grid_points[..., 2] < 219.5)
            )
            expected = velocity(grid_points[inside]) * 0.03 * 1e3
            np.testing.assert_allclose(array[inside], expected, rtol=1e-5, atol=1e-4)
            low, high = np.array([99.5, -50.5, 199.5]), np.array([140.5, -29.5, 220.5])
            outside = np.any((grid_points < low) | (grid_points > high), axis=-1)
            self.assertTrue(outside.any())
            self.assertTrue(np.all(array[outside] == 0.0))
            # Streamlines start on the root inlet and run along +x.
            lines = pv.read(files["streamlines"][0])
            self.assertGreater(lines.n_points, 0)
            start = np.asarray(lines.points)
            self.assertLess(start[:, 0].min(), 100.0 + 2 * views.SEED_INSET_MM)
            self.assertGreater(start[:, 0].max(), 135.0)
            self.assertIn("speed_m_s", lines.point_data)

    def test_inlet_of_the_root_port(self) -> None:
        import numpy as np

        port = {"label_id": 10, "center_mm": np.array([1.0, 2.0, 3.0]),
                "normal": [0.0, 0.0, -1.0], "area_mm2": np.pi * 16.0}
        self.assertEqual(views.inlet(port), {
            "center_mm": [1.0, 2.0, 3.0], "normal": [0.0, 0.0, -1.0],
            "radius_mm": 4.0,
        })

    def test_1d_views_on_a_straight_tube(self) -> None:
        import itk
        import numpy as np
        import pyvista as pv

        n = 41
        x = np.linspace(0.0, 60.0, n)
        centerline = pv.lines_from_points(np.column_stack([x, 0 * x, 0 * x]))
        centerline.point_data["radius_mm"] = np.full(n, 6.0)
        centerline.point_data["tangent"] = np.tile([2.0, 0.0, 0.0], (n, 1))
        surface = pv.Cylinder(center=(30, 0, 0), direction=(1, 0, 0), radius=6.0,
                              height=60.0, resolution=48).triangulate()
        times = (np.arange(600) + 0.5) * 0.005  # three 1 s beats
        speed = np.outer(np.sin(times), np.linspace(1.0, 2.0, n))
        series = {"times_s": times, "velocity_m_s": speed,
                  "pressure_pa": np.full((600, n), 90.0 * views.MMHG_PA)}
        with tempfile.TemporaryDirectory() as tmp:
            files = views.write_views_1d({"centerline": centerline, "surface": surface},
                                         series, 1.0, Path(tmp), 0.03)
            self.assertEqual(len(files["velocity"]), 33)
            self.assertAlmostEqual(files["times_s"][1], 0.03, places=6)
            # The last beat starts one beat before the last sample (2.9975 s).
            self.assertAlmostEqual(files["start_s"], 1.9975, places=6)
            tube = pv.read(files["centerline"][0])
            self.assertIn("velocity_m_s", tube.point_data)
            np.testing.assert_allclose(tube.point_data["pressure_mmhg"], 90.0)
            picked = views.last_beat_frames(times, 1.0, 0.03)
            field = itk.imread(files["velocity"][5])
            array = itk.array_from_image(field)
            k, j, i = np.indices(array.shape[:3])
            spacing = np.asarray(field.GetSpacing())
            p = np.asarray(field.GetOrigin()) + np.stack([i, j, k], -1) * spacing
            radial = np.hypot(p[..., 1], p[..., 2])
            inside = (radial < 5.0) & (p[..., 0] > 1.0) & (p[..., 0] < 59.0)
            section = np.abs(p[inside][:, 0][:, None] - x[None, :]).argmin(axis=1)
            expected = speed[picked[5]][section] * 0.03 * 1e3
            np.testing.assert_allclose(array[inside][:, 0], expected, rtol=1e-6)
            np.testing.assert_allclose(array[inside][:, 1:], 0.0)
            self.assertTrue(np.all(array[radial > 7.0] == 0.0))


def arch_labelmap():
    """A 1 mm aortic arch (AORTA_ID) with one top branch (BCT), after
    MONAI-Physio's tests/test_aorta_process_geometry.py."""
    import itk
    import numpy as np
    from scipy.spatial import cKDTree

    root_leg = np.linspace([-16.0, 0.0, 10.0], [-16.0, 0.0, 32.0], 200)
    angle = np.linspace(np.pi, 0.0, 400)
    arch = np.column_stack([16 * np.cos(angle), 0 * angle, 32 + 16 * np.sin(angle)])
    distal_leg = np.linspace([16.0, 0.0, 32.0], [16.0, 0.0, 3.0], 300)
    curve = np.concatenate([root_leg, arch, distal_leg])
    shape = (64, 24, 56)
    k, j, i = np.indices(shape)
    points = np.stack([i - 28.0, 12.0 - j, k * 1.0], -1).reshape(-1, 3)
    labels = np.zeros(len(points), np.uint8)
    lateral = np.linalg.norm(points[:, :2], axis=1)
    labels[(lateral <= 3.0) & (points[:, 2] > 48) & (points[:, 2] < 61)] = 2
    distance, _ = cKDTree(curve).query(points)
    below = np.where(points[:, 0] < 0, 10.0, 3.0)
    labels[(distance <= 5.0) & (points[:, 2] >= below)] = worker.AORTA_ID
    image = itk.image_from_array(labels.reshape(shape))
    image.SetOrigin([-28.0, 12.0, 0.0])
    image.SetDirection(np.diag([1.0, -1.0, 1.0]))
    return image


@unittest.skipUnless(HAS_AORTA and HAS_CUDA, "needs the aorta extra and a CUDA GPU")
class ConvergenceTests(unittest.TestCase):
    """The record of time steps that did not converge."""

    def record(self, series: dict, run: "dict | None") -> "dict | None":
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            layout = worker.Layout(Path(folder), "Chest", "fsi")
            layout.flow.mkdir()
            np.savez(layout.flow / "steps.npz", **series)
            if run is not None:
                (layout.flow / "run.json").write_text(json.dumps(run))
            return worker.convergence(layout, 60.0)

    def test_counts_steps_in_the_run_and_in_the_beat_shown(self) -> None:
        import numpy as np

        times = 0.1 * np.arange(1, 31)  # three beats of ten steps
        residual = np.full(30, 1e-6)
        residual[[5, 19]] = 1e-3  # the last before the shown beat
        converged = np.ones(30, dtype=bool)
        converged[[3, 20, 29]] = False  # the shown beat's first and last
        mismatch = np.full(30, 9e-6)  # of converged steps: not reported
        mismatch[[3, 20, 29]] = 1e-8, 7e-8, 2e-8
        run = {"gmres_tolerance": 1e-5}
        rigid = {"times_s": times, "residual": residual}
        self.assertEqual(
            self.record(rigid, run), {"steps": 30, "flow": {"steps": 2, "shown": 0}}
        )
        record = self.record(
            {**rigid, "converged": converged, "coupling_residual_m": mismatch}, run
        )
        self.assertEqual(record["wall"], {"steps": 3, "shown": 2})
        self.assertAlmostEqual(record["wall_mismatch_um"], 0.07)
        self.assertIsNone(self.record({"times_s": times}, None))


class FlowStepTests(unittest.TestCase):
    """The 1D flow step for real, on a synthetic arch: MONAI-Physio's own
    geometry, flow and file writers, then the Slicer views."""

    def test_1d_flow_step(self) -> None:
        import itk
        import numpy as np
        import pyvista as pv

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        layout = worker.Layout(Path(tmp.name), "Chest", "1d")
        for folder in (layout.inflow, layout.aorta):
            folder.mkdir(parents=True)
        itk.imwrite(arch_labelmap(), str(layout.aorta_labelmap))
        layout.aorta_json.write_text(json.dumps({"branches": ["BCT"]}))
        layout.inflow_json.write_text(json.dumps(
            worker.lv_inflow_series(reference_lv_volumes(33), 60.0)))
        args = argparse.Namespace(model="1d", heart_rate=60.0, systolic=112.0,
                                  diastolic=78.0)
        with contextlib.redirect_stdout(io.StringIO()):
            worker.run_flow(args, layout)
        frames = json.loads(layout.views_json.read_text())
        summary = json.loads((layout.flow / "summary.json").read_text())
        self.assertIsNone(worker.convergence(layout, 60.0))
        self.assertEqual(len(frames["centerline"]), 33)
        self.assertAlmostEqual(
            frames["inflow_start_s"],
            worker.inflow_start_s(json.loads(layout.inflow_json.read_text())),
        )
        # The root inlet lies at the low-x leg's bottom (z near 10), facing down.
        self.assertLess(frames["inlet"]["normal"][2], -0.9)
        self.assertGreater(frames["inlet"]["radius_mm"], 3.0)
        self.assertTrue(Path(frames["lumen_surface"]).exists())
        self.assertEqual(frames["files"]["usd"], str(layout.flow_usd))
        from pxr import Usd

        stage = Usd.Stage.Open(str(layout.flow_usd))
        self.assertTrue(stage.GetPrimAtPath("/World/aorta_flow/Centerline"))
        self.assertEqual(stage.GetEndTimeCode() - stage.GetStartTimeCode(), 33)
        self.assertIn("bct", summary["outlet_flow_shares"])
        # The root pressure is calibrated to the input within a few mmHg.
        self.assertLess(abs(summary["root_systolic_mmhg"] - 112.0), 5.0)
        self.assertLess(abs(summary["root_diastolic_mmhg"] - 78.0), 5.0)
        # The section-mean velocity field lies on the arch and is nonzero at
        # peak flow somewhere.
        peak = max(range(33), key=lambda f: np.abs(
            itk.array_from_image(itk.imread(frames["velocity"][f]))).max())
        field = itk.array_from_image(itk.imread(frames["velocity"][peak]))
        self.assertGreater(np.abs(field).max(), 0.0)
        tube = pv.read(frames["centerline"][peak])
        self.assertGreater(np.abs(tube.point_data["velocity_m_s"]).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
