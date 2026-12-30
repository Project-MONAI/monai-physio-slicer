# SPDX-License-Identifier: Apache-2.0
"""Respiratory simulation worker arguments, without running the network."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import motion_network_stub as stub

HAS_RUNTIME = stub.HAS_RUNTIME
ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "MONAIPhysioUSDViewer/MONAIPhysioLib/respiratory_simulation_worker.py"
spec = importlib.util.spec_from_file_location("respiratory_simulation_worker", path)
assert spec is not None and spec.loader is not None
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class RespiratorySimulationWorkerTests(unittest.TestCase):
    def test_progress_range_maps_a_child_onto_its_share_of_the_bar(self) -> None:
        import contextlib
        import io

        def reported() -> str:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                worker.progress(60, "Shape model fitted")
            return out.getvalue().strip()

        self.assertEqual(reported(), "PROGRESS 60 Shape model fitted")
        try:
            worker.set_progress_range(30.0, 80.0)
            self.assertEqual(reported(), "PROGRESS 60 Shape model fitted")
            worker.set_progress_range(0.0, 50.0)
            self.assertEqual(reported(), "PROGRESS 30 Shape model fitted")
        finally:
            worker.set_progress_range(0.0, 100.0)

    def test_progress_range_option_is_applied(self) -> None:
        with patch.object(worker, "run"), patch.object(
            worker, "gpu_status", return_value="cuda test GPU"
        ), patch.object(worker, "exit_with_parent"):
            try:
                worker.main([
                    "--image", "ct.nrrd", "--weights-dir", "w", "--vtp-dir", "v",
                    "--phase", "fit", "--progress-range", "30", "80",
                ])
                self.assertEqual(worker._progress_range, (30.0, 80.0))
            finally:
                worker.set_progress_range(0.0, 100.0)

    def test_ten_stages(self) -> None:
        self.assertEqual(len(worker.STAGES), 10)
        self.assertEqual(worker.STAGES[0], 0.0)
        self.assertAlmostEqual(worker.STAGES[-1], 0.9)

    def test_optional_outputs_default_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vtp = Path(tmp) / "vtp"
            with patch.object(worker, "run") as run, patch.object(
                worker, "gpu_status", return_value="cuda test GPU"
            ), patch.object(worker, "fit_in_child_process") as fit:
                worker.main([
                    "--image", "ct.nrrd", "--weights-dir", tmp, "--vtp-dir", str(vtp),
                ])
            run.assert_called_once_with(
                Path("ct.nrrd"), "CT", Path(tmp), vtp, None, None, "slicer",
                worker.SLICER_LUNG_COLOR, 10, 12.0, None, phase="predict",
                motion_dir=None,
            )
            # The fit runs first, in a child process given the same arguments.
            fit.assert_called_once()
            self.assertEqual(fit.call_args[0][1][:2], ["--image", "ct.nrrd"])

    def test_all_outputs_and_stale_result_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vtp = Path(tmp) / "vtp"
            vtp.mkdir()
            (vtp / "result.json").write_text("{}")
            with patch.object(worker, "run") as run, patch.object(
                worker, "gpu_status", return_value="cuda test GPU"
            ), patch.object(worker, "fit_in_child_process") as fit:
                worker.main([
                    "--image", "ct.nrrd", "--name", "Chest", "--weights-dir", tmp,
                    "--vtp-dir", str(vtp), "--ct-dir", "ct", "--usd-dir", "usd",
                    "--usd-colors", "anatomy", "--slicer-color", "0.1", "0.2", "0.3",
                    "--frames", "20", "--cycles-per-minute", "15",
                    "--usd-name", "Breathing.usdc", "--motion-dir", "motion",
                ])
            self.assertFalse((vtp / "result.json").exists())
            run.assert_called_once_with(
                Path("ct.nrrd"), "Chest", Path(tmp), vtp, Path("ct"), Path("usd"),
                "anatomy", (0.1, 0.2, 0.3), 20, 15.0, "Breathing.usdc", phase="predict",
                motion_dir=Path("motion"),
            )

    def test_segmenter_is_nv_segment_ctmr_and_needs_cuda(self) -> None:
        import torch

        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "NV-Segment-CTMR needs a CUDA GPU"):
                worker.lung_segmenter(20)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            worker.main(["--image", "ct.nrrd", "--weights-dir", "w", "--vtp-dir", "v",
                         "--segmenter", "totalsegmentator"])

    def test_only_lung_lobes_are_kept(self) -> None:
        from monai_physio import SegmentNVSegmentCTMRI

        lobes = worker.lobe_labels(SegmentNVSegmentCTMRI(log_level=40).taxonomy)
        self.assertEqual(sorted(lobes.values()), [
            "lung_lower_lobe_left", "lung_lower_lobe_right", "lung_middle_lobe_right",
            "lung_upper_lobe_left", "lung_upper_lobe_right",
        ])

    def test_stale_lung_model_warning(self) -> None:
        current = worker.LUNG_MODEL_POINTS
        model = {"components": [[0.0] * (3 * current)] * 2}
        self.assertIsNone(worker.stale_lung_model_warning(Path("m"), current, model))
        # The lung model cached before the current release had 79,978 points.
        old = {"components": [[0.0] * (3 * 79_978)] * 2}
        warning = worker.stale_lung_model_warning(Path("m"), 79_978, old)
        self.assertIsNotNone(warning)
        self.assertIn("Delete that folder", warning or "")
        # A current mean surface with a mismatched PCA model is also stale.
        self.assertIsNotNone(worker.stale_lung_model_warning(Path("m"), current, old))

    def test_cycle_timing(self) -> None:
        self.assertEqual(worker.cycle_stages(4), [0.0, 0.25, 0.5, 0.75])
        # 10 frames per cycle at 12 breaths per minute: one cycle per 5 s.
        self.assertAlmostEqual(worker.frames_per_second(10, 12), 2.0)
        for bad in (1, worker.MAX_FRAMES + 1):
            with self.assertRaises(ValueError):
                worker.cycle_stages(bad)
        with self.assertRaises(ValueError):
            worker.frames_per_second(10, 0)

    def test_allowed_frame_counts_give_distinct_file_tags(self) -> None:
        # MONAI-Physio names stage files s{int(stage * 100):03d}.
        for frames in range(2, worker.MAX_FRAMES + 1):
            tags = [int(s * 100) for s in worker.cycle_stages(frames)]
            self.assertEqual(len(set(tags)), frames, frames)

    def test_unsupported_gpu_falls_back_to_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            worker.os.environ, {}, clear=False
        ):
            worker.os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with patch.object(worker, "run"), patch.object(
                worker, "gpu_status", return_value="unsupported GPU (sm_120)"
            ), patch.object(worker, "fit_in_child_process"):
                worker.main(["--image", "ct.nrrd", "--weights-dir", tmp,
                             "--vtp-dir", str(Path(tmp) / "vtp")])
            self.assertEqual(worker.os.environ["CUDA_VISIBLE_DEVICES"], "-1")

    def test_phase_progress_maps_fractions(self) -> None:
        import contextlib
        import io

        phases = worker.PhaseProgress()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            phases.phase(60, 90)
            for fraction in (0.0, 0.001, 0.5, 1.0):
                phases(fraction, "Time series")
            phases.phase(90, 100)
            phases(0.0, "USD")
        self.assertEqual(out.getvalue().splitlines(), [
            "PROGRESS 60 Time series",
            "PROGRESS 75 Time series",
            "PROGRESS 90 Time series",
            "PROGRESS 90 USD",
        ])

    def test_fit_phase_runs_in_this_process_and_watches_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vtp = Path(tmp) / "vtp"
            vtp.mkdir()
            # The parent's result is left alone by the child.
            (vtp / "result.json").write_text("{}")
            with patch.object(worker, "run") as run, patch.object(
                worker, "gpu_status"
            ) as gpu, patch.object(worker, "fit_in_child_process") as fit, patch.object(
                worker, "exit_with_parent"
            ) as watch:
                worker.main([
                    "--image", "ct.nrrd", "--weights-dir", tmp, "--vtp-dir", str(vtp),
                    "--phase", "fit",
                ])
            self.assertTrue((vtp / "result.json").exists())
        gpu.assert_not_called()
        fit.assert_not_called()
        watch.assert_called_once()
        self.assertEqual(run.call_args.kwargs["phase"], "fit")

    def test_child_process_failure_is_reported(self) -> None:
        with patch("subprocess.call", return_value=3) as call:
            with self.assertRaisesRegex(RuntimeError, "exit code 3"):
                worker.fit_in_child_process(Path("w.py"), ["--image", "ct.nrrd"])
        self.assertEqual(call.call_args[0][0][-4:], ["--image", "ct.nrrd", "--phase", "fit"])

    def test_read_ct_converts_to_signed_short(self) -> None:
        import contextlib
        import io

        import itk
        import numpy as np

        values = np.array([[[-3024, 0, 3071, 40000]]])
        with tempfile.TemporaryDirectory() as tmp:
            for dtype in (np.int32, np.uint16, np.float32, np.int16):
                source = itk.image_from_array(
                    np.clip(values, np.iinfo(np.int16).min if dtype != np.uint16 else 0,
                            np.iinfo(np.int16).max if dtype == np.int16 else None)
                    .astype(dtype)
                )
                source.SetSpacing([0.75, 0.75, 2.5])
                source.SetOrigin([1.0, 2.0, 3.0])
                path = Path(tmp) / f"ct_{np.dtype(dtype).name}.nrrd"
                itk.imwrite(source, str(path))
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    image = worker.read_ct(path)
                array = itk.array_from_image(image)
                self.assertEqual(array.dtype, np.int16, dtype)
                self.assertEqual(tuple(image.GetSpacing()), (0.75, 0.75, 2.5))
                self.assertEqual(tuple(image.GetOrigin()), (1.0, 2.0, 3.0))
                quiet = io.StringIO()
                with contextlib.redirect_stdout(quiet):
                    worker.read_ct(path, quiet=True)
                self.assertEqual(quiet.getvalue(), "")
                if dtype == np.int16:
                    self.assertEqual(out.getvalue(), "")
                else:
                    self.assertIn("Converted the CT voxels", out.getvalue())
                    self.assertEqual(array[0, 0, 2], 3071)
                    # 40000 does not fit in a short and is clipped.
                    self.assertEqual(array[0, 0, 3], 32767)
                    self.assertIn("1 voxels", out.getvalue())

    def test_fit_grid_image_is_cropped_and_isotropic(self) -> None:
        import itk
        import numpy as np

        array = np.zeros((60, 100, 100), np.int16)  # z, y, x at 0.75 x 0.75 x 2.5 mm
        mask = np.zeros(array.shape, bool)
        mask[30, 40:60, 40:60] = True
        image = itk.image_from_array(array)
        image.SetSpacing([0.75, 0.75, 2.5])
        grid = worker.fit_grid_image(image, mask, 10.0, 1.5)
        self.assertEqual(tuple(grid.GetSpacing()), (1.5, 1.5, 1.5))
        # The mask (15 mm in x and y, one slice in z) plus 10 mm on each side.
        size = np.array(grid.GetLargestPossibleRegion().GetSize()) * 1.5
        np.testing.assert_allclose(size, [36.0, 36.0, 25.0], atol=3.0)
        # The original grid would have been 100 x 100 x 60 voxels at 0.75 mm
        # isotropic: 200 x 200 x 200.
        self.assertLess(int(np.prod(grid.GetLargestPossibleRegion().GetSize())), 30 ** 3)

    def test_predict_stages_shares_one_fade_boundary_only_when_warping(self) -> None:
        import contextlib
        import io

        class Movement:
            def __init__(self):
                self.calls = []

            def set_return_transforms(self, value):
                self.calls.append(("return_transforms", value))

            def set_shared_fade_boundary(self, value):
                self.calls.append(("shared_fade_boundary", value))

            def process_time_series(self, **arguments):
                self.calls.append(("process_time_series", arguments))
                return {"predicted_surfaces": ["s000.vtp"]}

        arguments = {
            "shape_parameters": "p.json", "stages": [0.0, 0.5],
            "output_directory": "o", "fitted_reference_mesh": "m.vtp",
            "reference_image": "ct", "exterior_mask": "mask",
        }
        # One call over every stage, keeping no dense field; with a CT warped
        # outside a mask, every stage fades to one boundary MONAI-Physio
        # builds over all of them.
        movement = Movement()
        with contextlib.redirect_stdout(io.StringIO()):
            result = worker.predict_stages(
                movement, worker.PhaseProgress(), 60, 90, **arguments
            )
        self.assertEqual(result, {"predicted_surfaces": ["s000.vtp"]})
        self.assertEqual(movement.calls, [
            ("return_transforms", False),
            ("shared_fade_boundary", True),
            ("process_time_series", arguments),
        ])

        # Without a CT to warp, or without a mask, there is no boundary to share.
        for missing in ("reference_image", "exterior_mask"):
            movement = Movement()
            with contextlib.redirect_stdout(io.StringIO()):
                worker.predict_stages(
                    movement, worker.PhaseProgress(), 60, 90,
                    **dict(arguments, **{missing: None}),
                )
            self.assertIn(("shared_fade_boundary", False), movement.calls)


@unittest.skipUnless(HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class RespiratoryFitTests(unittest.TestCase):
    """The fit phase on a synthetic chest, with a stand-in segmenter.

    MONAI-Physio's surface and shape-model fit workflows are replaced by mocks
    autospecced from the installed MONAI-Physio, so a method or keyword it
    does not have fails here. Selecting the lobes, combining their surfaces,
    cropping, resampling and writing the mask are the worker's own and run for
    real.
    """

    def test_fit_phase_drives_the_surface_and_fit_workflows(self) -> None:
        import contextlib
        import io
        import logging

        import itk
        import monai_physio
        import numpy as np
        import pyvista as pv
        from monai_physio import SegmentNVSegmentCTMRI

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        vtp = root / "vtp"
        image_file = root / "ct.mha"
        itk.imwrite(stub.ct_image(), str(image_file))
        mean_surface, pca_model = stub.write_shape_model(
            root / worker.WEIGHTS_SUBFOLDER
        )

        class Segmenter:
            taxonomy = SegmentNVSegmentCTMRI(log_level=40).taxonomy

        # NV-Segment-CTMR ids: two right lobes (30 upper, 32 lower) split at
        # the sphere's centre, and the airway (132), a lung label but no lobe.
        x = stub.voxel_centres()[0]
        lungs = itk.array_from_image(stub.sphere_mask()) > 0
        labels = np.where(lungs, 30, 0).astype(np.uint8)
        labels[lungs & (x > stub.CENTRE[0])] = 32
        labels[0, 0, :] = 132
        labelmap = stub.on_grid(labels)
        upper = pv.Sphere(radius=10.0, center=stub.CENTRE)
        lower = pv.Sphere(radius=12.0, center=stub.CENTRE)
        airway = pv.Sphere(radius=3.0, center=stub.ORIGIN)
        fitted = pv.Sphere(radius=stub.RADIUS - 1.0, center=stub.CENTRE)
        with (
            patch.object(worker, "lung_segmenter", return_value=Segmenter()) as choose,
            patch.object(monai_physio, "DownloadData", autospec=True) as download,
            patch.object(
                monai_physio, "WorkflowConvertImageToVTK", autospec=True
            ) as surfaces,
            patch.object(
                monai_physio, "WorkflowFitStatisticalModelToPatient", autospec=True
            ) as fit,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            surfaces.return_value.process.return_value = {
                "label_surfaces": {
                    "lung_upper_lobe_right": upper,
                    "lung_lower_lobe_right": lower,
                    "airway": airway,
                },
                "labelmap": labelmap,
            }
            fit.return_value.process.return_value = {"fitted_reference_mesh": fitted}
            fit.return_value.pca_coefficients = np.array([0.5, -0.25])
            result = worker.run(image_file, "Chest", root, vtp, phase="fit")

        self.assertEqual(result, {})
        choose.assert_called_once_with(logging.INFO)
        download.download_physicsnemo_mgn_lung_motion_data.assert_not_called()

        self.assertIsInstance(
            surfaces.call_args.kwargs["segmentation_method"], Segmenter
        )
        surface_workflow = surfaces.return_value
        surface_workflow.set_surface_reduction_rate.assert_called_once_with(
            worker.SURFACE_REDUCTION_RATE
        )
        surface_workflow.set_extract_label_surfaces.assert_called_once_with(True)
        surface_workflow.set_extract_group_surfaces.assert_called_once_with(False)
        segmented = surface_workflow.process.call_args.kwargs
        self.assertEqual(segmented["anatomy_groups"], [worker.ANATOMY_GROUP])
        stub.assert_same_grid(self, segmented["input_image"], stub.ct_image())

        self.assertEqual(fit.call_args.kwargs["template_model"].n_points,
                         mean_surface.n_points)
        fitter = fit.return_value
        fitter.set_use_pca_registration.assert_called_once_with(
            use_pca_registration=True, pca_model=pca_model,
            number_of_pca_components=worker.NUMBER_OF_PCA_COMPONENTS,
            use_surface=False,
        )
        fitter.set_icp_transform_type.assert_called_once_with("Affine")
        fitter.set_mask_dilation_mm.assert_called_once_with(worker.MASK_DILATION_MM)
        fitter.set_distance_squared_max.assert_called_once_with(
            worker.DISTANCEMAP_SQUARED_MAX
        )
        inputs = fitter.process.call_args.kwargs
        # The two lobes, not the airway, make the surface the model is fitted to.
        (lung_surface,) = inputs["patient_models"]
        self.assertEqual(lung_surface.n_points, upper.n_points + lower.n_points)
        self.assertEqual(
            tuple(inputs["patient_image"].GetSpacing()), (worker.FIT_SPACING_MM,) * 3
        )
        lobes_only = (np.isin(labels, [30, 32])).astype(np.uint8)
        stub.assert_same_grid(self, inputs["patient_labelmap"], stub.ct_image())
        np.testing.assert_array_equal(
            itk.array_from_image(inputs["patient_labelmap"]), lobes_only
        )

        self.assertEqual(
            json.loads((vtp / "Chest_surface.json").read_text()), [0.5, -0.25]
        )
        self.assertEqual(
            pv.read(str(vtp / "Chest_ssm_surface.vtp")).n_points, fitted.n_points
        )
        self.assertEqual(
            pv.read(str(vtp / "Chest_lung_surface.vtp")).n_points,
            lung_surface.n_points,
        )
        mask = itk.imread(str(vtp / "Chest_lung_mask.mha"))
        stub.assert_same_grid(self, mask, stub.ct_image())
        np.testing.assert_array_equal(itk.array_from_image(mask), lobes_only)


@unittest.skipUnless(HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class RespiratoryPredictionTests(unittest.TestCase):
    """The predict phase on a synthetic chest, with a stand-in network.

    MONAI-Physio's own WorkflowInferMovement and WorkflowConvertVTKToUSD run,
    so these check that the worker drives the installed MONAI-Physio's API.
    """

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.vtp, self.ct, self.usd = root / "vtp", root / "ct", root / "usd"
        self.image_file = root / "ct.mha"
        self.mesh = stub.write_fit(
            self.vtp, self.image_file, "Chest_surface.json",
            "Chest_ssm_surface.vtp", "Chest_lung_mask.mha",
        )

    def predict(self, **options):
        import contextlib
        import io

        from monai_physio import WorkflowInferMovement

        boundary = WorkflowInferMovement.create_zero_displacement_distance_map
        with (
            stub.radial_network(self.mesh),
            patch.object(worker, "predict_stages", wraps=worker.predict_stages) as run,
            patch.object(
                WorkflowInferMovement, "create_zero_displacement_distance_map",
                autospec=True, side_effect=boundary,
            ) as shared,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = worker.run(
                self.image_file, "Chest", Path(self.tmp.name), self.vtp,
                frames=2, phase="predict", **options,
            )
        return result, run.call_args[0][0], shared

    def test_ct_warp_and_usd(self) -> None:
        import itk
        import numpy as np
        import pyvista as pv
        from pxr import Usd

        result, movement, shared = self.predict(ct_dir=self.ct, usd_dir=self.usd)
        self.assertEqual(movement.smoothing_sigma_mm, worker.SMOOTHING_SIGMA_MM)
        self.assertEqual(movement.normal_fade_ratio, worker.NORMAL_FADE_RATIO)
        self.assertEqual(movement.slip_layer_mm, 2.0)
        self.assertEqual(movement.warp_background_value, -1000.0)
        # One boundary over both stages, then the stages fade to it.
        self.assertEqual(shared.call_count, 1)
        self.assertEqual(list(shared.call_args[0][2]), [0.0, 0.5])

        self.assertEqual(result["stages"], [0.0, 0.5])
        self.assertEqual(
            json.loads((self.vtp / "result.json").read_text()), result
        )
        moved = np.asarray(pv.read(result["surfaces"][1]).points)
        grown = 2.5 * (np.asarray(self.mesh.points) - stub.CENTRE) / stub.RADIUS
        np.testing.assert_allclose(moved - self.mesh.points, grown, atol=1e-3)

        self.assertEqual(
            [Path(f).name for f in result["images"]],
            ["Chest_s000_ct.mha", "Chest_s050_ct.mha"],
        )
        original = itk.array_from_image(stub.ct_image()).astype(float)
        warped = [itk.imread(f) for f in result["images"]]
        for image in warped:
            stub.assert_same_grid(self, image, stub.ct_image())
        still, grown_ct = (itk.array_from_image(i).astype(float) for i in warped)
        np.testing.assert_allclose(still, original, atol=1.0)
        # The lung grows, so the CT moves inside it but not far beyond it.
        self.assertGreater(np.abs(grown_ct - original).max(), 1.0)
        corner = (slice(0, 3),) * 3
        np.testing.assert_allclose(grown_ct[corner], original[corner], atol=1.0)

        self.assertEqual(Path(result["usd"]).name, "Chest_respiration.usd")
        stage = Usd.Stage.Open(result["usd"])
        self.assertEqual(stage.GetEndTimeCode(), 1)

    def test_without_ct_nothing_is_warped(self) -> None:
        result, movement, shared = self.predict()
        self.assertFalse(movement.shared_fade_boundary)
        self.assertEqual(shared.call_count, 0)
        self.assertEqual(result["images"], [])
        self.assertEqual(result["motion"], [])
        self.assertEqual(len(result["surfaces"]), 2)
        self.assertIsNone(result["usd"])

    def test_motion_fields_follow_the_lung_and_are_added_to_the_usd(self) -> None:
        import itk
        import numpy as np
        from monai_physio.usd_schema import read_attributes
        from pxr import Usd, UsdGeom

        motion_dir = Path(self.tmp.name) / "motion"
        # The CT is not warped, but the fields need its grid and the organ mask.
        result, _, shared = self.predict(motion_dir=motion_dir, usd_dir=self.usd)
        self.assertEqual(result["images"], [])
        self.assertEqual(
            [Path(f).name for f in result["motion"]],
            ["Chest_s000_motion.mha", "Chest_s050_motion.mha"],
        )
        self.assertEqual(shared.call_count, 1)
        self.assertEqual(shared.call_args[1]["direction"], "forward")

        still, grown = (itk.imread(f) for f in result["motion"])
        for field in (still, grown):
            # The CT's own spacing is that of the motion fields.
            stub.assert_same_grid(self, field, stub.ct_image())
        self.assertFalse(np.any(itk.array_from_image(still)))
        vectors = itk.array_from_image(grown)
        self.assertEqual(vectors.dtype, np.float32)
        offsets = stub.image_points(grown) - np.asarray(stub.CENTRE)
        distance = np.linalg.norm(offsets, axis=-1)
        surface = np.abs(distance - stub.RADIUS) < 3.0
        outward = np.sum(vectors[surface] * offsets[surface], axis=1) / distance[surface]
        # The surface moves out by 2.5 mm, less where the smoothing blunts it.
        self.assertGreater(outward.min(), 0.5)
        self.assertLess(outward.max(), 2.6)
        # Beyond the shared boundary there is no motion at all.
        self.assertFalse(np.any(vectors[distance > 2 * stub.RADIUS]))

        stage = Usd.Stage.Open(result["usd"])
        prim = stage.GetPrimAtPath(f"/World/Fields/{worker.MOTION_NAME}")
        self.assertEqual(
            read_attributes(prim, "PhysioFlowDisplayAPI")["mode"], "none"
        )
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:displacement_m")
        self.assertEqual(primvar.GetTimeSamples(), [0.0, 1.0])
        x, y, z = 1e-3 * vectors.reshape(-1, 3).T
        np.testing.assert_allclose(
            np.asarray(primvar.Get(1.0)), np.stack([x, z, -y], axis=1), atol=1e-7
        )


if __name__ == "__main__":
    unittest.main()
