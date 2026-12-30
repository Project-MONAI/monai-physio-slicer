# SPDX-License-Identifier: Apache-2.0
"""Cardiac simulation worker arguments and label handling, without running the network."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import motion_network_stub as stub

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "MONAIPhysioUSDViewer/MONAIPhysioLib"
# The worker imports its shared helpers from the respiratory worker beside it.
sys.path.insert(0, str(LIB))
spec = importlib.util.spec_from_file_location(
    "cardiac_simulation_worker", LIB / "cardiac_simulation_worker.py"
)
assert spec is not None and spec.loader is not None
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
# The helpers both workers share, loaded the way the cardiac worker loads them.
import respiratory_simulation_worker as shared  # noqa: E402


class CardiacSimulationWorkerTests(unittest.TestCase):
    def test_defaults(self) -> None:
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
                worker.SLICER_HEART_COLOR, 10, 60.0, None,
                "totalsegmentator-academic", None, phase="predict", motion_dir=None,
            )
            self.assertEqual(Path(fit.call_args[0][0]).name, "cardiac_simulation_worker.py")
            with patch.object(worker, "run"), patch.object(
                worker, "gpu_status"
            ) as gpu, patch.object(worker, "fit_in_child_process"):
                worker.main([
                    "--image", "ct.nrrd", "--weights-dir", tmp, "--vtp-dir", str(vtp),
                    "--segmenter", "simpleware",
                ])
            # Simpleware runs outside PyTorch, so the GPU is not probed.
            gpu.assert_not_called()

    def test_all_options_and_stale_result_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vtp = Path(tmp) / "vtp"
            vtp.mkdir()
            (vtp / "result.json").write_text("{}")
            with patch.object(worker, "run") as run, patch.object(
                worker, "gpu_status", return_value="cuda test GPU"
            ), patch.object(worker, "fit_in_child_process"):
                worker.main([
                    "--image", "ct.nrrd", "--name", "Chest", "--weights-dir", tmp,
                    "--vtp-dir", str(vtp), "--ct-dir", "ct", "--usd-dir", "usd",
                    "--usd-colors", "anatomy", "--slicer-color", "0.1", "0.2", "0.3",
                    "--frames", "20", "--cycles-per-minute", "75",
                    "--usd-name", "Beat.usdc", "--segmenter", "nvsegment",
                    "--motion-dir", "motion",
                ])
            self.assertFalse((vtp / "result.json").exists())
            run.assert_called_once_with(
                Path("ct.nrrd"), "Chest", Path(tmp), vtp, Path("ct"), Path("usd"),
                "anatomy", (0.1, 0.2, 0.3), 20, 75.0, "Beat.usdc", "nvsegment", None,
                phase="predict", motion_dir=Path("motion"),
            )

    def test_segmenter_requirements(self) -> None:
        import torch

        with self.assertRaisesRegex(FileNotFoundError, "Simpleware Medical was not found"):
            worker.heart_segmenter("simpleware", "C:/missing/Console.exe", 40)
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "NV-Segment-CTMR needs a CUDA GPU"):
                worker.heart_segmenter("nvsegment", None, 40)
        # TotalSegmentator without the licensed chambers model is not offered.
        for unknown in ("unknown", "totalsegmentator"):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                worker.main(["--image", "ct.nrrd", "--weights-dir", "w",
                             "--vtp-dir", "v", "--segmenter", unknown])

    def test_totalsegmentator_is_the_default_and_needs_a_gpu(self) -> None:
        import torch

        with patch.object(
            torch.cuda, "is_available", return_value=False
        ), self.assertRaisesRegex(RuntimeError, "TotalSegmentator needs a CUDA"):
            worker.heart_segmenter("totalsegmentator-academic", None, 40)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            worker, "run"
        ) as run, patch.object(
            worker, "gpu_status", return_value="cuda test GPU"
        ) as gpu, patch.object(worker, "fit_in_child_process"):
            worker.main(["--image", "ct.nrrd", "--weights-dir", tmp, "--vtp-dir", tmp])
        # PyTorch runs the default segmenter, so the GPU is probed.
        gpu.assert_called_once()
        self.assertEqual(run.call_args[0][11], "totalsegmentator-academic")

    def test_academic_segmenter_fails_without_a_license(self) -> None:
        import torch

        from monai_physio import SegmentChestTotalSegmentator

        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            SegmentChestTotalSegmentator, "_academic_license_is_valid",
            return_value=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "academic license"):
                worker.heart_segmenter("totalsegmentator-academic", None, 40)
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            SegmentChestTotalSegmentator, "_academic_license_is_valid",
            return_value=True,
        ):
            segmenter = worker.heart_segmenter("totalsegmentator-academic", None, 40)
        self.assertTrue(segmenter.has_academic_license)

    def test_entered_license_is_passed_to_totalsegmentator(self) -> None:
        import os

        import torch
        from totalsegmentator import python_api

        from monai_physio import SegmentChestTotalSegmentator

        original = python_api.totalsegmentator
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            SegmentChestTotalSegmentator, "_academic_license_is_valid",
            return_value=False,
        ), patch.dict(os.environ, {worker.LICENSE_ENVIRONMENT: " aca_TEST123 "}):
            segmenter = worker.heart_segmenter("totalsegmentator-academic", None, 40)
            # Without the field the missing license still stops the run.
            with patch.dict(os.environ, {worker.LICENSE_ENVIRONMENT: ""}):
                with self.assertRaisesRegex(RuntimeError, "academic license"):
                    worker.heart_segmenter("totalsegmentator-academic", None, 40)
        # MONAI-Physio passes the number to TotalSegmentator's licensed tasks
        # (tested in monai-physio); TotalSegmentator itself is not patched.
        self.assertTrue(segmenter.has_academic_license)
        self.assertEqual(segmenter.license_number, "aca_TEST123")
        self.assertIs(python_api.totalsegmentator, original)

    def test_totalsegmentator_heart_labels_map_to_simpleware_ids(self) -> None:
        import itk
        import numpy as np

        from monai_physio import SegmentChestTotalSegmentator

        # Every TotalSegmentator heart label is mapped but the pulmonary artery,
        # which has no Simpleware heart id, and nothing else is.
        heart = SegmentChestTotalSegmentator(log_level=40).taxonomy.labels_in_group(
            "heart"
        )
        self.assertEqual(
            set(worker.TOTALSEGMENTATOR_TO_SIMPLEWARE),
            set(heart) - {146},
        )
        self.assertIs(
            worker.SIMPLEWARE_ID_MAPS["totalsegmentator-academic"],
            worker.TOTALSEGMENTATOR_TO_SIMPLEWARE,
        )
        source = np.zeros((3, 3, 3), np.uint8)
        source[0, 0, 0] = 142  # highres_ventricle_left -> 1
        source[1, 1, 1] = 140  # highres_myocardium -> 5
        source[2, 2, 2] = 51   # heart -> 6
        source[0, 2, 2] = 146  # highres_pulmonary_artery: no heart id
        source[2, 0, 0] = 52   # aorta: not heart
        remapped = worker.remap_heart_labels(
            itk.image_from_array(source), worker.TOTALSEGMENTATOR_TO_SIMPLEWARE
        )
        out = itk.array_from_image(remapped)
        self.assertEqual(
            (out[0, 0, 0], out[1, 1, 1], out[2, 2, 2], out[0, 2, 2], out[2, 0, 0]),
            (1, 5, 6, 0, 0),
        )

    def test_nvsegment_heart_labels_map_to_simpleware_ids(self) -> None:
        import itk
        import numpy as np

        from monai_physio import SegmentNVSegmentCTMRI

        # Every NV-Segment-CTMR heart label is mapped, and nothing else.
        heart = SegmentNVSegmentCTMRI(log_level=40).taxonomy.labels_in_group("heart")
        self.assertEqual(set(worker.NVSEGMENT_TO_SIMPLEWARE), set(heart))
        source = np.zeros((3, 3, 3), np.uint8)
        source[0, 0, 0] = 151  # ventricle_left -> 1
        source[1, 1, 1] = 154  # ventricle_myocardium_left -> 5
        source[2, 2, 2] = 115  # heart -> 6
        source[0, 2, 2] = 6    # aorta in NV-Segment-CTMR: not heart
        image = itk.image_from_array(source)
        image.SetSpacing([0.5, 0.5, 2.0])
        remapped = worker.remap_heart_labels(image, worker.NVSEGMENT_TO_SIMPLEWARE)
        out = itk.array_from_image(remapped)
        self.assertEqual(
            (out[0, 0, 0], out[1, 1, 1], out[2, 2, 2], out[0, 2, 2]), (1, 5, 6, 0)
        )
        self.assertEqual(tuple(remapped.GetSpacing()), (0.5, 0.5, 2.0))

    def test_crop_to_mask_keeps_physical_space(self) -> None:
        import itk
        import numpy as np

        array = np.zeros((40, 50, 60), np.uint8)  # z, y, x
        array[20, 25, 30] = 1
        image = itk.image_from_array(array)
        image.SetSpacing([1.0, 1.0, 2.0])
        image.SetOrigin([10.0, 20.0, 30.0])
        (cropped,) = shared.crop_to_mask([image], array > 0, 4.0)
        # 4 mm is 4 voxels in x and y and 2 in z, around the one masked voxel.
        self.assertEqual(tuple(cropped.GetLargestPossibleRegion().GetSize()), (9, 9, 5))
        center = cropped.TransformPhysicalPointToIndex(
            image.TransformIndexToPhysicalPoint([30, 25, 20])
        )
        self.assertEqual(itk.array_from_image(cropped)[center[2], center[1], center[0]], 1)
        # Clipped at the image border instead of running past it.
        edge = np.zeros_like(array)
        edge[0, 0, 0] = 1
        (cropped,) = shared.crop_to_mask([image], edge > 0, 4.0)
        self.assertEqual(tuple(cropped.GetLargestPossibleRegion().GetSize()), (5, 5, 3))


@unittest.skipUnless(stub.HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class CardiacFitTests(unittest.TestCase):
    """The fit phase on a synthetic chest, with a stand-in segmenter.

    MONAI-Physio's surface and shape-model fit workflows are replaced by mocks
    autospecced from the installed MONAI-Physio, so a method or keyword it
    does not have fails here. The label mapping, cropping, resampling and
    mask writing are the worker's own and run for real.
    """

    def test_fit_phase_drives_the_surface_and_fit_workflows(self) -> None:
        import contextlib
        import io
        import json
        import logging

        import itk
        import monai_physio
        import numpy as np
        import pyvista as pv
        from monai_physio import SegmentHeartSimplewareTrimmedBranches

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        vtp = root / "vtp"
        image_file = root / "ct.mha"
        itk.imwrite(stub.ct_image(), str(image_file))
        mean_surface, pca_model = stub.write_shape_model(
            root / worker.WEIGHTS_SUBFOLDER
        )

        # TotalSegmentator ids: the heart (51) around the left (142) and right
        # (144) ventricles, myocardium (140) at its top, and the aorta (52).
        x, _, z = stub.voxel_centres()
        heart = itk.array_from_image(stub.sphere_mask()) > 0
        ventricles = itk.array_from_image(stub.sphere_mask(15.0)) > 0
        labels = np.where(heart, 51, 0).astype(np.uint8)
        labels[ventricles] = 142
        labels[ventricles & (x > stub.CENTRE[0])] = 144
        labels[heart & ~ventricles & (z > stub.CENTRE[2] + 20.0)] = 140
        labels[0, 0, 0] = 52
        segmentation = stub.on_grid(labels)

        class Segmenter:
            def segment(self, image):
                return {"labelmap": segmentation}

        heart_surface = pv.Sphere(radius=stub.RADIUS, center=stub.CENTRE)
        fitted = pv.Sphere(radius=stub.RADIUS - 1.0, center=stub.CENTRE)
        with (
            patch.object(worker, "heart_segmenter", return_value=Segmenter()) as choose,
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
                "surfaces": {worker.WHOLE_HEART_NAME: heart_surface}
            }
            fit.return_value.process.return_value = {"fitted_reference_mesh": fitted}
            fit.return_value.pca_coefficients = np.array([0.5, -0.25])
            result = worker.run(image_file, "Chest", root, vtp, phase="fit")

        self.assertEqual(result, {})
        choose.assert_called_once_with("totalsegmentator-academic", None, logging.INFO)
        download.download_physicsnemo_mgn_duke_heart_motion_data.assert_not_called()

        # The heart wall (Simpleware ids 5 and 6), without the chambers and
        # vessels, is contoured from the remapped labels.
        self.assertIsInstance(
            surfaces.call_args.args[0], SegmentHeartSimplewareTrimmedBranches
        )
        surface_workflow = surfaces.return_value
        surface_workflow.set_isotropic_spacing_mm.assert_called_once_with(
            worker.SURFACE_SPACING_MM
        )
        surface_workflow.set_smoothing_iterations.assert_called_once_with(
            worker.SURFACE_SMOOTHING_ITERATIONS
        )
        contoured = surface_workflow.process.call_args.kwargs
        self.assertEqual(contoured["groups"], {worker.WHOLE_HEART_NAME: [5, 6]})
        heart_labelmap = contoured["labelmap_image"]
        heart_labels = itk.array_from_image(heart_labelmap)
        self.assertEqual(sorted(np.unique(heart_labels).tolist()), [0, 1, 2, 5, 6])
        stub.assert_same_grid(self, heart_labelmap, stub.ct_image())

        self.assertEqual(fit.call_args.kwargs["template_model"].n_points,
                         mean_surface.n_points)
        self.assertEqual(
            fit.call_args.kwargs["labelmap_interior_object_ids"],
            worker.INTERIOR_OBJECT_IDS,
        )
        fitter = fit.return_value
        fitter.set_use_pca_registration.assert_called_once_with(
            use_pca_registration=True, pca_model=pca_model,
            number_of_pca_components=worker.NUMBER_OF_PCA_COMPONENTS,
            use_surface=False,
        )
        fitter.set_icp_transform_type.assert_called_once_with("Similarity")
        fitter.set_mask_dilation_mm.assert_called_once_with(worker.MASK_DILATION_MM)
        fitter.set_distance_squared_max.assert_called_once_with(
            worker.DISTANCEMAP_SQUARED_MAX
        )
        inputs = fitter.process.call_args.kwargs
        self.assertIs(inputs["patient_models"][0], heart_surface)
        self.assertIs(inputs["patient_labelmap"], heart_labelmap)
        self.assertEqual(
            tuple(inputs["patient_image"].GetSpacing()), (worker.FIT_SPACING_MM,) * 3
        )

        self.assertEqual(
            json.loads((vtp / "Chest_heart.json").read_text()), [0.5, -0.25]
        )
        self.assertEqual(
            pv.read(str(vtp / "Chest_heart_ssm_surface.vtp")).n_points, fitted.n_points
        )
        self.assertTrue((vtp / "Chest_heart_surface.vtp").exists())
        # Every heart label, chambers included, is the warp's organ mask; the
        # aorta is not.
        mask = itk.imread(str(vtp / "Chest_heart_mask.mha"))
        stub.assert_same_grid(self, mask, stub.ct_image())
        np.testing.assert_array_equal(
            itk.array_from_image(mask), (heart_labels > 0).astype(np.uint8)
        )
        self.assertEqual(itk.array_from_image(mask)[0, 0, 0], 0)


@unittest.skipUnless(stub.HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class CardiacPredictionTests(unittest.TestCase):
    """The predict phase on a synthetic chest, with a stand-in network.

    MONAI-Physio's own WorkflowInferMovement and WorkflowConvertVTKToUSD run,
    so this checks that the worker drives the installed MONAI-Physio's API.
    """

    def test_ct_warp_and_usd(self) -> None:
        import contextlib
        import io

        import itk
        import numpy as np
        from pxr import Usd

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        vtp, ct, usd = root / "vtp", root / "ct", root / "usd"
        image_file = root / "ct.mha"
        mesh = stub.write_fit(
            vtp, image_file, "Chest_heart.json", "Chest_heart_ssm_surface.vtp",
            "Chest_heart_mask.mha",
        )
        with (
            stub.radial_network(mesh),
            patch.object(worker, "predict_stages", wraps=worker.predict_stages) as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = worker.run(
                image_file, "Chest", root, vtp, ct_dir=ct, usd_dir=usd,
                frames=2, phase="predict", motion_dir=root / "motion",
            )
        movement = run.call_args[0][0]
        self.assertEqual(movement.smoothing_sigma_mm, worker.SMOOTHING_SIGMA_MM)
        self.assertEqual(movement.normal_fade_ratio, worker.NORMAL_FADE_RATIO)
        # Tutorial 13's ratio, as for the lungs.
        self.assertEqual(movement.normal_fade_ratio, 2.0)
        self.assertEqual(movement.slip_layer_mm, 2.0)
        self.assertTrue(movement.shared_fade_boundary)

        self.assertEqual(len(result["surfaces"]), 2)
        self.assertEqual(
            [Path(f).name for f in result["images"]],
            ["Chest_s000_ct.mha", "Chest_s050_ct.mha"],
        )
        original = itk.array_from_image(stub.ct_image()).astype(float)
        warped = [itk.imread(f) for f in result["images"]]
        for image in warped:
            stub.assert_same_grid(self, image, stub.ct_image())
        grown = itk.array_from_image(warped[1]).astype(float)
        self.assertGreater(np.abs(grown - original).max(), 1.0)
        corner = (slice(0, 3),) * 3
        np.testing.assert_allclose(grown[corner], original[corner], atol=1.0)
        self.assertEqual(Path(result["usd"]).name, "Chest_heartbeat.usd")
        stage = Usd.Stage.Open(result["usd"])
        # The shape model is one structure, kept whole in each frame.
        meshes = [p for p in stage.Traverse() if p.GetTypeName() == "Mesh"]
        self.assertEqual(len(meshes), 1)
        self.assertEqual(stage.GetEndTimeCode(), 1)
        self.assertEqual(
            [Path(f).name for f in result["motion"]],
            ["Chest_s000_motion.mha", "Chest_s050_motion.mha"],
        )
        self.assertTrue(stage.GetPrimAtPath(f"/World/Fields/{worker.MOTION_NAME}"))


if __name__ == "__main__":
    unittest.main()
