# SPDX-License-Identifier: Apache-2.0
"""Combined respiratory and cardiac simulation worker, without running the networks.

The two networks are replaced by constant displacement fields, so the tests check
the worker's own work: the arguments, the frame grid, composing the two motions on
the surfaces and the CT, and the outputs.
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "MONAIPhysioExportUSD/MONAIPhysioLib"
# The worker imports its sibling workers by module name.
sys.path.insert(0, str(LIB))
import combined_simulation_worker as worker  # noqa: E402

HAS_RUNTIME = all(
    importlib.util.find_spec(name) for name in ("monai_physio", "pxr", "pyvista")
)


class CombinedSimulationWorkerTests(unittest.TestCase):
    def test_whole_heartbeats_per_breath(self) -> None:
        self.assertEqual(worker.heartbeats_per_cycle(40, 12.0, 60.0), 5)
        # Rounded to a whole number of beats, at least one.
        self.assertEqual(worker.heartbeats_per_cycle(40, 12.0, 70.0), 6)
        self.assertEqual(worker.heartbeats_per_cycle(40, 12.0, 10.0), 1)
        # Two frames per beat is the least that shows a beat.
        self.assertEqual(worker.heartbeats_per_cycle(10, 12.0, 60.0), 5)
        with self.assertRaisesRegex(ValueError, "at least 10 frames"):
            worker.heartbeats_per_cycle(9, 12.0, 60.0)
        for frames in (1, worker.MAX_FRAMES + 1):
            with self.assertRaisesRegex(ValueError, "Frames per cycle"):
                worker.heartbeats_per_cycle(frames, 12.0, 60.0)
        for rates in ((0.0, 60.0), (12.0, 0.0)):
            with self.assertRaisesRegex(ValueError, "positive"):
                worker.heartbeats_per_cycle(40, *rates)

    def test_frame_position_loops_and_advances_each_rhythm(self) -> None:
        # 10 phases x 10 stages over 20 frames, 4 beats: the breath moves half a
        # phase and the heart 2 stages per frame.
        position = [worker.frame_position(f, 20, 10, 10, 4) for f in range(20)]
        self.assertEqual(position[0], (0, 1, 0.0, 0, 1, 0.0))
        self.assertEqual(position[1], (0, 1, 0.5, 2, 3, 0.0))
        self.assertEqual(position[2], (1, 2, 0.0, 4, 5, 0.0))
        # Both axes wrap: the frame after the last is the first again.
        self.assertEqual(position[19][1], 0)
        self.assertEqual(worker.frame_position(20, 20, 10, 10, 4), position[0])
        # A beat that does not divide the frames blends neighboring stages.
        phase, _, blend, stage, next_stage, card_blend = worker.frame_position(
            1, 40, 10, 10, 3
        )
        self.assertEqual((phase, stage, next_stage), (0, 0, 1))
        self.assertAlmostEqual(blend, 0.25)
        self.assertAlmostEqual(card_blend, 0.75)

    def test_main_passes_every_option_and_clears_the_stale_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vtp = Path(tmp) / "vtp"
            vtp.mkdir()
            (vtp / "result.json").write_text("{}")
            with patch.object(worker, "run") as run, patch.object(
                worker, "fit_organs"
            ) as fit, patch.object(worker, "gpu_status", return_value="cuda test GPU"):
                worker.main([
                    "--image", "ct.nrrd", "--name", "Chest", "--weights-dir", tmp,
                    "--vtp-dir", str(vtp), "--ct-dir", "ct", "--usd-dir", "usd",
                    "--usd-colors", "anatomy", "--slicer-color", "0.1", "0.2", "0.3",
                    "--slicer-heart-color", "0.4", "0.5", "0.6", "--frames", "30",
                    "--cycles-per-minute", "15", "--cardiac-cycles-per-minute", "75",
                    "--usd-name", "Both.usdc", "--segmenter", "totalsegmentator",
                ])
            self.assertFalse((vtp / "result.json").exists())
            fit.assert_called_once()
            self.assertEqual(fit.call_args[0][0].segmenter, "totalsegmentator")
            run.assert_called_once_with(
                Path("ct.nrrd"), "Chest", Path(tmp), vtp, Path("ct"), Path("usd"),
                "anatomy", (0.1, 0.2, 0.3), (0.4, 0.5, 0.6), 30, 15.0, 75.0,
                "Both.usdc",
            )

    def test_unusable_rates_stop_before_the_slow_steps(self) -> None:
        with patch.object(worker, "fit_organs") as fit, patch.object(
            worker, "gpu_status"
        ) as gpu:
            with self.assertRaisesRegex(ValueError, "at least"):
                worker.main([
                    "--image", "ct.nrrd", "--weights-dir", "w", "--vtp-dir", "v",
                    "--frames", "6",
                ])
        fit.assert_not_called()
        gpu.assert_not_called()

    def test_fits_the_heart_first_then_the_lungs_in_child_processes(self) -> None:
        args = worker.argparse.Namespace(
            image=Path("ct.nrrd"), name="Chest", weights_dir=Path("w"),
            vtp_dir=Path("v"), segmenter="simpleware", simpleware_exe="C:/sw/c.exe",
        )
        with patch.object(worker, "fit_in_child_process") as fit:
            worker.fit_organs(args)
        (heart, heart_argv), (lungs, lung_argv) = (c[0] for c in fit.call_args_list)
        self.assertEqual(heart.name, "cardiac_simulation_worker.py")
        self.assertEqual(lungs.name, "respiratory_simulation_worker.py")
        self.assertEqual(
            heart_argv[heart_argv.index("--segmenter") + 1], "simpleware"
        )
        self.assertEqual(
            heart_argv[heart_argv.index("--simpleware-exe") + 1], "C:/sw/c.exe"
        )
        self.assertNotIn("--segmenter", lung_argv)
        # Each fit reports into its own share of the progress bar.
        self.assertEqual(heart_argv[-3:], ["--progress-range", "0", "50"])
        self.assertEqual(lung_argv[-3:], ["--progress-range", "30", "80"])
        for argv in (heart_argv, lung_argv):
            self.assertEqual(argv[:4], ["--image", "ct.nrrd", "--name", "Chest"])


@unittest.skipUnless(HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class CombinedSimulationRunTests(unittest.TestCase):
    """run() on a synthetic chest, with constant fields for the networks."""

    SIZE = 24
    SPACING = 5.0
    # Per-voxel intensity along x, so a shift of the CT is visible exactly.
    HU_PER_VOXEL = 10

    def setUp(self) -> None:
        import itk
        import numpy as np
        import pyvista as pv

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.vtp, self.ct, self.usd = root / "vtp", root / "ct", root / "usd"
        self.vtp.mkdir()
        self.image_file = root / "ct.mha"
        ramp = (np.arange(self.SIZE) * self.HU_PER_VOXEL).astype(np.int16)
        image = itk.image_from_array(
            np.broadcast_to(ramp, (self.SIZE,) * 3).copy()
        )
        image.SetSpacing([self.SPACING] * 3)
        itk.imwrite(image, str(self.image_file))
        centre = self.SIZE * self.SPACING / 2
        # The fit outputs the single workers leave in the VTP folder.
        pv.Sphere(radius=30, center=(centre, centre, centre)).save(
            str(self.vtp / "Chest_ssm_surface.vtp")
        )
        pv.Sphere(radius=12, center=(centre + 10, centre, centre)).save(
            str(self.vtp / "Chest_heart_ssm_surface.vtp")
        )
        mask = itk.image_from_array(np.ones((self.SIZE,) * 3, np.uint8))
        mask.SetSpacing([self.SPACING] * 3)
        for mask_name in ("lung_mask", "heart_mask"):
            itk.imwrite(mask, str(self.vtp / f"Chest_{mask_name}.mha"))
        for coefficients in ("surface", "heart"):
            (self.vtp / f"Chest_{coefficients}.json").write_text("[]")

    @staticmethod
    def constant_fields(model_dir, coefficients, mesh, stages, sigma, falloff,
                        mask, grid, with_inverse, label, *rest):
        """Stand-in for the networks: the stage's index in mm along x, tenfold
        smaller for the heart, in both directions."""
        import itk
        import numpy as np

        from monai_physio import ProcessImages

        shape = itk.array_from_image(grid).shape
        per_stage = 1.0 if label == "respiratory" else 0.1

        def transform(stage_index):
            field = np.zeros((*shape, 3), np.float32)
            field[..., 0] = per_stage * stage_index
            tfm = itk.DisplacementFieldTransform[itk.D, 3].New()
            tfm.SetDisplacementField(ProcessImages().convert_array_to_image_of_vectors(
                field, ptype=itk.D, reference_image=grid
            ))
            return tfm

        forward = [transform(i) for i in range(len(stages))]
        inverse = [transform(i) for i in range(len(stages))] if with_inverse else []
        return forward, inverse

    def run_worker(self, **options):
        defaults = dict(
            ct_dir=self.ct, usd_dir=None, frames=10, breaths_per_minute=12.0,
            beats_per_minute=60.0,
        )
        with patch.object(worker, "stage_transforms", self.constant_fields):
            return worker.run(
                self.image_file, "Chest", Path(self.tmp.name), self.vtp,
                **{**defaults, **options},
            )

    def test_surfaces_and_ct_follow_the_composed_motion(self) -> None:
        import itk
        import numpy as np
        import pyvista as pv

        result = self.run_worker()
        self.assertEqual(result["beats_per_cycle"], 5)
        self.assertEqual(result["frames_per_second"], 2.0)
        self.assertEqual(result["stages"], [i / 10 for i in range(10)])
        for key in ("surfaces", "heart_surfaces", "images"):
            self.assertEqual(len(result[key]), 10)
        self.assertEqual(
            json.loads((self.vtp / "result.json").read_text()), result
        )
        lung = pv.read(str(self.vtp / "Chest_ssm_surface.vtp"))
        heart = pv.read(str(self.vtp / "Chest_heart_ssm_surface.vtp"))
        original = itk.array_from_image(itk.imread(str(self.image_file))).astype(float)
        # Frame 5 sits on breath phase 5 and, at 5 beats per breath, heartbeat
        # stage 5: 5 mm of breathing plus 0.5 mm of beating, for every point.
        shift = np.array([5.5, 0.0, 0.0])
        for organ, files, source in (
            ("lung", result["surfaces"], lung), ("heart", result["heart_surfaces"], heart)
        ):
            self.assertIn(f"Chest_{organ}_f005.vtp", files[5])
            moved = np.asarray(pv.read(files[5]).points)
            np.testing.assert_allclose(
                moved - np.asarray(source.points),
                np.broadcast_to(shift, moved.shape), atol=1e-3,
            )
            np.testing.assert_allclose(
                np.asarray(pv.read(files[0]).points), source.points, atol=1e-3
            )
        # The CT is carried by the same motion: its value at x is the original's
        # at x plus the 5.5 mm shift, 11 HU along the ramp.
        warped = itk.array_from_image(itk.imread(result["images"][5])).astype(float)
        interior = (slice(4, 18),) * 3
        np.testing.assert_allclose(
            (warped - original)[interior], 5.5 / self.SPACING * self.HU_PER_VOXEL,
            atol=1.0,
        )
        # No motion at frame 0.
        first = itk.array_from_image(itk.imread(result["images"][0])).astype(float)
        np.testing.assert_allclose(first, original, atol=1.0)
        self.assertIsNone(result["usd"])

    def test_without_ct_no_volumes_are_written(self) -> None:
        result = self.run_worker(ct_dir=None, frames=10)
        self.assertEqual(result["images"], [])
        self.assertFalse(self.ct.exists())

    def test_missing_fit_output_is_reported(self) -> None:
        (self.vtp / "Chest_heart_mask.mha").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "heart_mask"):
            self.run_worker()

    def test_usd_holds_both_organs_each_with_its_color(self) -> None:
        from pxr import Usd, UsdGeom

        lung_color, heart_color = (0.1, 0.2, 0.3), (0.9, 0.8, 0.7)
        result = self.run_worker(
            ct_dir=None, usd_dir=self.usd, lung_color=lung_color,
            heart_color=heart_color, usd_name="Both.usd",
        )
        stage = Usd.Stage.Open(result["usd"])
        self.assertEqual(Path(result["usd"]).name, "Both.usd")
        meshes = {
            p.GetName(): p for p in stage.Traverse() if p.GetTypeName() == "Mesh"
        }
        self.assertEqual(set(meshes), {"lung", "heart"})
        self.assertEqual(stage.GetEndTimeCode(), 9)
        for organ, color in (("lung", lung_color), ("heart", heart_color)):
            primvar = UsdGeom.PrimvarsAPI(meshes[organ]).GetPrimvar("displayColor")
            for time in (0.0, 9.0):
                self.assertEqual(
                    tuple(round(c, 3) for c in primvar.Get(time)[0]), color
                )

    def test_anatomy_materials_are_bound_per_organ(self) -> None:
        from pxr import Usd, UsdShade

        result = self.run_worker(
            ct_dir=None, usd_dir=self.usd, usd_colors="anatomy"
        )
        stage = Usd.Stage.Open(result["usd"])
        materials = {
            p.GetName(): UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
            for p in stage.Traverse() if p.GetTypeName() == "Mesh"
        }
        self.assertEqual(
            {k: v.GetPath().name for k, v in materials.items()},
            {"lung": "OmniSurface_Lung", "heart": "OmniSurface_Heart"},
        )


if __name__ == "__main__":
    unittest.main()
