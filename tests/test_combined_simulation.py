# SPDX-License-Identifier: Apache-2.0
"""Combined respiratory and cardiac simulation worker, without running the networks.

The two networks are replaced by stand-ins, so the tests check the worker's own
work: the arguments, the frame grid, composing the two motions on the surfaces
and the CT, and the outputs. Linear motions that do not commute stand in for
stage_transforms when the composition is checked; analytic networks, under
MONAI-Physio's own smoothing and restriction, when stage_transforms and the
error of the lungs' first-order composition are.
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "MONAIPhysioUSDViewer/MONAIPhysioLib"
# The worker imports its sibling workers by module name.
sys.path.insert(0, str(LIB))
import combined_simulation_worker as worker  # noqa: E402
import motion_network_stub as stub  # noqa: E402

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
                    "--usd-name", "Both.usdc", "--segmenter", "nvsegment",
                    "--motion-dir", "motion",
                ])
            self.assertFalse((vtp / "result.json").exists())
            fit.assert_called_once()
            self.assertEqual(fit.call_args[0][0].segmenter, "nvsegment")
            run.assert_called_once_with(
                Path("ct.nrrd"), "Chest", Path(tmp), vtp, Path("ct"), Path("usd"),
                "anatomy", (0.1, 0.2, 0.3), (0.4, 0.5, 0.6), 30, 15.0, 75.0,
                "Both.usdc", motion_dir=Path("motion"),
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




class LinearRhythm:
    """One rhythm of the run() stand-in, at stage value a.

    The organ's own, exact motion is a (G + W)(x - c) and the restricted field
    that moves the other organ and the CT is a G (x - c). W turns about the z
    axis, so on the organ's sphere around c it slides tangentially; the
    restriction drops it. The columns of G for y are along y only, so near the
    sphere's +-x poles, where x is the normal, neither W nor the inverse of
    I + a G moves anything along x.
    """

    def __init__(self, centre, gradient, turn) -> None:
        import numpy as np

        self.centre = np.asarray(centre, dtype=np.float64)
        self.gradient = np.asarray(gradient, dtype=np.float64)
        self.turn = turn * np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0] * 3])

    def own(self, points, a):
        return points + a * (points - self.centre) @ (self.gradient + self.turn).T

    def restricted(self, points, a):
        return points + a * (points - self.centre) @ self.gradient.T

    def restricted_inverse(self, points, a):
        import numpy as np

        inverse = np.linalg.inv(np.eye(3) + a * self.gradient)
        return self.centre + (points - self.centre) @ inverse.T


HEART_CENTRE = tuple(c + o for c, o in zip(stub.CENTRE, (10.0, 0.0, 0.0)))
# A steep CT ramp, 40 HU per mm along physical x, so the warped CT shows where
# each point came from to about 0.03 mm.
RAMP_HU_PER_VOXEL = 200


def ramp_hu(points):
    """The stand-in CT's value at physical points, from its ramp along i."""
    import numpy as np

    offsets = np.asarray(points, dtype=np.float64) - np.asarray(stub.ORIGIN)
    i = offsets @ np.asarray(stub.DIRECTION)[:, 0] / stub.SPACING
    return RAMP_HU_PER_VOXEL * i


def sample(image, points):
    """Image values at physical points, linearly interpolated."""
    import itk
    import numpy as np

    values = itk.image_from_array(itk.array_from_image(image).astype(np.float32))
    values.CopyInformation(image)
    interpolator = itk.LinearInterpolateImageFunction.New(values)
    return np.array([interpolator.Evaluate([float(c) for c in p]) for p in points])


@unittest.skipUnless(HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class CombinedSimulationRunTests(unittest.TestCase):
    """run() on a synthetic chest, with linear motions standing in for stage_transforms.

    The chest is the stub's, with its non-identity origin and direction. The
    two rhythms' motions vary in space and around different centres, so
    composing them in the other order gives other points (see
    LinearRhythm).
    """

    RHYTHMS = {
        "respiratory": LinearRhythm(
            stub.CENTRE, ((0.10, 0.0, 0.20), (0.0, 0.10, 0.0), (0.05, 0.0, 0.30)), 0.1
        ),
        "cardiac": LinearRhythm(
            HEART_CENTRE,
            ((0.30, 0.0, -0.10), (0.0, 0.20, 0.0), (0.10, 0.0, -0.10)),
            0.2,
        ),
    }

    def setUp(self) -> None:
        import itk
        import pyvista as pv

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.vtp, self.ct, self.usd = root / "vtp", root / "ct", root / "usd"
        self.vtp.mkdir()
        self.image_file = root / "ct.mha"
        itk.imwrite(stub.ct_image(RAMP_HU_PER_VOXEL), str(self.image_file))
        # The fit outputs the single workers leave in the VTP folder.
        pv.Sphere(
            radius=30, center=stub.CENTRE, theta_resolution=60, phi_resolution=60
        ).save(str(self.vtp / "Chest_ssm_surface.vtp"))
        pv.Sphere(
            radius=12, center=HEART_CENTRE, theta_resolution=40, phi_resolution=40
        ).save(str(self.vtp / "Chest_heart_ssm_surface.vtp"))
        itk.imwrite(stub.sphere_mask(30.0), str(self.vtp / "Chest_lung_mask.mha"))
        itk.imwrite(
            stub.sphere_mask(12.0, HEART_CENTRE), str(self.vtp / "Chest_heart_mask.mha")
        )
        for coefficients in ("surface", "heart"):
            (self.vtp / f"Chest_{coefficients}.json").write_text("[]")
        self.calls = {}

    def linear_stage_transforms(
        self, model_dir, coefficients, mesh_file, stages, sigma, mask, grid,
        with_inverse, label, phases, start, end, log_level, fade, pushed,
    ):
        """Stand-in for stage_transforms: the rhythm's LinearRhythm at each stage."""
        import itk
        import numpy as np
        import pyvista as pv
        from monai_physio import ProcessImages

        rhythm = self.RHYTHMS[label]
        self.calls[label] = dict(
            model=Path(model_dir).name, coefficients=Path(coefficients).name,
            mesh=Path(mesh_file).name, sigma=sigma, fade=fade,
            mask=itk.array_from_image(mask).copy(),
        )
        reference = np.asarray(pv.read(str(mesh_file)).points, dtype=np.float64)
        surfaces = [rhythm.own(reference, a).astype(np.float32) for a in stages]
        pushed_points = [
            [
                rhythm.restricted(np.asarray(points, np.float64), a).astype(np.float32)
                for points in pushed
            ]
            for a in stages
        ]
        inverse = []
        if with_inverse:
            points = stub.image_points(grid)
            for a in stages:
                field = rhythm.restricted_inverse(points, a) - points
                transform = itk.DisplacementFieldTransform[itk.D, 3].New()
                transform.SetDisplacementField(
                    ProcessImages().convert_array_to_image_of_vectors(
                        field.astype(np.float32), ptype=itk.D, reference_image=grid
                    )
                )
                inverse.append(transform)
        return surfaces, pushed_points, inverse

    def run_worker(self, **options):
        defaults = dict(
            ct_dir=self.ct, usd_dir=None, frames=10, breaths_per_minute=12.0,
            beats_per_minute=60.0,
        )
        with patch.object(worker, "stage_transforms", self.linear_stage_transforms):
            return worker.run(
                self.image_file, "Chest", Path(self.tmp.name), self.vtp,
                **{**defaults, **options},
            )

    def test_each_rhythm_is_inferred_for_its_own_organ(self) -> None:
        import itk
        import numpy as np
        from monai_physio import ProcessImages, ProcessTransforms

        self.run_worker(ct_dir=None)
        grid = ProcessImages().resample_image_by_scale(
            worker.read_ct(self.image_file, quiet=True), worker.DEFORMATION_FIELD_SCALE
        )
        for label, model, coefficients, mesh, organ_mask, sigma, fade in (
            ("cardiac", worker.cardiac.WEIGHTS_SUBFOLDER, "Chest_heart.json",
             "Chest_heart_ssm_surface.vtp", "Chest_heart_mask.mha",
             worker.CARDIAC_SIGMA_MM, worker.CARDIAC_NORMAL_FADE_RATIO),
            ("respiratory", worker.respiratory.WEIGHTS_SUBFOLDER, "Chest_surface.json",
             "Chest_ssm_surface.vtp", "Chest_lung_mask.mha",
             worker.RESPIRATORY_SIGMA_MM, worker.RESPIRATORY_NORMAL_FADE_RATIO),
        ):
            call = self.calls[label]
            self.assertEqual(
                (call["model"], call["coefficients"], call["mesh"], call["sigma"],
                 call["fade"]),
                (model, coefficients, mesh, sigma, fade),
            )
            expected = itk.array_from_image(worker.binary_mask_on_grid(
                itk.imread(str(self.vtp / organ_mask)), grid, ProcessTransforms()
            ))
            np.testing.assert_array_equal(call["mask"], expected)
        # The two masks differ, so a swap would show.
        self.assertNotEqual(
            int(self.calls["cardiac"]["mask"].sum()),
            int(self.calls["respiratory"]["mask"].sum()),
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
        for file in result["images"]:
            stub.assert_same_grid(self, itk.imread(file), stub.ct_image())
        lungs = np.asarray(pv.read(str(self.vtp / "Chest_ssm_surface.vtp")).points,
                           dtype=np.float64)
        heart = np.asarray(
            pv.read(str(self.vtp / "Chest_heart_ssm_surface.vtp")).points,
            dtype=np.float64,
        )
        breath, beat = self.RHYTHMS["respiratory"], self.RHYTHMS["cardiac"]
        # At 5 beats per breath, frame f sits on breath phase f and heartbeat
        # stage 5f mod 10, both exactly.
        for frame, a, b in ((0, 0.0, 0.0), (3, 0.3, 0.5), (5, 0.5, 0.5)):
            moved = {
                organ: np.asarray(pv.read(result[key][frame]).points, np.float64)
                for organ, key in (("lungs", "surfaces"), ("heart", "heart_surfaces"))
            }
            # Lungs: pushed by the heart, plus their own exact breath at the
            # reference vertex, C_s(x) + u_R,p(x).
            expected_lungs = beat.restricted(lungs, b) + breath.own(lungs, a) - lungs
            # Heart: its own exact beat, moved by the breath, R_p(x + u_C,s(x)).
            expected_heart = breath.restricted(beat.own(heart, b), a)
            np.testing.assert_allclose(moved["lungs"], expected_lungs, atol=1e-3)
            np.testing.assert_allclose(moved["heart"], expected_heart, atol=1e-3)

            # The CT is resampled through C_s^-1(R_p^-1(y)): at every vertex it
            # shows the original CT there, within the 1 HU rounding of int16.
            warped = itk.imread(result["images"][frame])
            for points in moved.values():
                came_from = beat.restricted_inverse(
                    breath.restricted_inverse(points, a), b
                )
                np.testing.assert_allclose(
                    sample(warped, points), ramp_hu(came_from), atol=2.0
                )
            # Across the boundary the CT moves with the meshes: near each
            # sphere's +-x poles, where x is the normal, it shows the vertex's
            # reference position along x. The heart's mesh, which the CT's
            # inverse undoes exactly but for its tangential turn, agrees to
            # 0.1 mm. The lungs' first-order composition leaves out at most
            # a |G_R| |C_s(x) - x| (G_R the breath's restricted gradient).
            first_order = a * np.linalg.norm(breath.gradient, 2) * np.linalg.norm(
                beat.restricted(lungs, b) - lungs, axis=1
            )
            for organ, reference, centre, tolerance_mm in (
                ("heart", heart, beat.centre, np.zeros(len(heart))),
                ("lungs", lungs, breath.centre, first_order),
            ):
                offsets = reference - centre
                poles = np.abs(offsets[:, 0]) > 0.99 * np.linalg.norm(offsets, axis=1)
                self.assertGreaterEqual(poles.sum(), 2)
                across_mm = (
                    sample(warped, moved[organ][poles]) - ramp_hu(reference[poles])
                ) / (RAMP_HU_PER_VOXEL / stub.SPACING)
                self.assertTrue(
                    np.all(np.abs(across_mm) <= tolerance_mm[poles] + 0.1),
                    (organ, frame, across_mm),
                )
        # The stand-in's rhythms do not commute, so these checks tell the
        # orders apart: the other orders move points 0.1 mm or more.
        a = b = 0.5
        for swapped, expected in (
            (beat.restricted(breath.own(lungs, a), b),
             beat.restricted(lungs, b) + breath.own(lungs, a) - lungs),
            (breath.restricted(beat.restricted(lungs, b), a),
             beat.restricted(lungs, b) + breath.own(lungs, a) - lungs),
            (breath.restricted(heart, a) + beat.own(heart, b) - heart,
             breath.restricted(beat.own(heart, b), a)),
        ):
            self.assertGreater(np.abs(swapped - expected).max(), 0.1)
        # No motion at frame 0.
        first = itk.array_from_image(itk.imread(result["images"][0])).astype(float)
        original = itk.array_from_image(itk.imread(str(self.image_file))).astype(float)
        np.testing.assert_allclose(first, original, atol=1.0)
        self.assertIsNone(result["usd"])

    def test_motion_fields_compose_the_beat_and_the_breath(self) -> None:
        import itk
        import numpy as np
        from pxr import Usd, UsdGeom

        result = self.run_worker(
            ct_dir=None, usd_dir=self.usd, motion_dir=Path(self.tmp.name) / "motion",
            frames=20,
        )
        self.assertEqual(len(result["motion"]), 20)
        breath, beat = self.RHYTHMS["respiratory"], self.RHYTHMS["cardiac"]

        def moved(points, a, b):
            return breath.restricted(beat.restricted(points, b), a)

        # At 5 beats per breath over 20 frames, frame f sits on breath phase f / 2
        # and heartbeat stage 5f / 2: odd frames blend the stages around them.
        for frame, corners in (
            (0, [(0.0, 0.0)]),
            (6, [(0.3, 0.5)]),
            (3, [(0.1, 0.7), (0.1, 0.8), (0.2, 0.7), (0.2, 0.8)]),
        ):
            field = itk.imread(result["motion"][frame])
            stub.assert_same_grid(self, field, stub.ct_image())
            points = stub.image_points(field)
            expected = np.mean([moved(points, a, b) - points for a, b in corners], axis=0)
            np.testing.assert_allclose(
                itk.array_from_image(field), expected, atol=1e-3
            )
        # The other order moves points elsewhere, so the check tells them apart.
        points = stub.image_points(stub.ct_image())
        swapped = beat.restricted(breath.restricted(points, 0.3), 0.5)
        self.assertGreater(np.abs(swapped - moved(points, 0.3, 0.5)).max(), 0.1)

        stage = Usd.Stage.Open(result["usd"])
        prim = stage.GetPrimAtPath(f"/World/Fields/{worker.MOTION_NAME}")
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:displacement_m")
        self.assertEqual(primvar.GetTimeSamples(), [float(i) for i in range(20)])

    def test_without_ct_no_volumes_are_written(self) -> None:
        result = self.run_worker(ct_dir=None, frames=10)
        self.assertEqual(result["images"], [])
        self.assertEqual(result["motion"], [])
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


@unittest.skipUnless(HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class ChestMotionTests(unittest.TestCase):
    """run() with MONAI-Physio's own smoothing and restriction, on touching organs.

    The lungs are a 100 mm sphere and the heart a 50 mm one touching it at
    the lungs' +x pole, on a CT of 1 mm voxels (so a deformation grid of
    3.3 mm). Analytic networks of clinical size stand in for the real ones,
    over four stages each, and frame f sits on breath phase f and heartbeat
    stage f. The breath moves the lungs by sin(pi p) B (x - apex): 15 mm at
    the base over their 100 mm height, up to 19 mm at its lateral edge, and
    the further from the heart, the more the lungs move down, so the heart's
    push changes the breath it meets. The heart contracts by 4 mm, then
    expands by as much, and twists by 2 mm, with sin(2 pi s).
    """

    LUNG_CENTRE = (20.0, -30.0, -150.0)
    LUNG_RADIUS = 50.0
    HEART_RADIUS = 25.0
    HEART_CENTRE = (95.0, -30.0, -150.0)
    BREATH = ((0.06, 0.0, 0.0), (0.0, 0.06, 0.0), (0.08, 0.0, 0.15))
    CONTRACTION_MM = 4.0
    TWIST_MM = 2.0
    STAGES = [0.0, 0.25, 0.5, 0.75]

    @classmethod
    def setUpClass(cls) -> None:
        import itk
        import numpy as np
        import pyvista as pv

        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.vtp = root / "vtp"
        cls.vtp.mkdir()
        cls.image_file = root / "ct.mha"
        cls.lung_mesh = pv.Sphere(
            radius=cls.LUNG_RADIUS, center=cls.LUNG_CENTRE,
            theta_resolution=72, phi_resolution=72,
        )
        cls.heart_mesh = pv.Sphere(
            radius=cls.HEART_RADIUS, center=cls.HEART_CENTRE,
            theta_resolution=48, phi_resolution=48,
        )
        cls.lung_mesh.save(str(cls.vtp / "Chest_ssm_surface.vtp"))
        cls.heart_mesh.save(str(cls.vtp / "Chest_heart_ssm_surface.vtp"))
        # A 1 mm CT 25 mm beyond both organs, in the stub's direction (x and
        # y flipped): its origin is the corner of largest x and y.
        centres = np.array([cls.LUNG_CENTRE, cls.HEART_CENTRE])
        radii = np.array([[cls.LUNG_RADIUS], [cls.HEART_RADIUS]])
        low = (centres - radii).min(axis=0) - 25.0
        high = (centres + radii).max(axis=0) + 25.0
        size = np.ceil(high - low).astype(int) + 1
        origin = (float(high[0]), float(high[1]), float(low[2]))
        ct = stub.on_grid(np.zeros(size[::-1], np.int16), 1.0, origin)
        itk.imwrite(ct, str(cls.image_file))
        points = stub.image_points(ct)
        for organ, centre, radius in (
            ("lung", cls.LUNG_CENTRE, cls.LUNG_RADIUS),
            ("heart", cls.HEART_CENTRE, cls.HEART_RADIUS),
        ):
            inside = np.linalg.norm(points - np.asarray(centre), axis=-1) <= radius
            itk.imwrite(
                stub.on_grid(inside.astype(np.uint8), 1.0, origin),
                str(cls.vtp / f"Chest_{organ}_mask.mha"),
            )
        del points
        for coefficients in ("surface", "heart"):
            (cls.vtp / f"Chest_{coefficients}.json").write_text("[0.0]")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    @staticmethod
    def breath_amplitude(stage):
        import math

        return math.sin(math.pi * stage)

    def breath(self, points, stage):
        """The lungs' breathing displacement at points, sin(pi p) B (x - apex)."""
        import numpy as np

        apex = np.asarray(self.LUNG_CENTRE) + (0.0, 0.0, self.LUNG_RADIUS)
        gradient = self.breath_amplitude(stage) * np.asarray(self.BREATH)
        return (points - apex) @ gradient.T

    def beat(self, points, stage):
        """The heart's displacement at points: inward, then outward, and around z."""
        import math

        import numpy as np

        offsets = points - np.asarray(self.HEART_CENTRE)
        normals = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
        twist = np.cross([0.0, 0.0, 1.0], normals)
        return math.sin(2.0 * math.pi * stage) * (
            -self.CONTRACTION_MM * normals + self.TWIST_MM * twist
        )

    @staticmethod
    def still(points, stage):
        import numpy as np

        return np.zeros_like(points)

    def run_chest(self, breath, beat):
        """run() with the given motions; stage_transforms' results, lungs, hearts."""
        import contextlib
        import io

        import numpy as np
        import pyvista as pv

        recorded = {}
        real = worker.stage_transforms

        def recording(*args):
            recorded[args[8]] = real(*args)
            return recorded[args[8]]

        out = Path(self.tmp.name) / "out"
        with (
            stub.analytic_networks({
                worker.respiratory.WEIGHTS_SUBFOLDER: (self.lung_mesh, breath),
                worker.cardiac.WEIGHTS_SUBFOLDER: (self.heart_mesh, beat),
            }),
            patch.object(worker, "stage_transforms", recording),
            patch.object(worker, "RESPIRATORY_STAGES", self.STAGES),
            patch.object(worker, "CARDIAC_STAGES", self.STAGES),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = worker.run(
                self.image_file, "Chest", out, self.vtp, frames=len(self.STAGES),
                breaths_per_minute=12.0, beats_per_minute=12.0,
            )
        lungs, hearts = (
            [np.asarray(pv.read(file).points, dtype=np.float64) for file in files]
            for files in (result["surfaces"], result["heart_surfaces"])
        )
        return recorded, lungs, hearts

    def test_lungs_first_order_error_is_bounded_and_below_a_millimetre(self) -> None:
        """The lungs are C_s(x) + u_R,p(x), the first-order approximation of
        R_p(C_s(x)) = C_s(x) + u_R,p(C_s(x)). The error it leaves out,
        |u_R,p(C_s(x)) - u_R,p(x)|, is at most the largest gradient of u_R,p
        times the heart's push |C_s(x) - x|: here, with a linear breath,
        sin(pi p) |B| |C_s(x) - x|, |B| (its largest stretch) 0.17 times a
        push of at most 5 mm. The reference evaluates the analytic breath at
        C_s(x)."""
        import numpy as np

        recorded, lungs, hearts = self.run_chest(self.breath, self.beat)
        _, lungs_pushed, _ = recorded["cardiac"]
        x = np.asarray(self.lung_mesh.points, dtype=np.float64)
        stretch = float(np.linalg.norm(np.asarray(self.BREATH), 2))
        errors, pushes, breaths = [], [], []
        for frame, stage in enumerate(self.STAGES):
            pushed = np.asarray(lungs_pushed[frame][0], dtype=np.float64)
            np.testing.assert_allclose(
                lungs[frame], pushed + self.breath(x, stage), atol=1e-3
            )
            exact = pushed + self.breath(pushed, stage)
            error = np.linalg.norm(lungs[frame] - exact, axis=1)
            push = np.linalg.norm(pushed - x, axis=1)
            bound = self.breath_amplitude(stage) * stretch * push
            self.assertTrue(np.all(error <= bound + 1e-3), frame)
            errors.append(error[push > 0.1])
            pushes.append(push)
            breaths.append(np.linalg.norm(self.breath(x, stage), axis=1))
        error = np.concatenate(errors)
        largest_push = float(np.max(pushes))
        largest_breath = float(np.max(breaths))
        # Clinically sized: a breath of 10-20 mm and a push of 2-5 mm.
        self.assertTrue(10.0 <= largest_breath <= 20.0, largest_breath)
        self.assertTrue(2.0 <= largest_push <= 5.0, largest_push)
        self.assertLess(error.max(), 1.0)
        contact = self.interpenetration(lungs, hearts)
        print(
            "\nLung first-order error over the lung vertices the heart pushes "
            f"more than 0.1 mm ({error.size} over {len(self.STAGES)} frames): "
            f"max {error.max():.3f} mm, p95 {np.percentile(error, 95):.3f} mm; "
            f"bound {stretch:.2f} x largest push {largest_push:.2f} mm = "
            f"{stretch * largest_push:.3f} mm; largest breath "
            f"{largest_breath:.2f} mm.\nLung-heart interpenetration per frame: "
            + "; ".join(
                f"f{frame}: {n_heart} heart vertices in the lungs (deepest "
                f"{heart_depth:.2f} mm), {n_lung} lung vertices in the heart "
                f"(deepest {lung_depth:.2f} mm)"
                for frame, (n_heart, heart_depth, n_lung, lung_depth)
                in enumerate(contact)
            ),
            flush=True,
        )

    def interpenetration(self, lungs, hearts):
        """Per frame, the heart vertices inside the lungs and the lung vertices
        inside the heart, each with the deepest one's depth in mm."""
        import numpy as np

        counts = []
        for lung_points, heart_points in zip(lungs, hearts):
            lung, heart = self.lung_mesh.copy(), self.heart_mesh.copy()
            lung.points, heart.points = lung_points, heart_points
            row = []
            for inner, outer in ((heart, lung), (lung, heart)):
                distance = np.asarray(
                    inner.compute_implicit_distance(outer)["implicit_distance"]
                )
                inside = distance < 0.0
                depth = float(-distance.min()) if inside.any() else 0.0
                row += [int(inside.sum()), depth]
            counts.append(tuple(row))
        return counts

    def test_each_organ_follows_its_own_network_exactly(self) -> None:
        """With the other organ still, each mesh is the network's exact surface:
        the fitted points plus its displacements, to float32 rounding."""
        import numpy as np

        for organ, breath, beat in (
            ("lungs", self.breath, self.still), ("heart", self.still, self.beat),
        ):
            _, lungs, hearts = self.run_chest(breath, beat)
            mesh, moved, motion = (
                (self.lung_mesh, lungs, breath) if organ == "lungs"
                else (self.heart_mesh, hearts, beat)
            )
            reference = np.asarray(mesh.points, dtype=np.float32)
            for frame, stage in enumerate(self.STAGES):
                network = motion(np.asarray(mesh.points, np.float64), stage)
                np.testing.assert_allclose(
                    moved[frame], reference + network.astype(np.float32),
                    atol=1e-4, rtol=0, err_msg=f"{organ}, frame {frame}",
                )


@unittest.skipUnless(HAS_RUNTIME, "needs MONAI-Physio, OpenUSD and PyVista")
class StageTransformsTests(unittest.TestCase):
    """stage_transforms with MONAI-Physio's own restriction and a stand-in network."""

    def transforms(self, with_inverse, swirl_mm_per_stage=0.0, pushed=None):
        """stage_transforms of a sphere that grows by 5 mm per stage, and
        slides around its z axis by swirl_mm_per_stage, pushing a point on its
        +x side and one near the grid's first corner: the sphere's surfaces,
        the pushed points and the inverse fields of each stage, the
        shared-boundary calls, the sphere and the points pushed."""
        import contextlib
        import io
        import logging

        import numpy as np
        from monai_physio import WorkflowInferMovement

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        mesh = stub.write_fit(
            root, root / "ct.mha", "Chest_heart.json", "Chest_heart_ssm_surface.vtp",
            "Chest_heart_mask.mha",
        )
        # Points in physical space: the sphere's +x side and a point near the
        # grid's first corner, whose physical x and y run opposite to i and j.
        probes = np.array([
            np.asarray(stub.CENTRE) + (stub.RADIUS, 0.0, 0.0),
            stub.physical_point((2.0, 2.0, 2.0)),
        ])
        boundary = WorkflowInferMovement.create_zero_displacement_distance_map
        with (
            stub.radial_network(mesh, swirl_mm_per_stage=swirl_mm_per_stage),
            patch.object(
                WorkflowInferMovement, "create_zero_displacement_distance_map",
                autospec=True, side_effect=boundary,
            ) as shared,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            surfaces, pushed_points, inverse = worker.stage_transforms(
                root / "weights", root / "Chest_heart.json",
                root / "Chest_heart_ssm_surface.vtp", [0.0, 0.5],
                worker.CARDIAC_SIGMA_MM, stub.sphere_mask(), stub.ct_image(),
                with_inverse, "cardiac", worker.PhaseProgress(), 60, 70,
                logging.WARNING, worker.CARDIAC_NORMAL_FADE_RATIO, [probes],
            )
        return surfaces, pushed_points, inverse, shared, mesh, probes

    def test_fields_move_the_organ_and_fade_outside_it(self) -> None:
        import numpy as np

        surfaces, pushed, inverse, shared, _, probes = self.transforms(
            with_inverse=True
        )
        self.assertEqual((len(surfaces), len(pushed), len(inverse)), (2, 2, 2))
        # One shared boundary per direction, over every stage.
        self.assertEqual(
            [call.kwargs["direction"] for call in shared.call_args_list],
            ["forward", "inverse"],
        )
        for call in shared.call_args_list:
            movement = call.args[0]
            self.assertEqual(list(call.args[2]), [0.0, 0.5])
            self.assertEqual(movement.smoothing_sigma_mm, worker.CARDIAC_SIGMA_MM)
            self.assertEqual(
                movement.normal_fade_ratio, worker.CARDIAC_NORMAL_FADE_RATIO
            )
            self.assertEqual(movement.slip_layer_mm, 2.0)
        surface, corner = probes
        # Stage 0 moves nothing.
        np.testing.assert_allclose(pushed[0][0], probes, atol=1e-4)
        for point in (surface, corner):
            np.testing.assert_allclose(
                inverse[0].TransformPoint(point.tolist()), point, atol=1e-6
            )
        # Stage 0.5 grows the sphere by 2.5 mm: the forward field pushes its
        # +x side along +x and the inverse field takes it back along -x; the
        # far corner moves with neither.
        moved = {
            "forward": pushed[1][0],
            "inverse": np.array(
                [inverse[1].TransformPoint(p.tolist()) for p in probes]
            ),
        }
        for direction, outward in (("forward", 1.0), ("inverse", -1.0)):
            self.assertGreater(outward * (moved[direction][0, 0] - surface[0]), 0.5)
            self.assertAlmostEqual(moved[direction][0, 1], surface[1], places=3)
            np.testing.assert_allclose(moved[direction][1], corner, atol=1e-3)

    def test_own_surface_is_the_networks_exact_surface(self) -> None:
        """The organ's own surface is the network's prediction at its
        vertices, not smoothed: the sliding at the sphere's equator, which the
        smoothed and restricted fields would partly drop, is kept in full."""
        import numpy as np

        surfaces, _, _, _, mesh, _ = self.transforms(
            with_inverse=False, swirl_mm_per_stage=5.0
        )
        network = stub.RadialMotionNetwork(mesh, 5.0, Path("."), 5.0)
        reference = np.asarray(mesh.points, dtype=np.float32)
        for surface, stage in zip(surfaces, (0.0, 0.5)):
            self.assertEqual(surface.shape, reference.shape)
            np.testing.assert_allclose(
                surface, reference + network.predict(None, stage), atol=1e-5, rtol=0
            )

    def test_a_surface_of_another_topology_is_refused(self) -> None:
        import numpy as np
        from monai_physio import WorkflowInferMovement

        rasterize = WorkflowInferMovement.create_deformation_field

        def reordered(*args, **kwargs):
            fields = rasterize(*args, **kwargs)
            faces = np.asarray(fields["deformed_surface"].faces).copy()
            faces[[1, 2]] = faces[[2, 1]]
            fields["deformed_surface"].faces = faces
            return fields

        with patch.object(
            WorkflowInferMovement, "create_deformation_field", autospec=True,
            side_effect=reordered,
        ), self.assertRaisesRegex(ValueError, "topology of the fitted mesh"):
            self.transforms(with_inverse=False)

    def test_without_the_ct_only_forward_fields_are_built(self) -> None:
        surfaces, pushed, inverse, shared, _, _ = self.transforms(with_inverse=False)
        self.assertEqual((len(surfaces), len(pushed), inverse), (2, 2, []))
        self.assertEqual(
            [call.kwargs["direction"] for call in shared.call_args_list], ["forward"]
        )


if __name__ == "__main__":
    unittest.main()
