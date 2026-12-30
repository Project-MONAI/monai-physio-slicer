# SPDX-License-Identifier: Apache-2.0
"""Small synthetic surfaces test coordinate arithmetic and color association.

VTK executes the real geometry pipeline; only MRML access and remote transport
are mocked. USD tests require the full MONAI-Physio environment.
"""

from __future__ import annotations

import importlib.util
import io
import json
import locale
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import vtk


ROOT = Path(__file__).resolve().parents[1]


def load_file(name: str, path: Path) -> Any:
    """Load standalone helpers without importing the AI dependency stack."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


snapshot_module = load_file(
    "ModelSnapshot",
    ROOT / "MONAIPhysioUSDViewer/MONAIPhysioLib/snapshot.py",
)
worker = load_file(
    "slicer_export_worker", ROOT / "MONAIPhysioUSDViewer/MONAIPhysioLib/export_worker.py"
)


def model_fixture() -> tuple[Any, Any, Any]:
    """A single quad with a world translation; no images or external data."""
    plane = vtk.vtkPlaneSource()
    plane.SetOrigin(10, 20, 30)
    plane.SetPoint1(20, 20, 30)
    plane.SetPoint2(10, 40, 30)
    plane.Update()
    poly = vtk.vtkPolyData()
    poly.DeepCopy(plane.GetOutput())
    display = Mock()
    defaults = {
        "Representation": 2, "TextureImageDataConnection": None, "Clipping": 0,
        "FrontfaceCulling": 0, "NumberOfViewNodeIDs": 0,
        "Color": (0.8, 0.3, 0.1), "Opacity": 0.4, "Visibility": 1,
        "Visibility3D": 1, "BackfaceCulling": 1, "Ambient": 0.0,
        "Diffuse": 1.0, "Specular": 0.2, "Power": 20,
        "Lighting": 1, "Interpolation": 1, "ScalarVisibility": 0,
        "ScalarRange": (0.0, 1.0), "ScalarRangeFlag": 0,
        "ActiveScalarName": "value", "ActiveAttributeLocation": 0,
        "ColorNode": None, "FolderDisplayOverrideAllowed": 0,
    }
    for key, value in defaults.items():
        getattr(display, "Get" + key).return_value = value
    for index, name in enumerate(("UseManualScalarRange", "UseDataScalarRange",
                                  "UseColorNodeScalarRange", "UseDataTypeScalarRange",
                                  "UseDirectMapping")):
        setattr(display, name, index)
    model = Mock()
    model.IsA.return_value = True
    model.GetPolyData.return_value = poly
    model.GetDisplayNode.return_value = display
    model.GetNumberOfDisplayNodes.return_value = 1
    model.GetAttributeNames.side_effect = lambda a: a.InsertNextValue("anatomy")
    model.GetAttribute.return_value = "heart"
    model.GetName.return_value = "Left ventricle / test"
    model.GetID.return_value = "vtkMRMLModelNode1"
    model.GetTransformNodeID.return_value = "Transform1"
    transform = vtk.vtkTransform()
    transform.Translate(100, 200, 300)
    model.GetParentTransformNode.return_value = transform
    return model, display, poly


class CaptureTests(unittest.TestCase):
    """Verify real VTK geometry capture independently of Slicer's GUI."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        api = types.SimpleNamespace(
            GetTransformBetweenNodes=lambda parent, target, result: (
                result.Concatenate(parent)
            )
        )
        self.fake_slicer = types.SimpleNamespace(vtkMRMLTransformNode=api)
        # Not patch.dict: it would also forget the VTK modules that are first
        # imported during a test, and loading those twice crashes PyVista.
        sys.modules["slicer"] = self.fake_slicer
        self.addCleanup(sys.modules.pop, "slicer")
        self.model, self.display, self.poly = model_fixture()

    def capture(self) -> tuple[dict[str, Any], Any]:
        """Capture, reload the VTP and return the metadata and geometry."""
        path = snapshot_module.capture_model(self.model, self.path)
        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(self.path / "model.vtp"))
        reader.Update()
        return json.loads(path.read_text()), reader.GetOutput()

    def test_world_transform_and_source_unchanged(self) -> None:
        before = self.poly.GetPoint(0)
        metadata, result = self.capture()
        self.assertEqual(result.GetPoint(0), (110.0, 220.0, 330.0))
        self.assertEqual(self.poly.GetPoint(0), before)
        self.assertEqual(result.GetNumberOfPolys(), 2)
        self.assertEqual(metadata["attributes"], {"anatomy": "heart"})
        self.assertEqual(metadata["display"]["opacity"], 0.4)

    def test_non_linear_transform(self) -> None:
        source = vtk.vtkPoints()
        target = vtk.vtkPoints()
        for p, q in [((0, 0, 0), (0, 0, 0)), ((100, 0, 0), (100, 0, 0)),
                     ((0, 100, 0), (0, 100, 0)), ((0, 0, 100), (20, 0, 100))]:
            source.InsertNextPoint(p)
            target.InsertNextPoint(q)
        warp = vtk.vtkThinPlateSplineTransform()
        warp.SetSourceLandmarks(source)
        warp.SetTargetLandmarks(target)
        warp.SetBasisToR()
        self.model.GetParentTransformNode.return_value = warp
        _, result = self.capture()
        expected = warp.TransformPoint(self.poly.GetPoint(0))
        for actual, wanted in zip(result.GetPoint(0), expected):
            self.assertAlmostEqual(actual, wanted, places=4)

    def test_mirroring_transform_keeps_faces_outward(self) -> None:
        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(10.0)
        for scale in ((1, 1, 1), (-1, 1, 1), (-1, -1, 1), (-1, -1, -1)):
            for with_normals in (True, False):
                for interpolation in (0, 1):  # flat, Gouraud
                    with self.subTest(
                        scale=scale, normals=with_normals, interpolation=interpolation
                    ):
                        sphere.SetGenerateNormals(with_normals)
                        sphere.Update()
                        self.model.GetPolyData.return_value = sphere.GetOutput()
                        self.display.GetInterpolation.return_value = interpolation
                        transform = vtk.vtkTransform()
                        transform.Translate(100, 200, 300)
                        transform.Scale(*scale)
                        self.model.GetParentTransformNode.return_value = transform
                        _, result = self.capture()
                        self.assert_outward(result, (100, 200, 300))

    def assert_outward(self, poly: Any, center: Any) -> None:
        """Every face's winding and every point normal points away from center."""
        normals = poly.GetPointData().GetNormals()
        for index in range(poly.GetNumberOfCells()):
            points = poly.GetCell(index).GetPoints()
            corners = [points.GetPoint(i) for i in range(3)]
            normal = [0.0] * 3
            vtk.vtkTriangle.ComputeNormal(*corners, normal)
            outward = [c - o for c, o in zip(corners[0], center)]
            self.assertGreater(vtk.vtkMath.Dot(normal, outward), 0)
        for index in range(poly.GetNumberOfPoints()):
            outward = [c - o for c, o in zip(poly.GetPoint(index), center)]
            self.assertGreater(
                vtk.vtkMath.Dot(normals.GetTuple3(index), outward), 0
            )

    def test_cell_colors_follow_triangulation(self) -> None:
        values = vtk.vtkFloatArray()
        values.SetName("value")
        values.InsertNextValue(0.5)
        self.poly.GetCellData().AddArray(values)
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(2)
        lut.Build()
        lut.SetTableValue(0, 1, 0, 0, 0.5)
        lut.SetTableValue(1, 0, 1, 0, 0.8)
        self.display.GetColorNode.return_value = types.SimpleNamespace(
            GetScalarsToColors=lambda: lut
        )
        self.display.GetActiveAttributeLocation.return_value = 1
        self.display.GetScalarVisibility.return_value = 1
        metadata, result = self.capture()
        self.assertEqual(metadata["color_interpolation"], "uniform")
        self.assertEqual(len(metadata["rgba"]), result.GetNumberOfPolys())
        self.assertEqual(metadata["rgba"][0], metadata["rgba"][1])
        self.assertAlmostEqual(metadata["rgba"][0][3], 0.8, places=2)

    def test_whole_numbers_of_volumes_are_kept(self) -> None:
        for value, kind in (
            (-1000, vtk.VTK_SHORT), (2**24, vtk.VTK_FLOAT), (2**24 + 1, vtk.VTK_DOUBLE)
        ):
            with self.subTest(value=value):
                image = vtk.vtkImageData()
                image.SetDimensions(2, 2, 2)
                image.AllocateScalars(vtk.VTK_INT, 1)
                image.GetPointData().GetScalars().Fill(value)
                kept = snapshot_module._supported_voxels(image)
                self.assertEqual(kept.GetScalarType(), kind)
                self.assertEqual(kept.GetScalarRange(), (value, value))

    def test_whole_numbers_that_would_be_rounded_are_refused(self) -> None:
        image = vtk.vtkImageData()
        image.SetDimensions(2, 2, 2)
        image.AllocateScalars(vtk.VTK_LONG_LONG, 1)
        image.GetPointData().GetScalars().Fill(2**53 + 2)
        with self.assertRaisesRegex(ValueError, "too large"):
            snapshot_module._supported_voxels(image)

    def test_direct_rgba_without_lookup_table(self) -> None:
        values = vtk.vtkUnsignedCharArray()
        values.SetName("value")
        values.SetNumberOfComponents(4)
        for _ in range(self.poly.GetNumberOfPoints()):
            values.InsertNextTuple4(255, 0, 127, 128)
        self.poly.GetPointData().AddArray(values)
        self.display.GetScalarVisibility.return_value = 1
        self.display.GetScalarRangeFlag.return_value = self.display.UseDirectMapping
        metadata, result = self.capture()
        self.assertEqual(len(metadata["rgba"]), result.GetNumberOfPoints())
        self.assertEqual(metadata["rgba"][0], [1, 0, 127 / 255, 128 / 255])

    def test_unsupported_display_fails_explicitly(self) -> None:
        for getter, value, message in (
            ("GetRepresentation", 1, "Surface"),
            ("GetTextureImageDataConnection", object(), "Texture"),
            ("GetClipping", 1, "clipping"),
            ("GetFrontfaceCulling", 1, "Front-face"),
        ):
            with self.subTest(getter=getter):
                method = getattr(self.display, getter)
                previous = method.return_value
                method.return_value = value
                with self.assertRaisesRegex(ValueError, message):
                    self.capture()
                method.return_value = previous



@unittest.skipUnless(
    importlib.util.find_spec("pyvista") and importlib.util.find_spec("pxr"),
    "Requires PyVista, OpenUSD and the installed MONAI-Physio checkout",
)
class UsdRoundTripTests(unittest.TestCase):
    """Verify the real public converter, persisted USD values and shader binding."""

    setUp = CaptureTests.setUp
    capture = CaptureTests.capture

    @classmethod
    def setUpClass(cls) -> None:
        # Import the heavy dependencies once, before setUp adds a fake slicer.
        import monai_physio.convert_vtk_to_usd  # noqa: F401

    def test_usd_round_trip(self) -> None:
        from pxr import Usd, UsdGeom, UsdShade

        self.capture()
        output = worker.export_snapshot(
            self.path / "snapshot.json", self.path / "out.usdc"
        )
        stage = Usd.Stage.Open(str(output))
        meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        self.assertEqual(len(meshes), 1)
        mesh = meshes[0]
        for actual, expected in zip(
            mesh.GetPointsAttr().Get()[0], (-0.110, 0.330, 0.220)
        ):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertAlmostEqual(mesh.GetDisplayOpacityPrimvar().Get()[0], 0.4, places=6)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1.0)
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Y")
        self.assertFalse(mesh.GetDoubleSidedAttr().Get())
        self.assertTrue(UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0])
        self.assertEqual(mesh.GetPrim().GetDisplayName(), "Left ventricle / test")
        with self.assertRaises(FileExistsError):
            worker.export_snapshot(self.path / "snapshot.json", output)

    def test_unfinished_file_is_in_the_staging_folder(self) -> None:
        self.capture()
        staging = self.path / "staging"
        staging.mkdir()
        used = []

        def stop(snapshots: Any, temporary: Path, *_: Any) -> None:
            used.append(temporary)
            raise KeyboardInterrupt

        arguments = [str(self.path / "out.usdc"), str(self.path / "snapshot.json")]
        with patch.object(worker, "_convert", stop):
            for more, folder in ([], self.path), (["--staging", str(staging)], staging):
                with self.assertRaises(KeyboardInterrupt), redirect_stdout(io.StringIO()):
                    worker.main([*arguments, *more])
                self.assertTrue(used.pop().parent.parent.samefile(folder))
        self.assertEqual(list(staging.iterdir()), [])
        with redirect_stdout(io.StringIO()):
            worker.main([*arguments, "--staging", str(staging)])
        self.assertTrue((self.path / "out.usdc").is_file())
        self.assertEqual(list(staging.iterdir()), [])

    def test_anatomy_materials(self) -> None:
        from pxr import Usd, UsdGeom, UsdShade

        self.capture()
        output = worker.export_snapshots(
            [self.path / "snapshot.json"], self.path / "anatomy.usdc",
            colors="anatomy",
        )
        stage = Usd.Stage.Open(str(output))
        mesh = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
        # Fixture name "Left ventricle / test" resolves via "ventricle_left".
        self.assertEqual(
            mesh.GetPrim().GetCustomDataByKey("monai_physio:anatomy"),
            "test_ventricle_left",
        )
        material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        self.assertIn("OmniSurface", material.GetPath().name)
        self.assertEqual(len(mesh.GetDisplayColorPrimvar().Get()), 1)

    def test_multiple_models_in_one_file(self) -> None:
        from pxr import Usd, UsdGeom, UsdShade

        self.capture()
        second = self.path / "second"
        second.mkdir()
        for name in ("snapshot.json", "model.vtp"):
            (second / name).write_bytes((self.path / name).read_bytes())
        output = worker.export_snapshots(
            [self.path / "snapshot.json", second / "snapshot.json"],
            self.path / "multi.usdc",
        )
        stage = Usd.Stage.Open(str(output))
        meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        self.assertEqual(len(meshes), 2)
        self.assertEqual(len({str(m.GetPath()) for m in meshes}), 2)
        for mesh in meshes:
            self.assertTrue(UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0])

    def moving(self, grow: bool) -> Path:
        """Three frames, 0.5 s apart, that rise by 10 mm; the last may have
        more points."""
        paths = []
        for frame in range(3):
            source = vtk.vtkPlaneSource()
            source.SetOrigin(0, 0, 10 * frame)
            source.SetPoint1(10, 0, 10 * frame)
            source.SetPoint2(0, 10, 10 * frame)
            source.SetXResolution(2 if grow and frame == 2 else 1)
            source.Update()
            values = vtk.vtkFloatArray()
            values.SetName("Speed (m/s)")
            for point in range(source.GetOutput().GetNumberOfPoints()):
                values.InsertNextValue(point + frame)
            source.GetOutput().GetPointData().AddArray(values)
            self.model.GetPolyData.return_value = source.GetOutput()
            self.display.GetScalarVisibility.return_value = 1
            self.display.GetActiveScalarName.return_value = "Speed (m/s)"
            self.display.GetColorNode.return_value = types.SimpleNamespace(
                GetScalarsToColors=vtk.vtkLookupTable
            )
            self.display.GetScalarRange.return_value = (0.0, 8.0)
            self.display.GetScalarRangeFlag.return_value = 0
            paths.append(
                snapshot_module.capture_model(self.model, self.path / f"f{frame}")
            )
        return snapshot_module.join_frames(paths, [0.0, 0.5, 1.0])

    def test_sequence_becomes_time_samples(self) -> None:
        from pxr import Usd, UsdGeom

        for grow in (False, True):
            with self.subTest(grow=grow), redirect_stdout(io.StringIO()):
                snapshot = self.moving(grow)
                output = worker.export_snapshots(
                    [snapshot], self.path / f"moving{grow}.usdc"
                )
                stage = Usd.Stage.Open(str(output))
                (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr()
                self.assertEqual(points.GetTimeSamples(), [0.0, 12.0, 24.0])
                self.assertEqual(
                    (stage.GetStartTimeCode(), stage.GetEndTimeCode()), (0.0, 24.0)
                )
                # Superior is the stage's Y axis, in meters; the model is moved up 300 mm.
                for code, height in ((0.0, 0.3), (12.0, 0.31), (24.0, 0.32)):
                    self.assertAlmostEqual(points.Get(code)[0][1], height, places=6)
                    self.assertEqual(
                        len(mesh.GetDisplayColorPrimvar().Get(code)),
                        len(points.Get(code)),
                    )
                self.assertEqual(
                    len(mesh.GetFaceVertexCountsAttr().GetTimeSamples()),
                    3 if grow else 0,
                )
                self.assertEqual(
                    prim.GetAttribute("physio:surface_display:color_by").Get(),
                    "Speed_m_s",
                )
                field = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:Speed_m_s")
                self.assertEqual(field.Get(12.0)[0], 1.0)
                self.assertNotIn(
                    "frames",
                    json.loads(prim.GetCustomDataByKey("slicer:metadata")),
                )

    def test_moving_surface_keeps_its_display(self) -> None:
        from pxr import Usd, UsdGeom

        paths = []
        self.poly.GetPointData().SetScalars(vtk.vtkUnsignedCharArray())
        colors = self.poly.GetPointData().GetScalars()
        colors.SetName("RGB")
        colors.SetNumberOfComponents(3)
        for _ in range(self.poly.GetNumberOfPoints()):
            colors.InsertNextTuple3(0, 255, 0)
        for frame in range(2):
            paths.append(
                snapshot_module.capture_model(self.model, self.path / f"f{frame}")
            )
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots(
                [snapshot_module.join_frames(paths, [0.0, 0.5])],
                self.path / "display.usdc",
            )
        stage = Usd.Stage.Open(str(output))
        (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        mesh = UsdGeom.Mesh(prim)
        self.assertFalse(mesh.GetDoubleSidedAttr().Get())  # backfaces are culled
        shown = mesh.GetDisplayColorPrimvar()
        self.assertEqual(shown.GetInterpolation(), "constant")
        self.assertEqual(shown.GetAttr().GetTimeSamples(), [])
        self.assertEqual(len(shown.Get()), 1)

    def test_moving_surface_that_changes_its_color(self) -> None:
        from pxr import Usd, UsdGeom

        paths = []
        for frame, opacity in enumerate((1.0, 0.25)):
            self.display.GetOpacity.return_value = opacity
            paths.append(
                snapshot_module.capture_model(self.model, self.path / f"f{frame}")
            )
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots(
                [snapshot_module.join_frames(paths, [0.0, 0.5])],
                self.path / "fading.usdc",
            )
        stage = Usd.Stage.Open(str(output))
        (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        opacity = UsdGeom.Mesh(prim).GetDisplayOpacityPrimvar()
        self.assertEqual([list(opacity.Get(t)) for t in (0.0, 12.0)], [[1.0], [0.25]])

    def test_moving_surface_that_is_colored_by_a_value_at_times(self) -> None:
        from pxr import Usd, UsdGeom

        values = vtk.vtkFloatArray()
        values.SetName("value")
        for value in range(self.poly.GetNumberOfPoints()):
            values.InsertNextValue(value)
        self.poly.GetPointData().AddArray(values)
        self.display.GetScalarRange.return_value = (0.0, 3.0)
        self.display.GetColorNode.return_value = Mock()
        table = vtk.vtkLookupTable()
        table.Build()
        self.display.GetColorNode().GetScalarsToColors.return_value = table
        paths = []
        for frame, visible in enumerate((0, 1)):
            self.display.GetScalarVisibility.return_value = visible
            paths.append(
                snapshot_module.capture_model(self.model, self.path / f"f{frame}")
            )
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots(
                [snapshot_module.join_frames(paths, [0.0, 0.5])],
                self.path / "colored.usdc",
            )
        stage = Usd.Stage.Open(str(output))
        (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        mesh = UsdGeom.Mesh(prim)
        colors = mesh.GetDisplayColorPrimvar()
        self.assertEqual(colors.GetInterpolation(), "vertex")
        for time, different in ((Usd.TimeCode.Default(), 1), (0.0, 1), (12.0, 4)):
            shown = [tuple(c) for c in colors.Get(time)]
            self.assertEqual(len(shown), len(mesh.GetPointsAttr().Get(time)))
            self.assertEqual(len(set(shown)), different)

    def test_value_colors_have_the_range_of_all_frames(self) -> None:
        from pxr import Usd

        table = vtk.vtkLookupTable()
        table.Build()
        self.display.GetColorNode.return_value = Mock()
        self.display.GetColorNode().GetScalarsToColors.return_value = table
        self.display.GetScalarVisibility.return_value = 1
        self.display.GetScalarRangeFlag.return_value = self.display.UseDataScalarRange
        paths = []
        for frame, scale in enumerate((1, 100)):
            values = vtk.vtkFloatArray()
            values.SetName("value")
            for value in range(self.poly.GetNumberOfPoints()):
                values.InsertNextValue(value * scale)
            self.poly.GetPointData().Initialize()
            self.poly.GetPointData().AddArray(values)
            paths.append(
                snapshot_module.capture_model(self.model, self.path / f"f{frame}")
            )
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots(
                [snapshot_module.join_frames(paths, [0.0, 0.5])],
                self.path / "range.usdc",
            )
        stage = Usd.Stage.Open(str(output))
        (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        ranges = [
            tuple(a.Get()) for a in prim.GetAttributes()
            if a.GetName().endswith("display_range") or "displayRange" in a.GetName()
        ]
        self.assertEqual(ranges, [(0.0, 300.0)])

    def test_anatomy_colors_keep_a_changing_opacity(self) -> None:
        from pxr import Usd, UsdGeom

        paths = []
        for frame, opacity in enumerate((1.0, 0.25)):
            self.display.GetOpacity.return_value = opacity
            paths.append(
                snapshot_module.capture_model(self.model, self.path / f"f{frame}")
            )
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots(
                [snapshot_module.join_frames(paths, [0.0, 0.5])],
                self.path / "anatomy.usdc", colors="anatomy",
            )
        stage = Usd.Stage.Open(str(output))
        (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        shown = UsdGeom.Mesh(prim).GetDisplayOpacityPrimvar()
        self.assertEqual([list(shown.Get(t)) for t in (0.0, 12.0)], [[1.0], [0.25]])

    def test_values_that_some_frames_lack_are_left_out(self) -> None:
        from pxr import Usd, UsdGeom

        paths = []
        for frame, names in enumerate((("always", "first"), ("always", "second"))):
            data = self.poly.GetPointData()
            data.Initialize()
            for name in names:
                values = vtk.vtkUnsignedCharArray()
                values.SetName(name)
                values.SetNumberOfTuples(self.poly.GetNumberOfPoints())
                values.Fill(frame)
                data.AddArray(values)
            changing = (vtk.vtkIntArray, vtk.vtkFloatArray)[frame]()
            changing.SetName("changing")
            changing.SetNumberOfTuples(self.poly.GetNumberOfPoints())
            changing.Fill(frame)
            data.AddArray(changing)
            text = vtk.vtkStringArray()
            text.SetName("text")
            text.SetNumberOfValues(self.poly.GetNumberOfPoints())
            data.AddArray(text)
            paths.append(
                snapshot_module.capture_model(self.model, self.path / f"f{frame}")
            )
        log = io.StringIO()
        with redirect_stdout(log):
            output = worker.export_snapshots(
                [snapshot_module.join_frames(paths, [0.0, 0.5])],
                self.path / "values.usdc",
            )
        stage = Usd.Stage.Open(str(output))
        (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        fields = [
            p.GetPrimvarName() for p in UsdGeom.PrimvarsAPI(prim).GetPrimvars()
            if p.GetPrimvarName().startswith("physio:")
        ]
        self.assertEqual(sorted(fields), ["physio:Normals", "physio:always"])
        self.assertIn("left out the values 'first'", log.getvalue())
        self.assertIn("left out the values 'changing'", log.getvalue())
        always = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:always")
        self.assertEqual([set(always.Get(t)) for t in (0.0, 12.0)], [{0}, {1}])

    def test_moving_surface_that_is_hidden_at_first(self) -> None:
        from pxr import Usd, UsdGeom

        paths = []
        for frame, visible in enumerate((False, True)):
            self.display.GetVisibility.return_value = visible
            paths.append(
                snapshot_module.capture_model(self.model, self.path / f"f{frame}")
            )
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots(
                [snapshot_module.join_frames(paths, [0.0, 0.5])],
                self.path / "appearing.usdc",
            )
        stage = Usd.Stage.Open(str(output))
        (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        visibility = UsdGeom.Mesh(prim).GetVisibilityAttr()
        self.assertEqual(
            [visibility.Get(t) for t in (Usd.TimeCode.Default(), 0.0, 12.0)],
            ["inherited", "invisible", "inherited"],
        )

    def test_colors_by_the_shown_one_of_the_arrays_with_a_name(self) -> None:
        from pxr import Usd, UsdGeom

        for data, count, value in (
            (self.poly.GetPointData(), self.poly.GetNumberOfPoints(), 1.0),
            (self.poly.GetCellData(), self.poly.GetNumberOfCells(), 2.0),
        ):
            values = vtk.vtkFloatArray()
            values.SetName("Pressure")
            for _ in range(count):
                values.InsertNextValue(value)
            data.AddArray(values)
        # Both of these become "Pressure" too.
        for name, value in (("Pressure ", 3.0), (" Pressure", 4.0)):
            values = vtk.vtkFloatArray()
            values.SetName(name)
            for _ in range(self.poly.GetNumberOfPoints()):
                values.InsertNextValue(value)
            self.poly.GetPointData().AddArray(values)
        self.display.GetScalarVisibility.return_value = 1
        self.display.GetColorNode.return_value = types.SimpleNamespace(
            GetScalarsToColors=vtk.vtkLookupTable
        )
        for name, location, value in (
            ("Pressure", 0, 1.0), ("Pressure", 1, 2.0),
            ("Pressure ", 0, 3.0), (" Pressure", 0, 4.0),
        ):
            with self.subTest(value=value), redirect_stdout(io.StringIO()):
                self.display.GetActiveScalarName.return_value = name
                self.display.GetActiveAttributeLocation.return_value = location
                snapshot = snapshot_module.capture_model(
                    self.model, self.path / f"l{value}"
                )
                output = worker.export_snapshots(
                    [snapshot], self.path / f"arrays{value}.usdc"
                )
                stage = Usd.Stage.Open(str(output))
                (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
                field = prim.GetAttribute("physio:surface_display:color_by").Get()
                primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(f"physio:{field}")
                self.assertEqual(set(primvar.Get()), {value})

    def volume(
        self, name: str, value: int, folder: str, left: float = -10.0,
        kind: str = "int16",
    ) -> Path:
        """A snapshot of a 2 x 3 x 4 volume, as capture_volume() writes it."""
        import itk
        import numpy as np

        directory = self.path / folder
        directory.mkdir()
        image = itk.image_from_array(np.full((4, 3, 2), value, dtype=kind))
        image.SetOrigin((left, -20.0, 30.0))
        itk.imwrite(image, str(directory / "volume.mha"))
        path = directory / "snapshot.json"
        path.write_text(json.dumps({
            "version": 1, "volume": "volume.mha", "name": name,
            "labelmap": False, "window": [40.0, 400.0],
        }))
        return path

    def test_volumes_with_and_without_models(self) -> None:
        import numpy as np
        from pxr import Usd, UsdGeom

        still = self.volume("Chest CT", 5, "still")
        moving = snapshot_module.join_frames(
            [self.volume("Chest CT", 7 + i, f"v{i}") for i in range(2)], [0.0, 0.5]
        )
        model = snapshot_module.capture_model(self.model, self.path / "model")
        for name, snapshots in (
            ("volumes", [still, moving]), ("all", [model, still, moving])
        ):
            with self.subTest(name=name), redirect_stdout(io.StringIO()):
                output = worker.export_snapshots(snapshots, self.path / f"{name}.usdc")
                stage = Usd.Stage.Open(str(output))
                images = stage.GetPrimAtPath("/World/Images").GetChildren()
                self.assertEqual(
                    [p.GetName() for p in images], ["Chest_CT", "Chest_CT_2"]
                )
                voxels = images[0].GetAttribute("physio:image:voxels")
                self.assertEqual(set(np.asarray(voxels.Get())), {5})
                corner = UsdGeom.XformCache().GetLocalToWorldTransform(images[0])
                np.testing.assert_allclose(
                    corner.ExtractTranslation(), (-0.01, 0.03, 0.02)
                )
                phases = images[1].GetAttribute("physio:image:voxels")
                rate = stage.GetTimeCodesPerSecond()
                self.assertEqual(phases.GetTimeSamples(), [0.0, 0.5 * rate])
                self.assertEqual(set(np.asarray(phases.Get(0.5 * rate))), {8})
                self.assertEqual(
                    bool(stage.GetPrimAtPath("/World/SlicerModel")), name == "all"
                )

    def test_volume_frames_get_one_type(self) -> None:
        import numpy as np
        from pxr import Usd

        # The name has no character that a USD name may have.
        series = snapshot_module.join_frames([
            self.volume("\u5fc3\u81d3", 30000, "short"),
            self.volume("\u5fc3\u81d3", 40000, "float", kind="float32"),
        ], [0.0, 0.5])
        with redirect_stdout(io.StringIO()):
            usd = worker.export_snapshots([series], self.path / "types.usdc")
        stage = Usd.Stage.Open(str(usd))
        (image,) = stage.GetPrimAtPath("/World/Images").GetChildren()
        self.assertEqual(image.GetName(), "Volume")
        voxels = image.GetAttribute("physio:image:voxels_float")
        self.assertEqual(
            [set(np.asarray(voxels.Get(t))) for t in voxels.GetTimeSamples()],
            [{30000.0}, {40000.0}],
        )

    def test_volume_that_moves_is_skipped(self) -> None:
        from pxr import Usd

        moving = snapshot_module.join_frames(
            [self.volume("Moved CT", 7, f"m{i}", left=10.0 * i) for i in range(2)],
            [0.0, 0.5],
        )
        still = self.volume("Chest CT", 5, "still")
        output = io.StringIO()
        with redirect_stdout(output):
            usd = worker.export_snapshots([moving, still], self.path / "some.usdc")
        self.assertIn("Skipped 'Moved CT'", output.getvalue())
        stage = Usd.Stage.Open(str(usd))
        (image,) = stage.GetPrimAtPath("/World/Images").GetChildren()
        self.assertEqual(image.GetName(), "Chest_CT")
        # The first image that is written is the one whose slice is shown.
        self.assertEqual(
            list(image.GetAttribute("physio:image_display:planes").Get()), ["coronal"]
        )
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(
            ValueError, "No volume or field could be converted"
        ):
            worker.export_snapshots([moving], self.path / "none.usdc")
        self.assertFalse((self.path / "none.usdc").exists())

    def motion(self, folder: str, vector: tuple[float, float, float], name: str,
               shown: bool = False, **meaning: Any) -> Path:
        """A snapshot of a transform that moves each point [mm], as capture_field()
        writes it, on 3 x 4 x 5 points."""
        import itk
        import numpy as np

        directory = self.path / folder
        directory.mkdir()
        vectors = np.tile(np.array(vector, np.float32), (5, 4, 3, 1))
        image = itk.image_from_array(vectors, is_vector=True)
        image.SetSpacing((10.0, 10.0, 10.0))
        image.SetOrigin((-10.0, -20.0, 30.0))
        itk.imwrite(image, str(directory / "field.mha"))
        path = directory / "snapshot.json"
        path.write_text(json.dumps({
            "version": 1, "field": "field.mha", "name": name, "shown": shown,
            "quantity": "displacement", "factor": 1e-3, **meaning,
        }))
        return path

    def lumen(self, folder: str, speed: float, cells: bool = True) -> Path:
        """A snapshot of a tetrahedral model, as capture_tetrahedra() writes it."""
        import numpy as np
        import pyvista as pv

        directory = self.path / folder
        directory.mkdir()
        mesh = pv.ImageData(dimensions=(3, 3, 3), spacing=(5.0, 5.0, 5.0)).to_tetrahedra()
        mesh.point_data["velocity_m_s"] = np.tile([0.0, 0.0, speed], (mesh.n_points, 1))
        mesh.point_data["speed_m_s"] = np.full(mesh.n_points, speed)
        mesh.point_data["pressure_mmhg"] = np.full(mesh.n_points, 100.0)
        (mesh if cells else pv.UnstructuredGrid()).save(directory / "field.vtu")
        path = directory / "snapshot.json"
        path.write_text(json.dumps({
            "version": 1, "field": "field.vtu", "name": "Aorta lumen", "shown": True,
        }))
        return path

    def test_fields_with_and_without_models(self) -> None:
        import numpy as np
        from pxr import Usd, UsdGeom

        def values(prim: Any, name: str, time: float) -> Any:
            primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(f"physio:{name}")
            return np.unique(np.asarray(primvar.Get(time)), axis=0)

        def mode(prim: Any) -> str:
            return str(prim.GetAttribute("physio:flow_display:mode").Get())

        breath = snapshot_module.join_frames([
            self.motion(f"b{i}", (0.0, 5.0 * (i + 1), 0.0), "Lung motion")
            for i in range(2)
        ], [0.0, 0.5])
        blood = self.motion(
            "blood", (0.0, 0.0, 20.0), "Aorta velocity", shown=True,
            quantity="velocity", factor=1e-3 / 0.05,
        )
        lumen = snapshot_module.join_frames(
            [self.lumen(f"l{i}", 0.1 + i) for i in range(2)], [0.0, 0.5]
        )
        model = snapshot_module.capture_model(self.model, self.path / "model")
        for name, snapshots in (
            ("fields", [breath, blood, lumen]), ("all", [breath, model, blood, lumen])
        ):
            with self.subTest(name=name), redirect_stdout(io.StringIO()):
                output = worker.export_snapshots(snapshots, self.path / f"{name}.usdc")
                stage = Usd.Stage.Open(str(output))
                prims = stage.GetPrimAtPath("/World/Fields").GetChildren()
                self.assertEqual(
                    [p.GetName() for p in prims],
                    ["Lung_motion", "Aorta_velocity", "Aorta_lumen"],
                )
                last = 0.5 * stage.GetTimeCodesPerSecond()
                # LPS (x, y, z) is (x, z, -y) in the file. The breath is hidden in
                # Slicer, so in the viewer at first.
                np.testing.assert_allclose(
                    values(prims[0], "displacement_m", last), [[0.0, 0.0, -0.01]]
                )
                self.assertEqual([mode(p) for p in prims], ["none"] + ["particles"] * 2)
                # 20 mm in a frame of 0.05 s.
                np.testing.assert_allclose(
                    values(prims[1], "velocity_m_s", 0.0), [[0.0, 0.4, 0.0]], rtol=1e-6
                )
                for time, speed in ((0.0, 0.1), (last, 1.1)):
                    np.testing.assert_allclose(
                        values(prims[2], "velocity_m_s", time), [[0.0, speed, 0.0]],
                        rtol=1e-6,
                    )
                np.testing.assert_allclose(
                    values(prims[2], "pressure_pa", last), 13332.2387, rtol=1e-6
                )
                self.assertFalse(prims[2].HasAttribute("primvars:physio:speed_m_s"))
                self.assertEqual(stage.GetEndTimeCode(), last)
                self.assertEqual(
                    bool(stage.GetPrimAtPath("/World/SlicerModel")), name == "all"
                )

    def test_field_that_cannot_be_written_is_skipped(self) -> None:
        from pxr import Usd

        still = self.motion("still", (0.0, 0.0, 0.0), "Identity")
        empty = snapshot_module.join_frames(
            [self.lumen("full", 1.0), self.lumen("empty", 1.0, cells=False)], [0.0, 0.5]
        )
        broken = self.motion("broken", (1.0, 0.0, 0.0), "Unreadable")
        (broken.parent / "field.mha").write_text("no image")
        good = self.motion("good", (1.0, 0.0, 0.0), "Motion")
        output = io.StringIO()
        with redirect_stdout(output):
            usd = worker.export_snapshots(
                [still, empty, broken, good], self.path / "some.usdc"
            )
        self.assertIn("Skipped the field 'Identity': ", output.getvalue())
        self.assertIn("zero everywhere", output.getvalue())
        self.assertIn("Skipped the field 'Aorta lumen': ", output.getvalue())
        self.assertIn("Skipped the field 'Unreadable': ", output.getvalue())
        stage = Usd.Stage.Open(str(usd))
        (field,) = stage.GetPrimAtPath("/World/Fields").GetChildren()
        self.assertEqual(field.GetName(), "Motion")
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(
            ValueError, "No volume or field could be converted"
        ):
            worker.export_snapshots([still], self.path / "none.usdc")
        self.assertFalse((self.path / "none.usdc").exists())

    def test_motion_that_rests_in_some_frames(self) -> None:
        """As at the reference frame, whose transform is the identity."""
        import numpy as np
        from pxr import Usd, UsdGeom

        moved = self.motion("moved", (0.0, 0.0, 7.0), "Motion")
        series = snapshot_module.join_frames([None, moved, None], [0.0, 0.5, 1.0])
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots([series], self.path / "rests.usdc")
        stage = Usd.Stage.Open(str(output))
        (prim,) = stage.GetPrimAtPath("/World/Fields").GetChildren()
        vectors = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:displacement_m")
        rate = stage.GetTimeCodesPerSecond()
        for time_s, expected in ((0.0, 0.0), (0.5, 0.007), (1.0, 0.0)):
            np.testing.assert_allclose(
                np.asarray(vectors.Get(time_s * rate)),
                np.tile([0.0, expected, 0.0], (60, 1)), rtol=1e-6,
            )

    def test_folder_with_any_name(self) -> None:
        """ITK reads the snapshots of fields and volumes also if the name of their
        folder has characters that the code page of Windows lacks."""
        from pxr import Usd

        before = locale.setlocale(locale.LC_CTYPE)
        self.addCleanup(locale.setlocale, locale.LC_CTYPE, before)
        for name in ("Zürich", "日本"):
            # Moved there, since this test cannot write there with ITK either.
            field = self.motion("field", (1.0, 0.0, 0.0), "Motion")
            folder = field.parent.rename(self.path / name)
            output = folder / "scene.usdc"
            with self.subTest(name=name), redirect_stdout(io.StringIO()):
                locale.setlocale(locale.LC_CTYPE, before)
                worker.main([str(output), str(folder / field.name)])
                stage = Usd.Stage.Open(str(output))
                self.assertTrue(stage.GetPrimAtPath("/World/Fields/Motion"))

    def test_time_codes_of_fields_and_surfaces_agree(self) -> None:
        from pxr import Usd

        times = [i / 33.3 for i in range(8)]
        surface = snapshot_module.join_frames([
            snapshot_module.capture_model(self.model, self.path / f"s{i}")
            for i in range(8)
        ], times)
        # Bring it to another shape, so that every frame is written.
        for i in range(8):
            path = self.path / f"s{i}" / "model.vtp"
            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(str(path))
            reader.Update()
            reader.GetOutput().GetPoints().SetPoint(0, float(i), 1.0, 2.0)
            writer = vtk.vtkXMLPolyDataWriter()
            writer.SetFileName(str(path))
            writer.SetInputData(reader.GetOutput())
            writer.Write()
        field = snapshot_module.join_frames([
            self.motion(f"f{i}", (1.0 + i, 0.0, 0.0), "Motion") for i in range(8)
        ], times)
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots([surface, field], self.path / "t.usdc")
        stage = Usd.Stage.Open(str(output))
        (mesh,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        vectors = stage.GetPrimAtPath("/World/Fields/Motion").GetAttribute(
            "primvars:physio:displacement_m"
        )
        codes = mesh.GetAttribute("points").GetTimeSamples()
        self.assertEqual(len(codes), 8)
        self.assertEqual(codes, vectors.GetTimeSamples())

    def test_surface_that_shows_nothing_in_some_frames(self) -> None:
        """As arrows of a flow that is still at that time."""
        from pxr import Usd, UsdGeom

        for drawing in (False, True):
            folder = self.path / f"drawing {drawing}"
            path = snapshot_module.capture_model(self.model, folder / "shown", drawing)
            # Nothing is there in the first frame, and it is not displayed in the last.
            self.display.GetVisibility.return_value = False
            off = snapshot_module.capture_model(self.model, folder / "off", drawing)
            self.display.GetVisibility.return_value = True
            series = snapshot_module.join_frames([None, path, off], [0.0, 0.5, 1.0])
            with redirect_stdout(io.StringIO()):
                output = worker.export_snapshots([series], folder / "scene.usdc")
            stage = Usd.Stage.Open(str(output))
            (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
            mesh = UsdGeom.Mesh(prim)
            codes = [t * stage.GetTimeCodesPerSecond() for t in (0.0, 0.5, 1.0)]
            self.assertEqual(
                [mesh.GetVisibilityAttr().Get(code) for code in codes],
                ["invisible", "inherited", "invisible"],
            )
            points = [mesh.GetPointsAttr().Get(code) for code in codes]
            self.assertEqual({len(p) for p in points}, {len(points[1])})
            # MONAI-Physio's viewer does not play the visibility: a drawing has no
            # size in these frames.
            places = [len({tuple(point) for point in p}) for p in points]
            self.assertGreater(places[1], 1)
            hidden = 1 if drawing else places[1]
            self.assertEqual(places, [hidden, places[1], hidden])

    def test_drawings_stay_surfaces_with_their_colors(self) -> None:
        """Arrows enclose no volume, and are no anatomy."""
        from pxr import Usd, UsdGeom, UsdShade

        drawing = snapshot_module.capture_model(self.model, self.path / "drawing")
        metadata = json.loads(drawing.read_text())
        drawing.write_text(json.dumps({**metadata, "drawing": True, "name": "Arrows"}))
        self.capture_cube()
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots(
                [self.path / "snapshot.json", drawing], self.path / "mixed.usdc",
                colors="anatomy", mesh_type="tetrahedra", resolution=2.0,
            )
        stage = Usd.Stage.Open(str(output))
        prims = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        self.assertEqual(len(prims), 2)
        arrows, cube = sorted(prims, key=lambda prim: prim.GetName() != "Arrows")
        self.assertTrue(cube.IsA(UsdGeom.TetMesh))
        self.assertTrue(arrows.IsA(UsdGeom.Mesh))
        looks = [
            UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath().name
            for p in (cube, arrows)
        ]
        self.assertIn("OmniSurface", looks[0])
        self.assertNotIn("OmniSurface", looks[1])
        color = UsdGeom.Mesh(arrows).GetDisplayColorPrimvar().Get()[0]
        for linear, shown in zip(color, (0.8, 0.3, 0.1)):
            self.assertAlmostEqual(linear, ((shown + 0.055) / 1.055) ** 2.4, places=6)

    def test_drawing_after_a_model_that_cannot_be_meshed(self) -> None:
        """A drawing keeps its own values, not those of the model that is left out."""
        import numpy as np
        from pxr import Usd, UsdGeom

        quad = snapshot_module.capture_model(self.model, self.path / "quad")
        drawing = snapshot_module.capture_model(self.model, self.path / "drawing")
        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(drawing.parent / "model.vtp"))
        reader.Update()
        count = reader.GetOutput().GetNumberOfPoints()
        speed = vtk.vtkFloatArray()
        speed.SetName("speed_m_s")
        for index in range(count):
            speed.InsertNextValue(0.1 * index)
        reader.GetOutput().GetPointData().AddArray(speed)
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(str(drawing.parent / "model.vtp"))
        writer.SetInputData(reader.GetOutput())
        writer.Write()
        drawing.write_text(json.dumps({
            **json.loads(drawing.read_text()), "drawing": True, "name": "Arrows",
            "rgba": [[1.0, 0.0, 0.0, 1.0]] * count, "color_interpolation": "vertex",
            "color_by": "speed_m_s", "color_range": [0.0, 1.0],
        }))
        with redirect_stdout(io.StringIO()):
            output = worker.export_snapshots(
                [quad, drawing], self.path / "one.usdc",
                mesh_type="hexahedra", resolution=2.0,
            )
        stage = Usd.Stage.Open(str(output))
        (arrows,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
        self.assertEqual(arrows.GetName(), "Arrows")
        values = UsdGeom.PrimvarsAPI(arrows).GetPrimvar("physio:speed_m_s")
        self.assertTrue(values)
        np.testing.assert_allclose(
            np.asarray(values.Get()), 0.1 * np.arange(count), rtol=1e-6
        )

    def capture_cube(self) -> None:
        """Capture a closed 10 mm cube in place of the open fixture quad."""
        cube = vtk.vtkCubeSource()
        cube.SetBounds(0, 10, 0, 10, 0, 10)
        cube.Update()
        self.model.GetPolyData.return_value = cube.GetOutput()
        self.capture()

    def test_tetrahedra(self) -> None:
        from pxr import Usd, UsdGeom, UsdShade

        self.capture_cube()
        output = worker.export_snapshots(
            [self.path / "snapshot.json"], self.path / "tets.usda",
            mesh_type="tetrahedra", resolution=2.0,
        )
        stage = Usd.Stage.Open(str(output))
        meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.TetMesh)]
        self.assertEqual(len(meshes), 1)
        mesh = UsdGeom.TetMesh(meshes[0])
        import numpy as np

        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        tets = np.asarray(mesh.GetTetVertexIndicesAttr().Get())
        # Relaxing onto the surface drops cells lying wholly on the cube's
        # faces, so up to six per voxel remain, all positively oriented.
        self.assertTrue(0 < len(tets) <= 6 * 125)
        p = points[tets]
        self.assertTrue((np.linalg.det(p[:, 1:] - p[:, :1]) > 0).all())
        self.assertGreater(len(mesh.GetSurfaceFaceVertexIndicesAttr().Get()), 0)
        self.assertTrue(UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0])
        self.assertEqual(len(mesh.GetDisplayColorPrimvar().Get()), 1)
        self.assertEqual(
            meshes[0].GetCustomDataByKey("monai_physio:element_size_mm"), 2.0
        )

    def test_volume_mesh_of_a_model_colored_by_a_value(self) -> None:
        """Its cells have one color: those of the surface do not map onto them."""
        from pxr import Usd, UsdGeom

        self.capture_cube()
        path = self.path / "snapshot.json"
        metadata = json.loads(path.read_text())
        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(self.path / "model.vtp"))
        reader.Update()
        count = reader.GetOutput().GetNumberOfPoints()
        path.write_text(json.dumps({
            **metadata, "rgba": [[1.0, 0.0, 0.0, 1.0]] * count,
            "color_interpolation": "vertex",
        }))
        for mesh_type, schema in (
            ("tetrahedra", UsdGeom.TetMesh), ("hexahedra", UsdGeom.Mesh)
        ):
            with self.subTest(mesh_type), redirect_stdout(io.StringIO()):
                output = worker.export_snapshots(
                    [path], self.path / f"{mesh_type}.usdc",
                    mesh_type=mesh_type, resolution=2.0,
                )
                stage = Usd.Stage.Open(str(output))
                (prim,) = stage.GetPrimAtPath("/World/SlicerModel").GetChildren()
                color = schema(prim).GetDisplayColorPrimvar()
                self.assertEqual(color.GetInterpolation(), UsdGeom.Tokens.constant)
                self.assertEqual(len(color.Get()), 1)

    def test_tetrahedra_anatomy_materials(self) -> None:
        from pxr import Usd, UsdGeom, UsdShade

        self.capture_cube()
        output = worker.export_snapshots(
            [self.path / "snapshot.json"], self.path / "tets_anatomy.usdc",
            colors="anatomy", mesh_type="tetrahedra", resolution=2.0,
        )
        stage = Usd.Stage.Open(str(output))
        mesh = next(p for p in stage.Traverse() if p.IsA(UsdGeom.TetMesh))
        material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        self.assertIn("OmniSurface", material.GetPath().name)

    def test_hexahedra(self) -> None:
        from pxr import Usd, UsdGeom

        self.capture_cube()
        output = worker.export_snapshots(
            [self.path / "snapshot.json"], self.path / "hexes.usdc",
            mesh_type="hexahedra", resolution=2.0,
        )
        stage = Usd.Stage.Open(str(output))
        mesh = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
        self.assertEqual(len(mesh.GetPointsAttr().Get()), 6**3)
        self.assertEqual(set(mesh.GetFaceVertexCountsAttr().Get()), {4})
        self.assertEqual(len(mesh.GetFaceVertexCountsAttr().Get()), 150)
        cells = mesh.GetPrim().GetAttribute("physio:hexVertexIndices").Get()
        self.assertEqual(len(cells), 8 * 125)

    def test_open_surface_has_no_volume(self) -> None:
        self.capture()  # the fixture's single quad encloses nothing
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(
            ValueError, "No model could be meshed"
        ):
            worker.export_snapshots(
                [self.path / "snapshot.json"], self.path / "open.usdc",
                mesh_type="hexahedra", resolution=2.0,
            )
        self.assertIn("holds no 2 mm voxel", output.getvalue())
        self.assertFalse((self.path / "open.usdc").exists())

    def test_unmeshable_model_is_skipped(self) -> None:
        from pxr import Usd, UsdGeom

        self.capture()  # the open quad
        quad = self.path / "quad"
        quad.mkdir()
        for name in ("snapshot.json", "model.vtp"):
            (self.path / name).replace(quad / name)
        self.capture_cube()
        output = io.StringIO()
        with redirect_stdout(output):
            usd = worker.export_snapshots(
                [quad / "snapshot.json", self.path / "snapshot.json"],
                self.path / "skip.usdc", mesh_type="hexahedra", resolution=2.0,
            )
        self.assertIn("Skipped 'Left ventricle / test': holds no", output.getvalue())
        self.assertIn("Skipped 1 of 2 models", output.getvalue())
        stage = Usd.Stage.Open(str(usd))
        meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.PointBased)]
        self.assertEqual(len(meshes), 1)  # the cube's hexahedra only
        self.assertEqual(len(UsdGeom.Mesh(meshes[0]).GetPointsAttr().Get()), 6**3)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class VolumeMeshTests(unittest.TestCase):
    """Voxel hexahedra and their tetrahedra: counts, orientation, conformity."""

    def mesh(self, source: Any, resolution: float) -> tuple[Any, Any]:
        source.Update()
        mask, origin = worker.voxelize(source.GetOutput(), resolution)
        return worker.hexahedra(mask, origin, resolution)

    @staticmethod
    def volumes(points: Any, tets: Any) -> Any:
        import numpy as np

        p = points[tets]
        return np.linalg.det(p[:, 1:] - p[:, :1]) / 6

    def test_cube(self) -> None:
        import numpy as np

        cube = vtk.vtkCubeSource()
        cube.SetBounds(-5, 5, 0, 10, 20, 30)
        points, hexes = self.mesh(cube, 2.0)
        self.assertEqual(hexes.shape, (125, 8))
        self.assertEqual(len(points), 216)
        np.testing.assert_allclose(points.min(axis=0), (-5, 0, 20))
        np.testing.assert_allclose(points.max(axis=0), (5, 10, 30))
        tets = worker.tetrahedra(hexes)
        volumes = self.volumes(points, tets)
        self.assertTrue((volumes > 0).all())
        self.assertAlmostEqual(volumes.sum(), 1000.0)
        # Conforming: every triangle is shared by two tetrahedra, except the
        # boundary's two per voxel face.
        faces = np.sort(tets[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
                        .reshape(-1, 3), axis=1)
        _, counts = np.unique(faces, axis=0, return_counts=True)
        self.assertEqual(set(counts), {1, 2})
        self.assertEqual((counts == 1).sum(), 300)

    def test_boundary_quads_face_outward(self) -> None:
        import numpy as np

        cube = vtk.vtkCubeSource()
        cube.SetBounds(0, 6, 0, 6, 0, 6)
        points, hexes = self.mesh(cube, 2.0)
        quads = worker.boundary_quads(hexes)
        self.assertEqual(len(quads), 54)
        q = points[quads]
        normals = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        outward = q.mean(axis=1) - points.mean(axis=0)
        self.assertTrue(((normals * outward).sum(axis=1) > 0).all())

    def test_sphere_volume(self) -> None:
        import math

        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(20)
        sphere.SetThetaResolution(64)
        sphere.SetPhiResolution(64)
        points, hexes = self.mesh(sphere, 1.0)
        self.assertAlmostEqual(
            len(hexes) / (4 / 3 * math.pi * 20**3), 1.0, delta=0.03
        )

    @unittest.skipUnless(
        importlib.util.find_spec("monai_physio"), "Requires MONAI-Physio"
    )
    def test_relaxation_follows_surface(self) -> None:
        import logging

        import numpy as np
        import pyvista as pv
        from monai_physio import ProcessVolumetricMesh

        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(20)
        sphere.SetThetaResolution(96)
        sphere.SetPhiResolution(96)
        points, hexes = self.mesh(sphere, 2.0)
        surface = sphere.GetOutput()
        points, tets = worker.relax_tetrahedra(
            points, worker.tetrahedra(hexes), surface,
            ProcessVolumetricMesh(log_level=logging.WARNING),
        )
        self.assertTrue((self.volumes(points, tets) > 0).all())
        self.assertAlmostEqual(
            self.volumes(points, tets).sum() / pv.wrap(surface).volume, 1.0,
            delta=0.02,
        )
        boundary = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, points)
        boundary = boundary.extract_surface(algorithm="dataset_surface")
        distance = vtk.vtkImplicitPolyDataDistance()
        distance.SetInput(surface)
        errors = [abs(distance.EvaluateFunction(p)) for p in boundary.points]
        # The voxel staircase alone is about 0.75 mm off on average.
        self.assertLess(float(np.mean(errors)), 0.2)

    def test_resolution_limit(self) -> None:
        cube = vtk.vtkCubeSource()
        cube.SetBounds(0, 1000, 0, 1000, 0, 1000)
        cube.Update()
        with self.assertRaisesRegex(ValueError, "coarser"):
            worker.voxelize(cube.GetOutput(), 0.1)


class AnatomyNameTests(unittest.TestCase):
    """Slicer model names map onto MONAI-Physio taxonomy spellings."""

    def test_candidates(self) -> None:
        self.assertEqual(worker.anatomy_candidates("Left Lung"), ["left_lung", "lung_left"])
        self.assertEqual(
            worker.anatomy_candidates("left ventricle"),
            ["left_ventricle", "ventricle_left"],
        )
        self.assertEqual(worker.anatomy_candidates("heart"), ["heart"])
        self.assertEqual(worker.anatomy_candidates("  "), [])
        self.assertEqual(
            worker.anatomy_candidates("pulmonary venous system"),
            ["pulmonary_vein", "vein_pulmonary"],
        )

    def test_taxonomy_group_fallback(self) -> None:
        class Anatomy:
            entries = {"bone": "Bone", "vein": "Vein", "other": "Other"}

            def resolve_anatomy_type(self, name: str) -> Any:
                return next((v for k, v in self.entries.items() if k in name), None)

        groups = {
            frozenset(worker.anatomy_tokens(label)): group
            for label, group in (
                ("rib_left_1", "bone"), ("vertebrae_L2", "bone"),
                ("clavicula_left", "bone"), ("esophagus", "soft_tissue"),
            )
        }
        anatomy = Anatomy()
        self.assertEqual(
            worker.select_anatomy(anatomy, "left rib 1", groups),
            ("bone", "taxonomy group"),
        )
        self.assertEqual(
            worker.select_anatomy(anatomy, "L2 vertebra", groups)[0], "bone"
        )
        self.assertEqual(
            worker.select_anatomy(anatomy, "left clavicle", groups)[0], "bone"
        )
        # Organ-level entries win over the taxonomy group.
        self.assertEqual(
            worker.select_anatomy(anatomy, "portal vein and splenic vein", groups),
            ("portal_vein_splenic_vein", "name"),
        )
        # A group without a render entry falls back to "other".
        self.assertEqual(
            worker.select_anatomy(anatomy, "esophagus", groups),
            ("other", "no match"),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
