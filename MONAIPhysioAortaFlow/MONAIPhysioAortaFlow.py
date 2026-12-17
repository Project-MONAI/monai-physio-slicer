# SPDX-License-Identifier: Apache-2.0
"""Scripted 3D Slicer module simulating aortic blood flow driven by the
simulated heart of one chest CT (MONAI-Physio tutorials 0 and 19-21)."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

# The shared MONAIPhysioLib ships with MONAIPhysioExportUSD. Installed modules
# share one directory; from a source checkout add the sibling module directory.
_SIBLING = Path(__file__).resolve().parent.parent / "MONAIPhysioExportUSD"
if _SIBLING.is_dir() and str(_SIBLING) not in sys.path:
    sys.path.append(str(_SIBLING))

from MONAIPhysioLib.helper import MONAIPhysioHelper  # noqa: E402
from MONAIPhysioLib.runtime import (  # noqa: E402
    ensure_flow_dependencies,
    flow_dependency_problem,
    python_slicer,
)
from MONAIPhysioLib.segmenters import (  # noqa: E402
    AORTA_SEGMENTERS,
    CHEST_CT,
    DEFAULT_AORTA_SEGMENTER,
    DEFAULT_HEART_SEGMENTER,
    HEART_SEGMENTERS,
    LICENSE_ENVIRONMENT,
    totalsegmentator_heart_model_present,
    totalsegmentator_home,
    totalsegmentator_license_set,
)

SETTINGS = "MONAIPhysio/AortaFlow/"
DEFAULT_FOLDER = Path.home() / "MONAIPhysioAortaFlow"
WORKER = "aorta_flow_worker.py"
HEART_WEIGHTS = "physicsnemo_mgn_duke_heart_motion"
# Slicer's GenericAnatomyColors heart color, if the color table is unavailable.
HEART_COLOR = (206 / 255, 110 / 255, 84 / 255)
# The flow models (aorta_flow_worker.MODELS): label and whether cuDSS is needed.
MODELS = (
    ("1d", "1D rigid wall (Tutorial 19; minutes)", False),
    ("3d", "3D rigid wall (Tutorial 20; needs NVIDIA cuDSS)", True),
    ("fsi", ("3D fluid-structure interaction (Tutorial 21; about an hour; "
             "about 60 GB of GPU memory; needs NVIDIA cuDSS)"), True),
)
# The example patient of Tutorials 19-21 (aorta_flow_worker defaults).
DEFAULT_HEART_RATE = 60.0
DEFAULT_SYSTOLIC = 112.0
DEFAULT_DIASTOLIC = 78.0
DEFAULT_FRAMES = 10
MAX_FRAMES = 50
# LPS to RAS: x and y change sign.
LPS_TO_RAS = (-1.0, -1.0, 1.0)
# The streamline seed region placed when results load: centered this far
# inside the root inlet, across the flow its half-width is this fraction of
# the inlet's equivalent radius, and along the flow it is this half-thick.
SEED_OFFSET_MM = 3.0
SEED_RADIUS_FRACTION = 0.5
SEED_HALF_DEPTH_MM = 0.5
# Streamline controls: seed spacing within the region, the longest a line is
# traced, and the radius of the tube drawn around it (0 draws lines).
DEFAULT_SEED_SPACING_MM = 1.5
DEFAULT_STREAMLINE_LENGTH_MM = 500.0
DEFAULT_TUBE_RADIUS_MM = 0.3
MAX_SEEDS = 2000


class MONAIPhysioAortaFlow(ScriptedLoadableModule):
    """Register the module in Slicer's Simulation category."""

    def __init__(self, parent: Any) -> None:
        super().__init__(parent)
        parent.title = "MONAI-Physio Aortic Flow"
        parent.categories = ["Simulation"]
        parent.contributors = ["Stephen Aylward"]
        parent.dependencies = []
        parent.icon = qt.QIcon(str(
            Path(__file__).parent / "Resources/Icons/MONAIPhysioAortaFlow.png"
        ))
        parent.helpText = (
            "Simulates the blood flow in the aorta of a chest CT loaded in "
            "Slicer, driven by that CT's simulated heartbeat, following "
            "MONAI-Physio's cardiac tutorial 0 and Tutorials 19-21. One Apply "
            "runs four steps: (1) segments the heart (TotalSegmentator "
            "heartchambers_highres with an academic license by default, "
            "Simpleware Medical ASCardio or NV-Segment-CTMR), fits the Duke heart "
            "shape model and predicts a heartbeat; (2) warps the left ventricle "
            "through that heartbeat and turns its volume loss into the aortic "
            "inflow; (3) segments the aorta and its arch branches (TotalSegmentator "
            "'total' by default, reused from step 1 when that ran TotalSegmentator, "
            "or NV-Segment-CTMR); (4) simulates the 1D rigid-wall (Tutorial 19), 3D "
            "rigid-wall (Tutorial 20) or 3D fluid-structure interaction (Tutorial "
            "21) flow over three beats, with the outlets calibrated to the "
            "patient's blood pressure. With 'Reuse completed steps', a step whose "
            "inputs are unchanged is not repeated.\n\n"
            "Results load as sequences: the heart surfaces, and over the last "
            "simulated beat the lumen colored by speed (3D) or a tube along the "
            "centerline colored by section-mean velocity (1D), and the velocity "
            "as a transform sequence ('Aorta velocity'): the distance blood "
            "moves in one frame interval. Show it in the Transforms module as "
            "glyphs, grid or contours. For 1D it is the section-mean velocity "
            "along the centerline, in the trunk only.\n\n"
            "Instantaneous streamlines of the shown frame are traced from the "
            "seeds filling the 'Streamline seeds' box, placed just inside the "
            "aortic root. Drag its handles to move, rotate or resize it; the "
            "Streamlines section sets the seed spacing, the maximum length and "
            "the tube radius.\n\n"
            "These are the tutorials' educational models: rigid or simple elastic "
            "walls, Newtonian blood, assumed outlet parameters calibrated to the "
            "input pressures; mesh and time-step convergence of the 3D models is "
            "not established. They are not for clinical use.\n\n"
            "Requirements: a CUDA GPU supported by the installed PyTorch with 16 GB "
            "or more of memory (about 60 GB for the fluid-structure "
            "interaction model), and about 40 GB of free system memory. 'Set up "
            "MONAI-Physio in Slicer...' installs MONAI-Physio; 'Set up aortic "
            "flow...' then installs scikit-image, netgen-mesher (LGPL-2.1, bundles "
            "OpenCASCADE) and NVIDIA cuDSS, after asking.\n\n"
            "Downloads: the pretrained heart-motion network (into "
            "~/.monai_physio/network_weights), the TotalSegmentator models (into "
            "~/.totalsegmentator) and NV-Segment-CTMR (about 870 MB) when used, "
            "each after asking. 'Download sample' fetches an 89 MB chest CT. "
            "Nothing else is downloaded or sent."
        )
        parent.acknowledgementText = "Built on MONAI-Physio and 3D Slicer."


def velocity_image(transform: Any, frame_interval_s: float) -> Any:
    """The velocity (m/s, RAS) of a displacement_transform grid as an
    axis-aligned vtkImageData, which vtkStreamTracer interpolates.

    The grid's direction must be axis aligned (the worker writes identity LPS
    directions, diag(-1, -1, 1) in RAS); a reversed axis is flipped back.
    """
    import numpy as np
    import vtk
    from vtk.util import numpy_support

    grid = transform.GetDisplacementGrid()
    direction = slicer.util.arrayFromVTKMatrix(transform.GetGridDirectionMatrix())[:3, :3]
    signs = np.diag(direction)
    if not np.allclose(np.abs(direction), np.eye(3)):
        raise ValueError("The velocity grid is not axis aligned")
    nx, ny, nz = grid.GetDimensions()
    spacing = np.asarray(grid.GetSpacing())
    origin = np.asarray(grid.GetOrigin(), dtype=np.float64)
    vectors = numpy_support.vtk_to_numpy(grid.GetPointData().GetScalars())
    vectors = vectors.reshape(nz, ny, nx, 3) / (frame_interval_s * 1e3)
    sizes = np.array([nx, ny, nz])
    for axis in range(3):
        if signs[axis] < 0:
            vectors = np.flip(vectors, axis=2 - axis)
            origin[axis] -= (sizes[axis] - 1) * spacing[axis]
    image = vtk.vtkImageData()
    image.SetDimensions(nx, ny, nz)
    image.SetSpacing(*spacing)
    image.SetOrigin(*origin)
    array = numpy_support.numpy_to_vtk(
        np.ascontiguousarray(vectors.reshape(-1, 3), dtype=np.float64), deep=True
    )
    array.SetName("velocity_m_s")
    image.GetPointData().SetVectors(array)
    return image


class FlowStreamlines:
    """Streamlines of the shown flow frame, traced from a movable seed region.

    Seeds fill the region (a markups ROI) on a regular grid; each line is
    traced forward through the shown frame's velocity: the lumen mesh's
    velocity_m_s (3D and FSI) or the section-mean velocity field (1D). These
    are instantaneous streamlines, not pathlines. Moving, rotating or resizing
    the region, showing another frame or changing a setting traces again.
    """

    def __init__(
        self, roi: Any, output: Any, lumen: Any = None, field: Any = None,
        frame_interval_s: float = 0.03,
    ) -> None:
        import vtk

        if (lumen is None) == (field is None):
            raise ValueError("Give either the lumen or the velocity field proxy")
        self.roi, self.output, self.lumen, self.field = roi, output, lumen, field
        self.frame_interval_s = frame_interval_s
        self.spacing_mm = DEFAULT_SEED_SPACING_MM
        self.length_mm = DEFAULT_STREAMLINE_LENGTH_MM
        self.tube_radius_mm = DEFAULT_TUBE_RADIUS_MM
        self.seed_count = 0
        self.line_count = 0
        self.on_traced: Optional[Any] = None
        self._image: Any = None
        self._image_time = -1
        tracer = vtk.vtkStreamTracer()
        tracer.SetInputArrayToProcess(
            0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "velocity_m_s"
        )
        tracer.SetIntegratorTypeToRungeKutta45()
        tracer.SetIntegrationDirectionToForward()
        tracer.SetIntegrationStepUnit(vtk.vtkStreamTracer.CELL_LENGTH_UNIT)
        tracer.SetInitialIntegrationStep(0.2)
        tracer.SetMinimumIntegrationStep(0.01)
        tracer.SetMaximumIntegrationStep(0.5)
        tracer.SetMaximumNumberOfSteps(20000)
        tracer.SetTerminalSpeed(1e-4)  # m/s
        self.tracer = tracer
        self._pending = False
        self._observations: list[tuple[Any, int]] = []
        events = [(roi, slicer.vtkMRMLMarkupsNode.PointModifiedEvent),
                  (roi, vtk.vtkCommand.ModifiedEvent)]
        events.append((lumen or field, vtk.vtkCommand.ModifiedEvent))
        if field is not None:
            events.append((field, slicer.vtkMRMLTransformNode.TransformModifiedEvent))
        for node, event in events:
            self._observations.append((node, node.AddObserver(event, self._schedule)))

    def configure(
        self, spacing_mm: Optional[float] = None, length_mm: Optional[float] = None,
        tube_radius_mm: Optional[float] = None,
    ) -> None:
        """Change the seed spacing, the maximum length or the tube radius."""
        if spacing_mm is not None:
            self.spacing_mm = float(spacing_mm)
        if length_mm is not None:
            self.length_mm = float(length_mm)
        if tube_radius_mm is not None:
            self.tube_radius_mm = float(tube_radius_mm)
        self._schedule()

    def seeds(self) -> Any:
        """World (RAS) seed points: a grid spaced spacing_mm filling the
        region, centered in it, at most MAX_SEEDS (evenly thinned)."""
        import numpy as np

        radius = [0.0, 0.0, 0.0]
        self.roi.GetRadiusXYZ(radius)
        axes = []
        for r in radius:
            count = int(np.floor(2.0 * max(r, 0.0) / self.spacing_mm + 1e-9)) + 1
            axes.append((np.arange(count) - (count - 1) / 2.0) * self.spacing_mm)
        local = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        if len(local) > MAX_SEEDS:
            local = local[np.linspace(0, len(local) - 1, MAX_SEEDS).astype(int)]
        matrix = slicer.util.arrayFromVTKMatrix(self.roi.GetObjectToWorldMatrix())
        return local @ matrix[:3, :3].T + matrix[:3, 3]

    def _dataset(self) -> Any:
        if self.lumen is not None:
            return self.lumen.GetMesh()
        transform = self.field.GetTransformToParent()
        grid = transform.GetDisplacementGrid() if transform is not None else None
        if grid is None:
            return None
        if self._image is None or grid.GetMTime() != self._image_time:
            self._image = velocity_image(transform, self.frame_interval_s)
            self._image_time = grid.GetMTime()
        return self._image

    def _schedule(self, *args: Any) -> None:
        """Trace once control returns to the event loop, however many events
        arrive before then (dragging the region sends many)."""
        if not self._pending:
            self._pending = True
            qt.QTimer.singleShot(0, self.update)

    def update(self) -> None:
        """Trace the streamlines of the shown frame now."""
        import numpy as np
        import vtk
        from vtk.util import numpy_support

        self._pending = False
        if not self._observations:
            return
        dataset = self._dataset()
        seeds = self.seeds()
        self.seed_count = len(seeds)
        lines = vtk.vtkPolyData()
        if dataset is not None and dataset.GetNumberOfPoints():
            points = vtk.vtkPoints()
            points.SetData(numpy_support.numpy_to_vtk(seeds, deep=True))
            source = vtk.vtkPolyData()
            source.SetPoints(points)
            self.tracer.SetInputData(dataset)
            self.tracer.SetSourceData(source)
            self.tracer.SetMaximumPropagation(self.length_mm)
            self.tracer.Update()
            lines.DeepCopy(self.tracer.GetOutput())
        velocity = lines.GetPointData().GetArray("velocity_m_s")
        if velocity is not None:
            speed = numpy_support.numpy_to_vtk(
                np.linalg.norm(numpy_support.vtk_to_numpy(velocity), axis=1), deep=True
            )
            speed.SetName("speed_m_s")
            lines.GetPointData().AddArray(speed)
            lines.GetPointData().SetActiveScalars("speed_m_s")
        self.line_count = lines.GetNumberOfLines()
        if self.tube_radius_mm > 0 and self.line_count:
            tube = vtk.vtkTubeFilter()
            tube.SetInputData(lines)
            tube.SetRadius(self.tube_radius_mm)
            tube.SetNumberOfSides(8)
            tube.CappingOn()
            tube.Update()
            lines = tube.GetOutput()
        self.output.SetAndObservePolyData(lines)
        if self.on_traced is not None:
            self.on_traced(self)

    def cleanup(self) -> None:
        """Stop following the region, the frame and the settings."""
        for node, tag in self._observations:
            node.RemoveObserver(tag)
        self._observations = []


class MONAIPhysioAortaFlowLogic(ScriptedLoadableModuleLogic):
    """Worker command line and loading of the results into the scene."""

    def __init__(self) -> None:
        super().__init__()
        # The streamlines traced from the seed region of the loaded results.
        self.streamlines: Optional[FlowStreamlines] = None

    @staticmethod
    def weights_directory() -> Path:
        """Where the pretrained networks are kept (as MONAI-Physio Simulation)."""
        return Path.home() / ".monai_physio" / "network_weights"

    @staticmethod
    def worker_path() -> Path:
        worker = (
            Path(__file__).resolve().parent.parent / "MONAIPhysioExportUSD"
            / "MONAIPhysioLib" / WORKER
        )
        if not worker.is_file():
            import MONAIPhysioLib

            worker = Path(MONAIPhysioLib.__file__).resolve().parent / WORKER
        if not worker.is_file():
            raise FileNotFoundError(f"Bundled aortic flow worker is missing: {worker}")
        return worker

    @classmethod
    def worker_arguments(
        cls,
        image: Path,
        name: str,
        weights_dir: Path,
        output_dir: Path,
        model: str = "1d",
        frames: int = DEFAULT_FRAMES,
        heart_rate: float = DEFAULT_HEART_RATE,
        systolic: float = DEFAULT_SYSTOLIC,
        diastolic: float = DEFAULT_DIASTOLIC,
        heart_segmenter: str = DEFAULT_HEART_SEGMENTER,
        simpleware_exe: Optional[str] = None,
        aorta_segmenter: str = DEFAULT_AORTA_SEGMENTER,
        reuse: bool = True,
    ) -> list[str]:
        """The worker's command line."""
        arguments = [
            "-u", str(cls.worker_path()), "--image", str(image), "--name", name,
            "--weights-dir", str(weights_dir), "--output-dir", str(output_dir),
            "--model", model, "--frames", str(frames),
            "--heart-rate", f"{heart_rate:g}",
            "--systolic", f"{systolic:g}", "--diastolic", f"{diastolic:g}",
            "--heart-segmenter", heart_segmenter,
            "--aorta-segmenter", aorta_segmenter,
        ]
        if heart_segmenter == "simpleware" and simpleware_exe:
            arguments += ["--simpleware-exe", simpleware_exe]
        if reuse:
            arguments.append("--reuse")
        return arguments

    @staticmethod
    def _discard(node: Any) -> None:
        """Remove a node together with its display and storage nodes."""
        scene = slicer.mrmlScene
        for index in range(node.GetNumberOfDisplayNodes()):
            display = node.GetNthDisplayNode(index)
            if display is not None:
                scene.RemoveNode(display)
        storage = node.GetStorageNode() if hasattr(node, "GetStorageNode") else None
        if storage is not None:
            scene.RemoveNode(storage)
        scene.RemoveNode(node)

    @staticmethod
    def displacement_transform(path: str) -> Any:
        """A vtkOrientedGridTransform in RAS from an LPS ITK displacement field.

        The field holds how far blood moves in one frame interval (mm), so the
        transform maps each point to where its blood is one frame later. VTK
        holds the edge value beyond the grid; the worker's fields have a zero
        border (aorta_flow_views.field_grid pads the lumen by one voxel).
        """
        import numpy as np
        import SimpleITK as sitk
        import vtk
        from vtk.util import numpy_support

        image = sitk.ReadImage(path)
        flip = np.diag(LPS_TO_RAS)
        vectors = sitk.GetArrayFromImage(image).reshape(-1, 3) @ flip
        grid = vtk.vtkImageData()
        grid.SetDimensions(*image.GetSize())
        grid.SetSpacing(*image.GetSpacing())
        grid.SetOrigin(*(flip @ np.asarray(image.GetOrigin())))
        array = numpy_support.numpy_to_vtk(
            np.ascontiguousarray(vectors, dtype=np.float64), deep=True
        )
        array.SetName("displacement_mm")
        grid.GetPointData().SetScalars(array)
        direction = flip @ np.asarray(image.GetDirection()).reshape(3, 3)
        matrix = vtk.vtkMatrix4x4()
        for row in range(3):
            for column in range(3):
                matrix.SetElement(row, column, direction[row, column])
        transform = slicer.vtkOrientedGridTransform()
        transform.SetDisplacementGridData(grid)
        transform.SetGridDirectionMatrix(matrix)
        transform.SetInterpolationModeToLinear()
        return transform

    @staticmethod
    def seed_frame(inlet: dict[str, Any]) -> tuple[Any, Any]:
        """The default seed region's object-to-world matrix (RAS) and radii.

        inlet is the worker's root inlet (LPS): its center, outward normal and
        equivalent radius. The region's third axis runs along the flow (into
        the lumen); its center lies SEED_OFFSET_MM inside the inlet.
        """
        import numpy as np

        flip = np.asarray(LPS_TO_RAS)
        flow = -flip * np.asarray(inlet["normal"], dtype=np.float64)
        flow /= np.linalg.norm(flow)
        helper = np.eye(3)[int(np.argmin(np.abs(flow)))]
        across = np.cross(flow, helper)
        across /= np.linalg.norm(across)
        matrix = np.eye(4)
        matrix[:3, 0], matrix[:3, 1], matrix[:3, 2] = across, np.cross(flow, across), flow
        matrix[:3, 3] = flip * np.asarray(inlet["center_mm"]) + SEED_OFFSET_MM * flow
        half_width = SEED_RADIUS_FRACTION * float(inlet["radius_mm"])
        return matrix, (half_width, half_width, SEED_HALF_DEPTH_MM)

    def place_seed_region(self, roi: Any, inlet: dict[str, Any]) -> None:
        """Move roi to the default seed region of the inlet."""
        matrix, radius = self.seed_frame(inlet)
        roi.SetAndObserveObjectToNodeMatrix(slicer.util.vtkMatrixFromArray(matrix))
        roi.SetRadiusXYZ(*radius)

    def _seed_region(self, inlet: dict[str, Any]) -> Any:
        roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", "Streamline seeds")
        self.place_seed_region(roi, inlet)
        roi.CreateDefaultDisplayNodes()
        display = roi.GetDisplayNode()
        display.SetHandlesInteractive(True)
        display.SetFillOpacity(0.2)
        return roi

    def _sequence(
        self, browser: Any, name: str, index_name: str, unit: str,
        values: list[str], nodes: Any,
    ) -> tuple[Any, Any]:
        """A sequence of the nodes nodes(i) yields, added to the browser."""
        scene = slicer.mrmlScene
        sequence = scene.AddNewNodeByClass("vtkMRMLSequenceNode", name)
        sequence.SetIndexName(index_name)
        sequence.SetIndexUnit(unit)
        for value, node in zip(values, nodes):
            sequence.SetDataNodeAtValue(node, value)
            self._discard(node)
        if browser.GetMasterSequenceNode() is None:
            browser.SetAndObserveMasterSequenceNodeID(sequence.GetID())
        else:
            browser.AddSynchronizedSequenceNodeID(sequence.GetID())
        return sequence, browser.GetProxyNode(sequence)

    @staticmethod
    def _color_by(proxy: Any, scalar: str, low: float, high: float) -> None:
        display = proxy.GetDisplayNode() if proxy is not None else None
        if display is None:
            return
        display.SetActiveScalarName(scalar)
        display.SetAndObserveColorNodeID("vtkMRMLColorTableNodeRainbow")
        display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
        display.SetScalarRange(low, high if high > low else low + 1.0)
        display.SetScalarVisibility(True)

    def _models(self, paths: list[str], scalar: Optional[str], ranges: list[float]) -> Any:
        """Load each model, widening ranges [low, high] by its scalar's range."""
        for path in paths:
            model = slicer.util.loadModel(path)
            if scalar:
                array = model.GetMesh().GetPointData().GetArray(scalar)
                if array is not None and array.GetNumberOfTuples():
                    low, high = array.GetRange()
                    ranges[0], ranges[1] = min(ranges[0], low), max(ranges[1], high)
            yield model

    def load_results(
        self, result: dict[str, Any],
        heart_color: tuple[float, float, float] = HEART_COLOR,
    ) -> list[Any]:
        """Load the heart and flow sequences, the aorta labels and the summary.

        When the result has the root inlet, a "Streamline seeds" region is
        placed just inside it and self.streamlines traces "Aorta streamlines
        from seeds" from it, following the region and the shown frame.

        Returns the created nodes so a rerun can replace them.
        """
        scene = slicer.mrmlScene
        created: list[Any] = []
        if self.streamlines is not None:
            self.streamlines.cleanup()
            self.streamlines = None

        heart = result["heart"]
        browser = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Cardiac motion")
        created.append(browser)
        surfaces, proxy = self._sequence(
            browser, "Heart surfaces", "cardiac stage", "",
            [f"{s:g}" for s in heart["stages"]], self._models(heart["surfaces"], None, [0, 0]),
        )
        if proxy is not None and proxy.GetDisplayNode() is not None:
            proxy.GetDisplayNode().SetColor(*heart_color)
        created += [surfaces, proxy]
        browser.SetPlaybackRateFps(float(heart["frames_per_second"]))
        browser.SetPlaybackLooped(True)

        flow = result["flow"]
        times = [f"{t:.3f}" for t in flow["times_s"]]
        browser = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Aortic flow")
        created.append(browser)
        region = lumen_proxy = line_proxy = None
        if "lumen" in flow:
            speeds = [float("inf"), float("-inf")]
            lumen, region = self._sequence(
                browser, "Aorta lumen", "time", "s", times,
                self._models(flow["lumen"], "speed_m_s", speeds),
            )
            self._color_by(region, "speed_m_s", 0.0, speeds[1])
            if region is not None and region.GetDisplayNode() is not None:
                region.GetDisplayNode().SetOpacity(0.3)
            lines, line_proxy = self._sequence(
                browser, "Aorta streamlines", "time", "s", times,
                self._models(flow["streamlines"], None, [0, 0]),
            )
            self._color_by(line_proxy, "speed_m_s", 0.0, speeds[1])
            created += [lumen, region, lines, line_proxy]
            lumen_proxy, speed_max = region, speeds[1]
        else:
            velocities = [float("inf"), float("-inf")]
            line, line_proxy = self._sequence(
                browser, "Aorta centerline", "time", "s", times,
                self._models(flow["centerline"], "velocity_m_s", velocities),
            )
            self._color_by(line_proxy, "velocity_m_s", *velocities)
            speed_max = max(abs(v) for v in velocities)
            region = slicer.util.loadModel(flow["lumen_surface"])
            region.SetName("Aorta lumen surface")
            if region.GetDisplayNode() is not None:
                region.GetDisplayNode().SetOpacity(0.3)
            created += [line, line_proxy, region]

        def transforms() -> Any:
            for path in flow["velocity"]:
                node = scene.AddNewNodeByClass("vtkMRMLGridTransformNode")
                node.SetAndObserveTransformToParent(self.displacement_transform(path))
                yield node

        field, field_proxy = self._sequence(
            browser, "Aorta velocity", "time", "s", times, transforms(),
        )
        created += [field, field_proxy]
        if field_proxy is not None:
            field_proxy.CreateDefaultDisplayNodes()
            display = field_proxy.GetDisplayNode()
            display.SetVisualizationMode(slicer.vtkMRMLTransformDisplayNode.VIS_MODE_GLYPH)
            display.SetGlyphType(slicer.vtkMRMLTransformDisplayNode.GLYPH_TYPE_ARROW)
            display.SetGlyphSpacingMm(4.0)
            if region is not None:
                display.SetAndObserveRegionNode(region)
            display.SetVisibility(True)
            display.SetVisibility3D(True)
            display.SetVisibility2D(False)
        browser.SetPlaybackRateFps(1.0 / float(flow["frame_interval_s"]))
        browser.SetPlaybackLooped(True)

        if "inlet" in flow and field_proxy is not None:
            roi = self._seed_region(flow["inlet"])
            output = scene.AddNewNodeByClass("vtkMRMLModelNode", "Aorta streamlines from seeds")
            output.CreateDefaultDisplayNodes()
            self._color_by(output, "speed_m_s", 0.0, speed_max)
            created += [roi, output]
            self.streamlines = FlowStreamlines(
                roi, output, lumen=lumen_proxy,
                field=None if lumen_proxy is not None else field_proxy,
                frame_interval_s=float(flow["frame_interval_s"]),
            )
            self.streamlines.update()
            # The seeded lines replace the fixed ones from the whole inlet.
            shown = line_proxy.GetDisplayNode() if lumen_proxy is not None else None
            if shown is not None:
                shown.SetVisibility(False)

        labels = slicer.util.loadLabelVolume(
            result["aorta"]["labelmap"], {"name": "Aorta labels"}
        )
        # Slicer makes a loaded node's name unique; the label name is wanted.
        labels.SetName("Aorta labels")
        created.append(labels)
        created.append(self.summary_table(result))
        if slicer.app.layoutManager() is not None:
            slicer.util.resetThreeDViews()
        return created

    @staticmethod
    def summary_rows(result: dict[str, Any]) -> list[tuple[str, str]]:
        """(quantity, value) rows: the inflow, then the flow summary."""
        rows = [("model", str(result["model"]))]
        rows.append(("branches", ", ".join(result["aorta"].get("branches", [])) or "none"))
        for key, value in [*result["inflow"].items(), *result["summary"].items()]:
            if isinstance(value, dict):
                rows += [(f"{key} {k}", f"{v:.4g}") for k, v in value.items()]
            elif isinstance(value, float):
                rows.append((key, f"{value:.4g}"))
            else:
                rows.append((key, str(value)))
        return rows

    def summary_table(self, result: dict[str, Any]) -> Any:
        table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", "Aortic flow summary")
        table.AddColumn().SetName("Quantity")
        table.AddColumn().SetName("Value")
        for quantity, value in self.summary_rows(result):
            row = table.AddEmptyRow()
            table.SetCellText(row, 0, quantity)
            table.SetCellText(row, 1, value)
        return table


class MONAIPhysioAortaFlowWidget(ScriptedLoadableModuleWidget):
    """Run the worker asynchronously, then load its results."""

    def setup(self) -> None:
        super().setup()
        self.logic = MONAIPhysioAortaFlowLogic()
        self.helper = MONAIPhysioHelper()
        self.helper.done_message = "Done. Results are loaded as sequences."
        self.helper.on_finished = self._run_finished
        self.created: list[Any] = []
        self.work: Optional[tempfile.TemporaryDirectory[str]] = None
        self.output_dir: Optional[Path] = None
        self.heart_color = HEART_COLOR
        self.inlet: Optional[dict[str, Any]] = None
        self.helper.build_header(self.layout, with_models=False)
        flow_setup = qt.QPushButton("Set up aortic flow...")
        flow_setup.toolTip = (
            "Install the aortic flow's packages into Slicer's Python, after "
            "asking: scikit-image, netgen-mesher (LGPL-2.1, bundles OpenCASCADE) "
            "and NVIDIA cuDSS for the installed PyTorch's CUDA version. Run "
            "'Set up MONAI-Physio in Slicer...' first."
        )
        flow_setup.clicked.connect(self._setup_flow)
        self.layout.insertWidget(self.layout.indexOf(self.helper.setup_button) + 1, flow_setup)
        self.helper.add_action_button(flow_setup)

        form = self.helper.section(self.layout, "Input")
        self.volume = slicer.qMRMLNodeComboBox()
        self.volume.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volume.addEnabled = False
        self.volume.removeEnabled = False
        self.volume.noneEnabled = False
        self.volume.toolTip = (
            "Chest CT, loaded in Slicer, showing the heart and the aortic arch. "
            "A contrast-enhanced CT separates the heart chambers best."
        )
        self.volume.setMRMLScene(slicer.mrmlScene)
        download = qt.QPushButton("Download sample")
        download.toolTip = (
            "Download and load the sample chest CT (89 MB, cached after the "
            "first download), the CT used by MONAI-Physio's tutorial 0"
        )
        download.clicked.connect(self._download_sample)
        row = qt.QHBoxLayout()
        row.addWidget(self.volume, 1)
        row.addWidget(download)
        form.addRow("Chest CT", row)

        form = self.helper.section(self.layout, "Heart")
        self.heart_segmenter = self._combo(
            HEART_SEGMENTERS, self._setting("heartSegmenter", DEFAULT_HEART_SEGMENTER)
        )
        self.heart_segmenter.toolTip = (
            "TotalSegmentator heartchambers_highres separates the myocardium and "
            "the four chambers, giving the left ventricle the inflow is measured "
            "from; it needs a TotalSegmentator academic license (free, "
            "non-commercial). Simpleware Medical ASCardio gives the geometry the "
            "heart model was built from (a separate commercial install). "
            "NV-Segment-CTMR can return the heart as one region on non-contrast "
            "CTs, leaving no left ventricle."
        )
        form.addRow("Heart segmenter", self.heart_segmenter)
        self.license_number = qt.QLineEdit()
        self.license_number.echoMode = qt.QLineEdit.Password
        self.license_number.toolTip = (
            "Your TotalSegmentator academic license number (request one at "
            "https://backend.totalsegmentator.com/license-academic/). Required "
            "unless one is already set, in TotalSegmentator's configuration or "
            f"the {LICENSE_ENVIRONMENT} environment variable. It is passed to the "
            "worker by environment variable, not saved by this module, shown in "
            "the log or put on a command line."
        )
        self.license_label = qt.QLabel("TotalSegmentator license")
        form.addRow(self.license_label, self.license_number)
        self.simpleware_exe = qt.QLineEdit()
        self.simpleware_exe.text = self._setting("simplewareExecutable", "")
        self.simpleware_exe.placeholderText = (
            "C:/Program Files/Synopsys/Simpleware Medical/Y-2026.03/"
            "ConsoleSimplewareMedical.exe"
        )
        self.simpleware_exe.toolTip = (
            "ConsoleSimplewareMedical.exe of the Simpleware Medical installation "
            "(with the ASCardio module). Leave empty for the default path shown."
        )
        self.simpleware_label = qt.QLabel("Simpleware executable")
        form.addRow(self.simpleware_label, self.simpleware_exe)
        self.frames = qt.QSpinBox()
        self.frames.setRange(2, MAX_FRAMES)
        self.frames.value = int(self._setting("frames", str(DEFAULT_FRAMES)))
        self.frames.toolTip = (
            "Heart surfaces shown per heartbeat. The inflow is measured over 50 "
            "stages of the beat, whatever this is."
        )
        form.addRow("Frames per heartbeat", self.frames)
        self.heart_rate = self._number(1.0, 240.0, "heartRate", DEFAULT_HEART_RATE)
        self.heart_rate.toolTip = (
            "The patient's heart rate: the heartbeat's playback speed and the "
            "beat period of the flow simulation."
        )
        form.addRow("Heart rate (beats per minute)", self.heart_rate)

        form = self.helper.section(self.layout, "Aorta")
        self.aorta_segmenter = self._combo(
            AORTA_SEGMENTERS, self._setting("aortaSegmenter", DEFAULT_AORTA_SEGMENTER)
        )
        self.aorta_segmenter.toolTip = (
            "Segmenter of the aorta and its arch branches (brachiocephalic trunk, "
            "left common carotid and left subclavian arteries), each branch an "
            "outlet of the flow. TotalSegmentator's open 'total' task needs no "
            "license; with the TotalSegmentator heart segmenter its labels are "
            "reused instead of segmenting again. NV-Segment-CTMR is the segmenter "
            "of Tutorials 19-21 (non-commercial research use)."
        )
        form.addRow("Aorta segmenter", self.aorta_segmenter)

        form = self.helper.section(self.layout, "Flow")
        self.model_buttons: dict[str, Any] = {}
        saved_model = self._setting("model", MODELS[0][0])
        for key, label, _ in MODELS:
            button = qt.QRadioButton(label)
            button.checked = key == saved_model
            form.addRow(button)
            self.model_buttons[key] = button
        if not any(b.checked for b in self.model_buttons.values()):
            self.model_buttons[MODELS[0][0]].checked = True
        pressure_tip = (
            "The patient's {} blood pressure (cuff), an input: the outlets are "
            "calibrated so the simulated aortic root pressure matches it. It is "
            "not a simulation result."
        )
        self.systolic = self._number(40.0, 250.0, "systolic", DEFAULT_SYSTOLIC)
        self.systolic.toolTip = pressure_tip.format("systolic")
        form.addRow("Systolic pressure (mmHg)", self.systolic)
        self.diastolic = self._number(20.0, 200.0, "diastolic", DEFAULT_DIASTOLIC)
        self.diastolic.toolTip = pressure_tip.format("diastolic")
        form.addRow("Diastolic pressure (mmHg)", self.diastolic)

        form = self.helper.section(self.layout, "Output")
        self.output = qt.QLineEdit()
        self.output.text = self._setting("outputFolder", str(DEFAULT_FOLDER))
        self.output.toolTip = "Each CT's results are written to a subfolder named after it."
        browse = qt.QToolButton()
        browse.text = "..."
        browse.toolTip = "Choose the output folder"
        browse.clicked.connect(self._choose_output)
        row = qt.QHBoxLayout()
        row.addWidget(self.output)
        row.addWidget(browse)
        form.addRow("Output folder", row)
        self.reuse = qt.QCheckBox("Reuse completed steps")
        self.reuse.checked = self._setting("reuse", "true") == "true"
        self.reuse.toolTip = (
            "Skip a step (heart, inflow, aorta, flow) whose inputs and outputs are "
            "unchanged since it last completed in this folder, so changing only "
            "the flow model or the pressures reruns only the flow."
        )
        form.addRow(self.reuse)

        self._build_streamline_controls()
        self.helper.build_footer(self.layout)
        self.helper.apply_button.toolTip = (
            "Simulate the heart, the inflow, the aorta and the flow, then load "
            "the results as sequences"
        )
        self.helper.apply_button.clicked.connect(self._run)
        self.heart_segmenter.currentIndexChanged.connect(self._update_ui)
        self._update_ui()

    def _build_streamline_controls(self) -> None:
        """Seed spacing, length and tube radius of the seeded streamlines."""
        form = self.helper.section(self.layout, "Streamlines")
        note = qt.QLabel(
            "After a run, drag the 'Streamline seeds' box (placed just inside "
            "the aortic root) in the 3D or slice views: its handles move, "
            "rotate and resize it. Streamlines are traced from the seeds inside "
            "it through the shown frame's velocity."
        )
        note.wordWrap = True
        form.addRow(note)
        self.seed_spacing = self._spin(0.5, 20.0, 1, 0.5, "seedSpacing",
                                       DEFAULT_SEED_SPACING_MM)
        self.seed_spacing.toolTip = (
            "Distance between the seeds filling the box; a smaller spacing "
            f"starts more streamlines (at most {MAX_SEEDS})."
        )
        form.addRow("Seed spacing (mm)", self.seed_spacing)
        self.streamline_length = self._spin(5.0, 2000.0, 0, 10.0, "streamlineLength",
                                            DEFAULT_STREAMLINE_LENGTH_MM)
        self.streamline_length.toolTip = (
            "The longest a streamline is traced from its seed. Lines also stop "
            "at the lumen wall or where the flow is still."
        )
        form.addRow("Maximum length (mm)", self.streamline_length)
        self.tube_radius = self._spin(0.0, 5.0, 2, 0.05, "tubeRadius",
                                      DEFAULT_TUBE_RADIUS_MM)
        self.tube_radius.toolTip = "Radius of the tube drawn around each line; 0 draws lines."
        form.addRow("Tube radius (mm)", self.tube_radius)
        reset = qt.QPushButton("Reset seed box")
        reset.toolTip = "Put the seed box back just inside the aortic root"
        reset.clicked.connect(self._reset_seeds)
        self.streamline_status = qt.QLabel("No results loaded.")
        row = qt.QHBoxLayout()
        row.addWidget(reset)
        row.addWidget(self.streamline_status, 1)
        form.addRow(row)
        self.streamline_controls = [self.seed_spacing, self.streamline_length,
                                    self.tube_radius, reset]
        for box in (self.seed_spacing, self.streamline_length, self.tube_radius):
            box.valueChanged.connect(self._configure_streamlines)
        self._update_streamline_controls()

    def _spin(self, low: float, high: float, decimals: int, step: float,
              key: str, default: float) -> Any:
        box = qt.QDoubleSpinBox()
        box.setRange(low, high)
        box.decimals = decimals
        box.singleStep = step
        box.value = float(self._setting(key, f"{default:g}"))
        return box

    def _update_streamline_controls(self) -> None:
        streamlines = self.logic.streamlines
        for widget in self.streamline_controls:
            widget.enabled = streamlines is not None
        if streamlines is not None:
            streamlines.on_traced = self._show_streamline_count
            self._configure_streamlines()
        elif self.created:
            self.streamline_status.text = (
                "These results have no root inlet; run again to trace from a seed box."
            )

    def _configure_streamlines(self, *args: Any) -> None:
        streamlines = self.logic.streamlines
        if streamlines is None:
            return
        streamlines.configure(self.seed_spacing.value, self.streamline_length.value,
                              self.tube_radius.value)
        settings = qt.QSettings()
        settings.setValue(SETTINGS + "seedSpacing", f"{self.seed_spacing.value:g}")
        settings.setValue(SETTINGS + "streamlineLength", f"{self.streamline_length.value:g}")
        settings.setValue(SETTINGS + "tubeRadius", f"{self.tube_radius.value:g}")

    def _show_streamline_count(self, streamlines: FlowStreamlines) -> None:
        self.streamline_status.text = (
            f"{streamlines.line_count} streamlines from {streamlines.seed_count} seeds"
        )

    def _reset_seeds(self) -> None:
        streamlines = self.logic.streamlines
        if streamlines is not None and self.inlet is not None:
            self.logic.place_seed_region(streamlines.roi, self.inlet)

    @staticmethod
    def _setting(key: str, default: str) -> str:
        return str(qt.QSettings().value(SETTINGS + key, default))

    @staticmethod
    def _combo(items: Any, current: str) -> Any:
        combo = qt.QComboBox()
        for key, label in items:
            combo.addItem(label, key)
        combo.currentIndex = max(0, combo.findData(current))
        return combo

    def _number(self, low: float, high: float, key: str, default: float) -> Any:
        box = qt.QDoubleSpinBox()
        box.setRange(low, high)
        box.decimals = 0
        box.value = float(self._setting(key, f"{default:g}"))
        return box

    def _heart_segmenter(self) -> str:
        return self.heart_segmenter.itemData(self.heart_segmenter.currentIndex)

    def _aorta_segmenter(self) -> str:
        return self.aorta_segmenter.itemData(self.aorta_segmenter.currentIndex)

    def _model(self) -> str:
        return next(k for k, b in self.model_buttons.items() if b.checked)

    def _update_ui(self, *args: Any) -> None:
        licensed = self._heart_segmenter() == "totalsegmentator-academic"
        simpleware = self._heart_segmenter() == "simpleware"
        for widget in (self.license_label, self.license_number):
            widget.visible = licensed
        for widget in (self.simpleware_label, self.simpleware_exe):
            widget.visible = simpleware
        self.license_number.placeholderText = (
            "A license is already set; enter one to replace it"
            if totalsegmentator_license_set() else "aca_XXXXXXXXXXXXXX (required)"
        )

    def _setup_flow(self) -> None:
        if self.helper.process is not None:
            return
        try:
            if ensure_flow_dependencies(self.helper.log.appendPlainText):
                self.helper.log.appendPlainText("Aortic flow setup completed.")
        except Exception as exc:
            self.helper.log.appendPlainText(str(exc))
            slicer.util.errorDisplay(f"Aortic flow setup did not complete: {exc}")

    def _download_sample(self) -> None:
        """Download (or reuse the cached) sample chest CT and select it."""
        import SampleData

        try:
            with slicer.util.WaitCursor():
                nodes = SampleData.SampleDataLogic().downloadFromURL(
                    uris=CHEST_CT["uris"],
                    fileNames=CHEST_CT["fileNames"],
                    nodeNames=CHEST_CT["nodeNames"],
                    checksums=CHEST_CT["checksums"],
                    loadFileTypes=CHEST_CT["loadFileType"],
                )
        except Exception as exc:
            slicer.util.errorDisplay(f"Could not download the sample CT: {exc}")
            return
        volumes = [n for n in nodes or [] if n.IsA("vtkMRMLScalarVolumeNode")]
        if volumes:
            self.volume.setCurrentNode(volumes[0])

    def _choose_output(self) -> None:
        path = qt.QFileDialog.getExistingDirectory(
            self.parent, "Output folder", self.output.text
        )
        if path:
            self.output.text = path

    def _save_settings(self) -> None:
        settings = qt.QSettings()
        for key, value in (
            ("heartSegmenter", self._heart_segmenter()),
            ("aortaSegmenter", self._aorta_segmenter()),
            ("simplewareExecutable", self.simpleware_exe.text.strip()),
            ("frames", str(self.frames.value)),
            ("heartRate", f"{self.heart_rate.value:g}"),
            ("systolic", f"{self.systolic.value:g}"),
            ("diastolic", f"{self.diastolic.value:g}"),
            ("model", self._model()),
            ("outputFolder", self.output.text.strip()),
            ("reuse", "true" if self.reuse.checked else "false"),
        ):
            settings.setValue(SETTINGS + key, value)

    def _run(self) -> None:
        if self.helper.process is not None:
            return
        try:
            volume = self.volume.currentNode()
            if volume is None:
                raise ValueError("Select a chest CT loaded in Slicer.")
            if not self.output.text.strip():
                raise ValueError("Choose the output folder.")
            if not self.diastolic.value < self.systolic.value:
                raise ValueError("The diastolic pressure must be below the systolic.")
            model = self._model()
            problem = flow_dependency_problem(
                needs_cudss=next(c for k, _, c in MODELS if k == model)
            )
            if problem:
                raise ValueError(problem)
            heart_segmenter = self._heart_segmenter()
            aorta_segmenter = self._aorta_segmenter()
            simpleware_exe = self.simpleware_exe.text.strip()
            if (
                heart_segmenter == "simpleware" and simpleware_exe
                and not Path(simpleware_exe).is_file()
            ):
                raise ValueError(
                    f"Simpleware Medical executable not found: {simpleware_exe}"
                )
            license_number = self.license_number.text.strip()
            licensed = heart_segmenter == "totalsegmentator-academic"
            if licensed and not (license_number or totalsegmentator_license_set()):
                raise ValueError(
                    "TotalSegmentator's heartchambers_highres model needs an "
                    "academic license (free, non-commercial), and none is set. "
                    "Request one at "
                    "https://backend.totalsegmentator.com/license-academic/ and "
                    "enter it in the TotalSegmentator license field, or choose "
                    "another heart segmenter."
                )
            weights_dir = self.logic.weights_directory()
            downloads = []
            if not (weights_dir / HEART_WEIGHTS / "mgn_stage_model.pt").exists():
                downloads.append(
                    f"The pretrained heart-motion network is downloaded once into "
                    f"{weights_dir}."
                )
            if licensed and not totalsegmentator_heart_model_present():
                downloads.append(
                    "TotalSegmentator downloads the models it runs (about 2 GB) "
                    f"once into {totalsegmentator_home()}."
                )
            elif aorta_segmenter == "totalsegmentator" and not licensed:
                downloads.append(
                    "TotalSegmentator downloads its 'total' models once into "
                    f"{totalsegmentator_home()} if they are not there yet."
                )
            if "nvsegment" in (heart_segmenter, aorta_segmenter):
                downloads.append(
                    "NV-Segment-CTMR downloads its weights (about 870 MB, from "
                    "Hugging Face) once if they are not there yet."
                )
            if downloads and not slicer.util.confirmOkCancelDisplay(
                " ".join(downloads) + " Continue?",
                windowTitle="MONAI-Physio Aortic Flow",
            ):
                return
            self._save_settings()
            self.helper.log.clear()
            if volume.GetParentTransformNode() is not None:
                self.helper.log.appendPlainText(
                    "Note: the CT's parent transform is not applied; harden it "
                    "first to simulate in the transformed space."
                )
            name = re.sub(r"[^A-Za-z0-9_-]+", "_", volume.GetName()).strip("_") or "CT"
            self.output_dir = Path(self.output.text.strip()) / name
            self.work = tempfile.TemporaryDirectory(prefix="slicer-aorta-flow-")
            image = Path(self.work.name) / "ct.nrrd"
            storage = slicer.vtkMRMLVolumeArchetypeStorageNode()
            storage.SetFileName(str(image))
            storage.SetUseCompression(False)
            if not storage.WriteData(volume):
                raise OSError(f"Could not write the CT to {image}")
            table = slicer.mrmlScene.GetFirstNodeByName("GenericAnatomyColors")
            if table is not None:
                rgba = [0.0] * 4
                index = table.GetColorIndexByName("heart")
                if index >= 0 and table.GetColor(index, rgba):
                    self.heart_color = (rgba[0], rgba[1], rgba[2])
            arguments = self.logic.worker_arguments(
                image, name, weights_dir, self.output_dir, model,
                self.frames.value, self.heart_rate.value,
                self.systolic.value, self.diastolic.value,
                heart_segmenter, simpleware_exe or None, aorta_segmenter,
                self.reuse.checked,
            )
            self.helper.log.appendPlainText(
                f"Simulating {model.upper()} aortic flow for '{volume.GetName()}'"
            )
            # Registration weights are fetched into ./network_weights; run
            # beside the pretrained networks, as MONAI-Physio Simulation does.
            self.helper.start_worker(
                python_slicer(), arguments, weights_dir.parent,
                {LICENSE_ENVIRONMENT: license_number}
                if licensed and license_number else None,
            )
        except Exception as exc:
            self._cleanup_work()
            self.helper._release()
            slicer.util.errorDisplay(str(exc))

    def _cleanup_work(self) -> None:
        if self.work is not None:
            self.work.cleanup()
            self.work = None

    def _run_finished(self, success: bool) -> None:
        self._cleanup_work()
        if not success or self.output_dir is None:
            return
        try:
            result = json.loads(
                (self.output_dir / "result.json").read_text(encoding="utf-8")
            )
            for node in self.created:
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)
            self.created = self.logic.load_results(result, self.heart_color)
            self.inlet = result["flow"].get("inlet")
            self._update_streamline_controls()
            self.helper.log.appendPlainText(
                f"Loaded {len(result['heart']['surfaces'])} heart surfaces and "
                f"{len(result['flow']['velocity'])} flow frames as sequences. "
                "Show 'Aorta velocity' in the Transforms module to change its "
                "glyphs, grid or contours; drag the 'Streamline seeds' box to "
                "trace streamlines from elsewhere."
            )
        except Exception as exc:
            self.helper.log.appendPlainText(f"Could not load results: {exc}")
            slicer.util.errorDisplay(f"Could not load results: {exc}")

    def cleanup(self) -> None:
        if self.logic.streamlines is not None:
            self.logic.streamlines.cleanup()
        self.helper.cleanup()
        self._cleanup_work()


class MONAIPhysioAortaFlowTest(ScriptedLoadableModuleTest):
    """Check the worker command line and the loading of synthetic results."""

    def runTest(self) -> None:
        self.test_arguments()
        self.test_load_results()

    def test_arguments(self) -> None:
        logic = MONAIPhysioAortaFlowLogic
        default = logic.worker_arguments(Path("ct.nrrd"), "CT", Path("w"), Path("out"))
        self.assertEqual(Path(default[1]).name, WORKER)
        self.assertTrue(Path(default[1]).is_file())

        def value(arguments: list[str], flag: str) -> str:
            return arguments[arguments.index(flag) + 1]

        self.assertEqual(value(default, "--model"), "1d")
        self.assertEqual(value(default, "--heart-segmenter"), "totalsegmentator-academic")
        self.assertEqual(value(default, "--aorta-segmenter"), "totalsegmentator")
        self.assertEqual(
            (value(default, "--systolic"), value(default, "--diastolic")), ("112", "78")
        )
        self.assertIn("--reuse", default)
        self.assertNotIn("--simpleware-exe", default)
        chosen = logic.worker_arguments(
            Path("ct.nrrd"), "CT", Path("w"), Path("out"), "fsi", 20, 72.0, 120.0,
            80.0, "simpleware", "C:/sw/Console.exe", "nvsegment", False,
        )
        self.assertEqual(value(chosen, "--model"), "fsi")
        self.assertEqual(value(chosen, "--frames"), "20")
        self.assertEqual(value(chosen, "--heart-rate"), "72")
        self.assertEqual(value(chosen, "--simpleware-exe"), "C:/sw/Console.exe")
        self.assertEqual(value(chosen, "--aorta-segmenter"), "nvsegment")
        self.assertNotIn("--reuse", chosen)
        self.assertNotIn(
            "--simpleware-exe",
            logic.worker_arguments(
                Path("ct.nrrd"), "CT", Path("w"), Path("out"),
                heart_segmenter="nvsegment", simpleware_exe="C:/sw/Console.exe",
            ),
        )

    def test_load_results(self) -> None:
        """Synthetic 3D results load; the velocity transform moves an RAS
        point by the LPS field vector converted to RAS; the seed region sits
        just inside the inlet and its streamlines follow the flow, the region
        and the settings."""
        with tempfile.TemporaryDirectory() as work:
            self._load_synthetic_results(Path(work))

    def _load_synthetic_results(self, folder: Path) -> None:
        import numpy as np
        import SimpleITK as sitk
        import vtk
        from vtk.util import numpy_support

        sphere = vtk.vtkSphereSource()
        sphere.Update()
        heart = str(folder / "heart.vtp")
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetInputData(sphere.GetOutput())
        writer.SetFileName(heart)
        writer.Write()

        # A 10 x 10 x 20 mm lumen of tetrahedra (LPS) in which blood moves
        # superiorly at 0.5 m/s, entering through its inferior face.
        box = vtk.vtkImageData()
        box.SetDimensions(11, 11, 21)
        tets = vtk.vtkDataSetTriangleFilter()
        tets.SetInputData(box)
        tets.Update()
        grid = tets.GetOutput()
        count = grid.GetNumberOfPoints()
        for name, values in (
            ("velocity_m_s", np.tile([0.0, 0.0, 0.5], (count, 1))),
            ("speed_m_s", np.full(count, 0.5)),
        ):
            array = numpy_support.numpy_to_vtk(values, deep=True)
            array.SetName(name)
            grid.GetPointData().AddArray(array)
        inlet = {"center_mm": [5.0, 5.0, 0.0], "normal": [0.0, 0.0, -1.0],
                 "radius_mm": 4.0}
        lumen = str(folder / "lumen.vtu")
        writer = vtk.vtkXMLUnstructuredGridWriter()
        writer.SetInputData(grid)
        writer.SetFileName(lumen)
        writer.Write()
        line = vtk.vtkLineSource()
        line.Update()
        lines = str(folder / "lines.vtp")
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetInputData(line.GetOutput())
        writer.SetFileName(lines)
        writer.Write()

        lps_vector = np.array([1.0, 2.0, 3.0])
        field = sitk.GetImageFromArray(
            np.broadcast_to(lps_vector, (5, 6, 7, 3)).astype(np.float32), isVector=True
        )
        field.SetOrigin((10.0, 20.0, 30.0))
        field.SetSpacing((2.0, 2.0, 2.0))
        velocity = str(folder / "velocity.mha")
        sitk.WriteImage(field, velocity)
        labels = sitk.Image(4, 4, 4, sitk.sitkUInt8)
        labelmap = str(folder / "aorta.mha")
        sitk.WriteImage(labels, labelmap)

        result = {
            "model": "3d",
            "heart": {"stages": [0.0, 0.5], "frames_per_second": 2.0,
                      "surfaces": [heart, heart]},
            "inflow": {"stroke_volume_ml": 31.5, "ejection_fraction": 0.44},
            "aorta": {"labelmap": labelmap, "branches": ["BCT"]},
            "flow": {"times_s": [0.0, 0.03], "frame_interval_s": 0.03,
                     "lumen": [lumen, lumen], "streamlines": [lines, lines],
                     "velocity": [velocity, velocity], "inlet": inlet},
            "summary": {"root_systolic_mmhg": 111.2,
                        "outlet_flow_shares": {"bct": 0.2, "distal": 0.8}},
        }
        logic = MONAIPhysioAortaFlowLogic()
        created = logic.load_results(result)
        try:
            names = {n.GetName() for n in created if n is not None}
            for name in ("Cardiac motion", "Aortic flow", "Heart surfaces", "Aorta lumen",
                         "Aorta streamlines", "Aorta velocity", "Aorta labels",
                         "Aortic flow summary", "Streamline seeds",
                         "Aorta streamlines from seeds"):
                self.assertIn(name, names)
            sequence = next(n for n in created if n.GetName() == "Aorta velocity")
            self.assertEqual(sequence.GetNumberOfDataNodes(), 2)
            self.assertEqual(sequence.GetIndexUnit(), "s")
            browser = slicer.modules.sequences.logic().GetFirstBrowserNodeForSequenceNode(
                sequence
            )
            self.assertAlmostEqual(browser.GetPlaybackRateFps(), 1.0 / 0.03)
            proxy = browser.GetProxyNode(sequence)
            ras = np.array([-14.0, -24.0, 34.0])  # LPS (14, 24, 34), inside
            moved = np.array(proxy.GetTransformToParent().TransformPoint(*ras))
            np.testing.assert_allclose(moved - ras, [-1.0, -2.0, 3.0], atol=1e-5)
            # 1D streamlines trace this field as velocity: (1, 2, 3) mm LPS per
            # 0.03 s is (-1, -2, 3) / 30 m/s in RAS.
            probe = vtk.vtkProbeFilter()
            sample = vtk.vtkPolyData()
            sample_points = vtk.vtkPoints()
            sample_points.InsertNextPoint(*ras)
            sample.SetPoints(sample_points)
            probe.SetInputData(sample)
            probe.SetSourceData(velocity_image(proxy.GetTransformToParent(), 0.03))
            probe.Update()
            np.testing.assert_allclose(
                probe.GetOutput().GetPointData().GetArray("velocity_m_s").GetTuple3(0),
                np.array([-1.0, -2.0, 3.0]) / 30.0, atol=1e-7,
            )
            rows = dict(logic.summary_rows(result))
            self.assertEqual(rows["outlet_flow_shares bct"], "0.2")
            self.assertEqual(rows["branches"], "BCT")
            self._check_streamlines(logic.streamlines)
        finally:
            if logic.streamlines is not None:
                logic.streamlines.cleanup()
            for node in created:
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)

    def _check_streamlines(self, streamlines: FlowStreamlines) -> None:
        import numpy as np
        from vtk.util import numpy_support

        roi = streamlines.roi
        # Inlet center LPS (5, 5, 0) is RAS (-5, -5, 0); the flow runs +z.
        np.testing.assert_allclose(roi.GetCenterWorld(), [-5.0, -5.0, SEED_OFFSET_MM])
        radius = [0.0, 0.0, 0.0]
        roi.GetRadiusXYZ(radius)
        np.testing.assert_allclose(radius, [2.0, 2.0, SEED_HALF_DEPTH_MM])

        def traced(**settings: float) -> Any:
            streamlines.configure(**settings)
            streamlines.update()
            mesh = streamlines.output.GetPolyData()
            return numpy_support.vtk_to_numpy(mesh.GetPoints().GetData())

        points = traced(spacing_mm=1.5, length_mm=500.0, tube_radius_mm=0.0)
        # 3 x 3 seeds across the region, one layer along the flow.
        self.assertEqual(streamlines.seed_count, 9)
        self.assertEqual(streamlines.line_count, 9)
        np.testing.assert_allclose(points[:, :2].min(axis=0), [-6.5, -6.5], atol=1e-6)
        np.testing.assert_allclose(points[:, :2].max(axis=0), [-3.5, -3.5], atol=1e-6)
        self.assertAlmostEqual(points[:, 2].min(), SEED_OFFSET_MM, places=5)
        self.assertGreater(points[:, 2].max(), 19.0)  # to the far face
        speed = streamlines.output.GetPolyData().GetPointData().GetArray("speed_m_s")
        self.assertAlmostEqual(speed.GetRange()[1], 0.5, places=5)
        # The maximum length bounds each line.
        points = traced(length_mm=5.0)
        self.assertLess(points[:, 2].max(), SEED_OFFSET_MM + 5.0 + 1e-3)
        # Moving the region moves the seeds.
        matrix = slicer.util.arrayFromVTKMatrix(roi.GetObjectToNodeMatrix())
        matrix[:3, 3] += [1.0, 1.0, 4.0]
        roi.SetAndObserveObjectToNodeMatrix(slicer.util.vtkMatrixFromArray(matrix))
        points = traced()
        self.assertAlmostEqual(points[:, 2].min(), SEED_OFFSET_MM + 4.0, places=5)
        np.testing.assert_allclose(points[:, :2].min(axis=0), [-5.5, -5.5], atol=1e-6)
        # Tubes enclose the lines.
        self.assertGreater(len(traced(tube_radius_mm=0.3)), len(points))
