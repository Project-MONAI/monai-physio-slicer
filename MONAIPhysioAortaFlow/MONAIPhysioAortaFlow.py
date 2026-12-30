# SPDX-License-Identifier: Apache-2.0
"""Scripted 3D Slicer module simulating aortic blood flow driven by the
simulated heart of one chest CT (MONAI-Physio tutorials 0 and 19-21)."""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import ctk
import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

# The shared MONAIPhysioLib ships with MONAIPhysioUSDViewer. Installed modules
# share one directory; from a source checkout add the sibling module directory.
_SIBLING = Path(__file__).resolve().parent.parent / "MONAIPhysioUSDViewer"
if _SIBLING.is_dir() and str(_SIBLING) not in sys.path:
    sys.path.append(str(_SIBLING))

from MONAIPhysioLib.fields import (  # noqa: E402
    DRAWN_FROM,
    FRAME_INTERVAL,
    QUANTITY,
    REDRAW,
    SAMPLED_FROM,
    displacement_transform,
)
from MONAIPhysioLib.helper import MONAIPhysioHelper  # noqa: E402
from MONAIPhysioLib.runtime import (  # noqa: E402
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
# The flow models (aorta_flow_worker.MODELS): label with the time and peak GPU
# memory of a complete Apply on the sample CT (NVIDIA RTX PRO 6000 Blackwell),
# and whether cuDSS is needed. The heart step sets the peak of 1D and 3D.
MODELS = (
    ("1d", "1D rigid wall (about 10 minutes, 13 GB GPU memory)", False),
    ("3d", "3D rigid wall (about 12 minutes, 13 GB GPU memory)", True),
    ("fsi", "3D fluid-structure interaction (about 1 hour, 27 GB GPU memory)", True),
)
MODEL_TOOLTIPS = {
    "1d": "Section-averaged flow along the centerline.",
    "3d": "Navier-Stokes flow in the lumen. Needs NVIDIA cuDSS, which setup installs.",
    "fsi": (
        "Navier-Stokes flow in a lumen with an elastic wall. Needs NVIDIA cuDSS, "
        "which setup installs."
    ),
}
RUNTIME_NOTE = (
    " Time and memory are those of a first Apply on the sample CT with an NVIDIA "
    "RTX PRO 6000 GPU; other CTs and GPUs differ, and reused steps save time."
)
# The example patient of Tutorials 19-21 (aorta_flow_worker defaults).
DEFAULT_HEART_RATE = 60.0
DEFAULT_SYSTOLIC = 112.0
DEFAULT_DIASTOLIC = 78.0
DEFAULT_FRAMES = 10
MAX_FRAMES = 50
# LPS to RAS: x and y change sign.
LPS_TO_RAS = (-1.0, -1.0, 1.0)
# The streamline seed ball placed when results load: its radius is this
# fraction of the root inlet's equivalent radius, and its near surface lies
# this far inside the inlet, along the flow.
SEED_OFFSET_MM = 3.0
SEED_RADIUS_FRACTION = 0.5
# Streamline controls: seed spacing within the ball, the longest a line is
# traced, and the radius of the tube drawn around it (0 draws lines). A 3 mm
# spacing seeds about 60 lines in the sample CT's 7.4 mm ball, which retrace
# fast enough for smooth playback; 1.5 mm seeds about 480.
DEFAULT_SEED_SPACING_MM = 3.0
DEFAULT_STREAMLINE_LENGTH_MM = 500.0
DEFAULT_TUBE_RADIUS_MM = 0.3
MAX_SEEDS = 2000
# The speed range (m/s) shared by the streamlines, the lumen, the arrows and
# the contours: the speed colors span it, arrows are drawn only within it
# and contours divide it evenly. Its minimum must stay above zero, or the
# still grid points outside the lumen draw as arrows of zero length (lines).
# The default maximum is about the peak systolic speed of a healthy aorta;
# loading results sets it to their peak speed, so the colors span their
# speeds.
LOWEST_SPEED = 0.01
DEFAULT_SPEED_MIN = 0.05
DEFAULT_SPEED_MAX = 1.0
# The speed colors, (position in the range, RGB): a scale of many hues, so
# that speeds a tenth of the range apart differ in hue: dark blue (slow),
# blue, cyan, green, yellow, orange, red, dark red (fast). Along a
# streamline at peak systole the speed varies over about a third of the
# peak, which a heat scale (or Slicer's Plasma or Inferno) shows as nearly
# one color.
SPEED_SCALE = (
    (0.0, (0.0, 0.0, 0.55)),
    (0.14, (0.0, 0.3, 1.0)),
    (0.29, (0.0, 0.8, 1.0)),
    (0.43, (0.1, 0.85, 0.3)),
    (0.57, (0.9, 0.95, 0.1)),
    (0.71, (1.0, 0.55, 0.0)),
    (0.86, (0.9, 0.1, 0.0)),
    (1.0, (0.5, 0.0, 0.0)),
)
# The streamlines' colors over the same speed range, (position, RGB): black
# (slow), red, yellow, white (fast), unlike the arrows' scale above so the
# two can be told apart where they overlap.
STREAMLINE_SCALE = (
    (0.0, (0.0, 0.0, 0.0)),
    (1.0 / 3.0, (1.0, 0.0, 0.0)),
    (2.0 / 3.0, (1.0, 1.0, 0.0)),
    (1.0, (1.0, 1.0, 1.0)),
)
# The heart's colors, by how far its surface has moved from the reference
# heart (DeformationMagnitude, mm), over the range of all the shown stages:
# Slicer's CoolTint3 table, white (still) to magenta, a hue the speed scale
# does not use.
HEART_MOTION_COLORS = "vtkMRMLColorTableNodeCoolTint3"
HEART_MOTION = "DeformationMagnitude"
# Defaults of the 'Aorta velocity' arrows (the Transforms module's glyphs):
# spacing between arrows, length as a percentage of the displacement in one
# frame interval, and arrow diameter. Thicker arrows reach through the wall
# and hide the contours.
DEFAULT_ARROW_SPACING_MM = 4.0
DEFAULT_ARROW_SCALE_PERCENT = 100.0
DEFAULT_ARROW_DIAMETER_MM = 1.5
# Defaults of the 'Aorta velocity' contours (the Transforms module's
# contours): how many evenly spaced speeds within the speed range are
# outlined, the grid resolution and the opacity. Low speeds give a surface
# just inside the wall, hiding the faster core.
DEFAULT_CONTOUR_COUNT = 3
MAX_CONTOURS = 10
DEFAULT_CONTOUR_RESOLUTION_MM = 2.0
DEFAULT_CONTOUR_OPACITY = 0.5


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
            "patient's blood pressure. With 'Reuse completed steps stored in "
            "output folder', a step whose inputs are unchanged is not repeated.\n\n"
            "Results load as one sequence, 'Aortic flow', that plays the last "
            "simulated beat in real time: the heart surfaces at each moment of "
            "the beat, the lumen colored by speed (3D) or a tube along the "
            "centerline colored by section-mean velocity (1D), and the velocity "
            "as a transform sequence ('Aorta velocity'): the distance blood "
            "moves in one frame interval. For 1D it is the section-mean velocity "
            "along the centerline, in the trunk only.\n\n"
            "In the Visualization section, Speed range sets the speeds that the "
            "colors of the streamlines (black, red, yellow, white), lumen, arrows and "
            "contours (dark blue to dark red) span; arrows are drawn only "
            "within it, streamlines are cut to it and the contours divide it "
            "evenly. The "
            "Streamlines, Arrows and Contours panels show or hide each view "
            "of the flow and set its basic options. Instantaneous streamlines "
            "of the shown frame are traced from the seeds filling a ball "
            "around the 'Streamline seeds' point, placed just inside the "
            "aortic root; drag the point to move the ball and set its radius "
            "in the panel. Arrows and contours are the Transforms module's "
            "glyph and contour displays of 'Aorta velocity'. The Transforms "
            "module offers the remaining options of the arrows.\n\n"
            "These are the tutorials' educational models: rigid or simple elastic "
            "walls, Newtonian blood, assumed outlet parameters calibrated to the "
            "input pressures; mesh and time-step convergence of the 3D models is "
            "not established. They are not for clinical use.\n\n"
            "Requirements: a CUDA GPU supported by the installed PyTorch with 16 GB "
            "or more of memory (32 GB for the fluid-structure "
            "interaction model), and about 40 GB of free system memory. 'Set up "
            "MONAI-Physio for Flow Simulation' installs MONAI-Physio, "
            "scikit-image, netgen-mesher (LGPL-2.1, bundles OpenCASCADE) and "
            "NVIDIA cuDSS, after asking.\n\n"
            "Downloads: the pretrained heart-motion network (into "
            "~/.monai_physio/network_weights), the TotalSegmentator models (into "
            "~/.totalsegmentator) and NV-Segment-CTMR (about 870 MB) when used, "
            "each after asking. 'Download sample' fetches an 89 MB chest CT. "
            "Nothing else is downloaded or sent."
        )
        parent.acknowledgementText = "Built on MONAI-Physio and 3D Slicer."


def clip_to_speeds(lines: Any, low: float, high: float) -> Any:
    """The parts of lines (polydata with point scalars speed_m_s) whose speed
    lies within [low, high] m/s; a line is cut where its speed crosses either
    bound (the cut point's speed interpolated)."""
    import vtk

    output = lines
    for value, inside_out in ((low, False), (high, True)):
        clip = vtk.vtkClipPolyData()
        clip.SetInputData(output)
        clip.SetInputArrayToProcess(
            0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "speed_m_s"
        )
        clip.SetValue(value)
        clip.SetInsideOut(inside_out)
        clip.Update()
        output = clip.GetOutput()
    return output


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
    """Streamlines of the shown flow frame, traced from a movable seed ball.

    Seeds fill a ball of radius_mm around center's one control point (a
    markups point list), on a regular grid along axes (RAS columns; the RAS
    axes when None) that always includes the center; each line is traced
    forward through the shown frame's velocity: the lumen mesh's velocity_m_s
    (3D and FSI) or the section-mean velocity field (1D). These are
    instantaneous streamlines, not pathlines. Moving the center, showing
    another frame or changing a setting traces again. ball, a model node,
    when given, shows the ball.
    """

    def __init__(
        self, center: Any, output: Any, lumen: Any = None, field: Any = None,
        frame_interval_s: float = 0.03, radius_mm: float = 2.0, axes: Any = None,
        ball: Any = None,
    ) -> None:
        import numpy as np
        import vtk

        if (lumen is None) == (field is None):
            raise ValueError("Give either the lumen or the velocity field proxy")
        self.center, self.output, self.lumen, self.field = center, output, lumen, field
        self.ball = ball
        self.frame_interval_s = frame_interval_s
        self.radius_mm = float(radius_mm)
        self.axes = np.eye(3) if axes is None else np.array(axes, dtype=np.float64)
        self.axes /= np.linalg.norm(self.axes, axis=0)
        self.spacing_mm = DEFAULT_SEED_SPACING_MM
        self.length_mm = DEFAULT_STREAMLINE_LENGTH_MM
        self.tube_radius_mm = DEFAULT_TUBE_RADIUS_MM
        self.seed_count = 0
        self.line_count = 0
        self.visible = True
        self.on_traced: Optional[Any] = None
        # The speed range (m/s) drawn; the parts of lines outside it are
        # hidden. None draws whole lines.
        self.speed_range: Optional[tuple[float, float]] = None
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
        events = [(center, slicer.vtkMRMLMarkupsNode.PointModifiedEvent),
                  (center, vtk.vtkCommand.ModifiedEvent)]
        # Showing another frame replaces the proxy's mesh or transform, which
        # sends only these events, not ModifiedEvent.
        if lumen is not None:
            events.append((lumen, slicer.vtkMRMLModelNode.MeshModifiedEvent))
        else:
            events.append((field, slicer.vtkMRMLTransformNode.TransformModifiedEvent))
        for node, event in events:
            self._observations.append((node, node.AddObserver(event, self._schedule)))
        self._observations.append((output, output.AddObserver(REDRAW, self.update)))

    def configure(
        self, spacing_mm: Optional[float] = None, length_mm: Optional[float] = None,
        tube_radius_mm: Optional[float] = None, radius_mm: Optional[float] = None,
    ) -> None:
        """Change the seed spacing, the maximum length, the tube radius or the
        seed ball's radius."""
        if radius_mm is not None:
            self.radius_mm = float(radius_mm)
        if spacing_mm is not None:
            self.spacing_mm = float(spacing_mm)
        if length_mm is not None:
            self.length_mm = float(length_mm)
        if tube_radius_mm is not None:
            self.tube_radius_mm = float(tube_radius_mm)
        self._schedule()

    def set_visible(self, visible: bool) -> None:
        """Show or hide the streamlines, the seed point and the ball. Hidden
        streamlines are not traced; showing them traces the shown frame."""
        self.visible = bool(visible)
        for node in (self.output, self.center, self.ball):
            if node is not None and node.GetDisplayNode() is not None:
                node.GetDisplayNode().SetVisibility(self.visible)
        if self.visible:
            self._schedule()

    def center_point(self) -> Any:
        """The ball's center (RAS), or None when its point was deleted."""
        import numpy as np

        if self.center.GetNumberOfControlPoints() < 1:
            return None
        point = [0.0, 0.0, 0.0]
        self.center.GetNthControlPointPositionWorld(0, point)
        return np.array(point)

    def seeds(self) -> Any:
        """World (RAS) seed points: the points of a grid spaced spacing_mm
        along self.axes, through the center, that lie within the ball, at
        most MAX_SEEDS (evenly thinned)."""
        import numpy as np

        center = self.center_point()
        if center is None:
            return np.zeros((0, 3))
        steps = np.arange(-int(np.floor(self.radius_mm / self.spacing_mm + 1e-9)),
                          int(np.floor(self.radius_mm / self.spacing_mm + 1e-9)) + 1)
        local = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1)
        local = local.reshape(-1, 3) * self.spacing_mm
        local = local[np.linalg.norm(local, axis=1) <= self.radius_mm + 1e-9]
        if len(local) > MAX_SEEDS:
            local = local[np.linspace(0, len(local) - 1, MAX_SEEDS).astype(int)]
        return local @ self.axes.T + center

    def _show_ball(self) -> None:
        import vtk

        center = self.center_point()
        if self.ball is None or center is None:
            return
        sphere = vtk.vtkSphereSource()
        sphere.SetCenter(*center)
        sphere.SetRadius(self.radius_mm)
        sphere.SetThetaResolution(32)
        sphere.SetPhiResolution(16)
        sphere.Update()
        self.ball.SetAndObservePolyData(sphere.GetOutput())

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
            qt.QTimer.singleShot(0, self._update_if_pending)

    def _update_if_pending(self) -> None:
        if self._pending:
            self.update()

    def update(self, *args: Any) -> None:
        """Trace the streamlines of the shown frame now."""
        import numpy as np
        import vtk
        from vtk.util import numpy_support

        self._pending = False
        if not self._observations or not self.visible:
            return
        self._show_ball()
        dataset = self._dataset()
        seeds = self.seeds()
        self.seed_count = len(seeds)
        lines = vtk.vtkPolyData()
        if dataset is not None and dataset.GetNumberOfPoints() and len(seeds):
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
        if self.speed_range is not None and velocity is not None and self.line_count:
            lines = clip_to_speeds(lines, *self.speed_range)
        if self.tube_radius_mm > 0 and lines.GetNumberOfLines():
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
        """Stop following the seed point, the frame and the settings."""
        for node, tag in self._observations:
            node.RemoveObserver(tag)
        self._observations = []


class MONAIPhysioAortaFlowLogic(ScriptedLoadableModuleLogic):
    """Worker command line and loading of the results into the scene."""

    def __init__(self) -> None:
        super().__init__()
        # The streamlines traced from the seed ball of the loaded results.
        self.streamlines: Optional[FlowStreamlines] = None
        # The 'Aorta velocity' display nodes of the loaded results: arrows
        # (the one the Transforms module edits) and contours.
        self.arrows: Any = None
        self.contours: Any = None
        self.frame_interval_s = 0.03
        # The speed range (m/s) shared by the views of the flow, the model
        # displays colored by speed, and the color node of the arrows and
        # contours that matches their colors.
        self.speed_range = (DEFAULT_SPEED_MIN, DEFAULT_SPEED_MAX)
        self.speed_displays: list[Any] = []
        self.speed_colors: Any = None
        # The 'Aorta speed scale' color table (SPEED_SCALE) of the loaded
        # results, and the streamlines' 'Aorta streamline scale'
        # (STREAMLINE_SCALE).
        self.speed_table: Any = None
        self.streamline_table: Any = None
        # The fastest speed in any frame of the loaded results (m/s): the
        # lumen's speed (3D, FSI) or the centerline's |velocity| (1D). The
        # simulation's own peak in the same frames (summary peak_speed_m_s;
        # None without it) can be higher: it is taken at every node of the
        # quadratic elements, the shown lumen only at their corner nodes.
        self.peak_speed = 0.0
        self.simulated_peak_speed: Optional[float] = None
        # The contour speeds (m/s) last set by style_contours.
        self.contour_speeds: list[float] = []
        # Notes on the loaded results for the user.
        self.messages: list[str] = []
        # The CT's axes (RAS columns) that the seed grid follows; None for
        # the RAS axes.
        self.image_directions: Any = None

    @staticmethod
    def weights_directory() -> Path:
        """Where the pretrained networks are kept (as MONAI-Physio Simulation)."""
        return Path.home() / ".monai_physio" / "network_weights"

    @staticmethod
    def worker_path() -> Path:
        worker = (
            Path(__file__).resolve().parent.parent / "MONAIPhysioUSDViewer"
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
    def seed_ball(inlet: dict[str, Any]) -> tuple[list[float], float]:
        """The default seed ball's center (RAS) and radius (mm).

        inlet is the worker's root inlet (LPS): its center, outward normal and
        equivalent radius. The radius is SEED_RADIUS_FRACTION of the inlet's,
        and the ball's near surface lies SEED_OFFSET_MM inside the inlet,
        along the flow.
        """
        import numpy as np

        flip = np.asarray(LPS_TO_RAS)
        flow = -flip * np.asarray(inlet["normal"], dtype=np.float64)
        flow /= np.linalg.norm(flow)
        radius = SEED_RADIUS_FRACTION * float(inlet["radius_mm"])
        center = flip * np.asarray(inlet["center_mm"]) + (SEED_OFFSET_MM + radius) * flow
        return [float(v) for v in center], radius

    def place_seed_ball(self, streamlines: FlowStreamlines, inlet: dict[str, Any]) -> None:
        """Move the seed ball of streamlines back to its default for inlet."""
        center, radius = self.seed_ball(inlet)
        streamlines.center.SetNthControlPointPositionWorld(0, *center)
        streamlines.configure(radius_mm=radius)

    @staticmethod
    def _seed_center(center: list[float]) -> Any:
        """The 'Streamline seeds' point list: one point, dragged but not
        deleted or added to."""
        node = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLMarkupsFiducialNode", "Streamline seeds"
        )
        node.AddControlPoint(center, "Seeds")
        node.SetFixedNumberOfControlPoints(True)
        node.CreateDefaultDisplayNodes()
        return node

    @staticmethod
    def _seed_ball_model() -> Any:
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", "Streamline seed ball")
        node.CreateDefaultDisplayNodes()
        display = node.GetDisplayNode()
        display.SetColor(1.0, 1.0, 0.4)
        display.SetOpacity(0.2)
        display.SetVisibility2D(True)  # its outline in the slice views
        return node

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
    def _color_by(proxy: Any, scalar: str, low: float, high: float, colors: str) -> Any:
        """Color proxy's display by scalar with the color node of ID colors
        over [low, high]; returns the display (None without one)."""
        display = proxy.GetDisplayNode() if proxy is not None else None
        if display is None:
            return None
        display.SetActiveScalarName(scalar)
        display.SetAndObserveColorNodeID(colors)
        display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
        display.SetScalarRange(low, high if high > low else low + 1.0)
        display.SetScalarVisibility(True)
        return display

    def _color_by_speed(self, proxy: Any, table: Any = None) -> None:
        """Color proxy by speed_m_s over the shared speed range with the
        color table node table (default the speed table)."""
        table = table if table is not None else self.speed_table
        display = self._color_by(proxy, "speed_m_s", *self.speed_range, table.GetID())
        if display is not None:
            self.speed_displays.append(display)

    @staticmethod
    def speed_scale_colors(
        count: int = 256, scale: tuple = SPEED_SCALE,
    ) -> list[tuple[float, float, float]]:
        """count colors running through scale's (position, RGB) stops,
        linearly between them."""
        import numpy as np

        positions = [p for p, _ in scale]
        colors = np.array([c for _, c in scale])
        x = np.linspace(0.0, 1.0, count)
        return [tuple(float(np.interp(v, positions, colors[:, k])) for k in range(3))
                for v in x]

    def _speed_table(
        self, name: str = "Aorta speed scale", scale: tuple = SPEED_SCALE,
    ) -> Any:
        """A color table of scale's colors: by default 'Aorta speed scale',
        that of the lumen and the source of the arrows' and contours'
        colors."""
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", name)
        node.SetTypeToUser()
        colors = self.speed_scale_colors(scale=scale)
        node.SetNumberOfColors(len(colors))
        for index, rgb in enumerate(colors):
            node.SetColor(index, f"{index}", *rgb, 1.0)
        return node

    def _speed_color_node(self) -> Any:
        """A procedural color node of the arrows and contours. Its colors are
        set by set_speed_range so that a displacement in one frame interval
        (mm) has the speed colors' color of its speed."""
        node = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLProceduralColorNode", "Aorta speed colors"
        )
        node.SetHideFromEditors(True)
        return node

    def set_speed_range(self, low_m_s: float, high_m_s: float) -> None:
        """Set the speed range (m/s) of the loaded results' views of the flow:
        the speed colors of the streamlines, the lumen, the arrows and the
        contours span it, arrows are drawn only within it and the contours
        divide it evenly. A minimum below LOWEST_SPEED is raised to it. Raises
        ValueError, changing nothing, unless the maximum exceeds the minimum."""
        low = max(float(low_m_s), LOWEST_SPEED)
        high = float(high_m_s)
        if not high > low:
            raise ValueError("The maximum speed must exceed the minimum")
        self.speed_range = (low, high)
        if self.streamlines is not None:
            self.streamlines.speed_range = self.speed_range
            self.streamlines._schedule()
        for display in self.speed_displays:
            display.SetScalarRange(low, high)
        to_mm = self.frame_interval_s * 1e3
        if self.speed_colors is not None:
            # Each color of the speed colors' table at the middle of the
            # speeds it covers in the models' displays, in mm.
            table = self.speed_table.GetLookupTable()
            count = table.GetNumberOfTableValues()
            function = self.speed_colors.GetColorTransferFunction()
            function.RemoveAllPoints()
            for index in range(count):
                speed = low + (high - low) * (index + 0.5) / count
                function.AddRGBPoint(speed * to_mm, *table.GetTableValue(index)[:3])
            function.ClampingOn()
            self.speed_colors.Modified()
        if self.arrows is not None:
            self.arrows.SetGlyphDisplayRangeMinMm(low * to_mm)
            self.arrows.SetGlyphDisplayRangeMaxMm(high * to_mm)
            self._keep_speed_colors(self.arrows)
        if self.contours is not None:
            self._keep_speed_colors(self.contours)
            if self.contour_speeds:
                self._set_contour_levels(len(self.contour_speeds))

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

    @staticmethod
    def convergence_note(convergence: Optional[dict[str, Any]]) -> Optional[str]:
        """What the user should know about time steps that did not converge
        (the worker's convergence record): how many, by how much, and whether
        any is in the heartbeat shown. None when all converged."""
        if not convergence:
            return None
        parts, shown = [], 0
        flow = convergence["flow"]
        wall = convergence.get("wall", {"steps": 0, "shown": 0})
        if flow["steps"]:
            parts.append(f"the blood flow solve in {flow['steps']}")
            shown += flow["shown"]
        if wall["steps"]:
            parts.append(
                f"the coupling of blood and wall in {wall['steps']} (their positions "
                f"differ by up to {convergence['wall_mismatch_um']:.2g} micrometers)"
            )
            shown += wall["shown"]
        if not parts:
            return None
        return (
            f"Of {convergence['steps']} time steps, "
            + " and ".join(parts)
            + " did not reach the solver's tolerance. "
            + (
                f"In the heartbeat shown: {shown}, where the flow may be less "
                "accurate."
                if shown else
                "None is in the heartbeat shown; they are in the earlier "
                "heartbeats, which let the flow settle."
            )
        )

    @staticmethod
    def flow_start_s(flow: dict[str, Any]) -> Optional[float]:
        """Time (s) of the first flow frame on the heartbeat's time axis,
        whose zero is heart stage 0: the frame's simulated time plus the
        time at which the simulation started on that axis (inflow_start_s;
        the flow workflows start in the middle of the heart's filling).

        None when either time is not available."""
        if "inflow_start_s" not in flow or "start_s" not in flow:
            return None
        return float(flow["inflow_start_s"]) + float(flow["start_s"])

    @staticmethod
    def heart_stage_indices(
        stages: list[float], times_s: list[float], start_s: float, beat_s: float,
    ) -> list[int]:
        """For each flow frame, the heart stage nearest its phase of the
        heartbeat, ((start_s + t) / beat_s) mod 1. Stages are fractions of the
        heartbeat; start_s is the first frame's time on the heartbeat's time
        axis, whose zero is heart stage 0 (flow_start_s)."""
        import numpy as np

        stage = np.asarray(stages, dtype=np.float64)
        phase = np.mod((start_s + np.asarray(times_s, dtype=np.float64)) / beat_s, 1.0)
        distance = np.abs(phase[:, None] - stage[None, :])
        distance = np.minimum(distance, 1.0 - distance)
        return [int(i) for i in distance.argmin(axis=1)]

    def load_results(
        self, result: dict[str, Any],
        heart_color: tuple[float, float, float] = HEART_COLOR, play: bool = False,
        image_directions: Any = None,
    ) -> list[Any]:
        """Load the results as one "Aortic flow" sequence over the last
        simulated beat, with the aorta labels and the summary.

        Each frame shows the heart surfaces at that moment of the heartbeat
        (the nearest computed heart stage), the lumen (moving for FSI) colored
        by speed, and the velocity as arrows and contours, all in the speed
        colors over self.speed_range. When the result has the root inlet, a
        "Streamline seeds" point and its ball are placed just inside it and
        self.streamlines traces "Aorta streamlines from seeds" from the ball,
        following the point and the shown frame; the seed grid follows
        image_directions, the CT's axes as RAS columns (the RAS axes when
        None). With play, the sequence starts playing in real time.
        self.messages holds notes for the user.

        Returns the created nodes so a rerun can replace them.
        """
        scene = slicer.mrmlScene
        created: list[Any] = []
        self.messages = []
        self.image_directions = image_directions
        if self.streamlines is not None:
            self.streamlines.cleanup()
            self.streamlines = None
        self.arrows = self.contours = self.speed_colors = None
        self.speed_table = self._speed_table()
        self.streamline_table = self._speed_table("Aorta streamline scale", STREAMLINE_SCALE)
        created += [self.speed_table, self.streamline_table]
        self.speed_displays = []
        self.contour_speeds = []
        simulated = result.get("summary", {}).get("peak_speed_m_s")
        self.simulated_peak_speed = float(simulated) if simulated is not None else None
        note = self.convergence_note(result.get("convergence"))
        if note:
            self.messages.append(note)

        heart, flow = result["heart"], result["flow"]
        times = [f"{t:.3f}" for t in flow["times_s"]]
        browser = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Aortic flow")
        created.append(browser)
        start_s = self.flow_start_s(flow)
        if start_s is None:
            start_s = 0.0
            self.messages.append(
                "These results do not record when the shown beat starts, so the "
                "heart is shown from its first stage; run the flow again to "
                "match the heart to the flow."
            )
        # The heart's playback rate shows one beat per heartbeat.
        beat_s = len(heart["stages"]) / float(heart["frames_per_second"])
        stages = self.heart_stage_indices(heart["stages"], flow["times_s"], start_s, beat_s)
        motion = [float("inf"), float("-inf")]
        surfaces, proxy = self._sequence(
            browser, "Heart surfaces", "time", "s", times,
            self._models([heart["surfaces"][i] for i in stages], HEART_MOTION, motion),
        )
        if proxy is not None and proxy.GetDisplayNode() is not None:
            # heart_color shows when the surfaces carry no motion.
            proxy.GetDisplayNode().SetColor(*heart_color)
            if motion[1] > float("-inf"):
                self._color_by(proxy, HEART_MOTION, 0.0, motion[1], HEART_MOTION_COLORS)
            else:
                proxy.GetDisplayNode().SetScalarVisibility(False)
        created += [surfaces, proxy]

        region = lumen_proxy = line_proxy = None
        if "lumen" in flow:
            speeds = [float("inf"), float("-inf")]
            lumen, region = self._sequence(
                browser, "Aorta lumen", "time", "s", times,
                self._models(flow["lumen"], "speed_m_s", speeds),
            )
            self._color_by_speed(region)
            if region is not None and region.GetDisplayNode() is not None:
                region.GetDisplayNode().SetOpacity(0.3)
            lines, line_proxy = self._sequence(
                browser, "Aorta streamlines", "time", "s", times,
                self._models(flow["streamlines"], None, [0, 0]),
            )
            self._color_by_speed(line_proxy, self.streamline_table)
            created += [lumen, region, lines, line_proxy]
            lumen_proxy, self.peak_speed = region, speeds[1]
        else:
            velocities = [float("inf"), float("-inf")]
            line, line_proxy = self._sequence(
                browser, "Aorta centerline", "time", "s", times,
                self._models(flow["centerline"], "velocity_m_s", velocities),
            )
            self._color_by(line_proxy, "velocity_m_s", *velocities, self.speed_table.GetID())
            self.peak_speed = max(abs(v) for v in velocities)
            region = slicer.util.loadModel(flow["lumen_surface"])
            region.SetName("Aorta lumen surface")
            if region.GetDisplayNode() is not None:
                region.GetDisplayNode().SetOpacity(0.3)
            created += [line, line_proxy, region]

        def transforms() -> Any:
            for path in flow["velocity"]:
                node = scene.AddNewNodeByClass("vtkMRMLGridTransformNode")
                node.SetAndObserveTransformToParent(displacement_transform(path))
                # Each frame, since the shown node takes over what its frame has.
                node.SetAttribute(QUANTITY, "velocity")
                node.SetAttribute(FRAME_INTERVAL, repr(self.frame_interval_s))
                yield node

        self.frame_interval_s = float(flow["frame_interval_s"])
        field, field_proxy = self._sequence(
            browser, "Aorta velocity", "time", "s", times, transforms(),
        )
        created += [field, field_proxy]
        if field_proxy is not None:
            if lumen_proxy is not None:
                field_proxy.SetNodeReferenceID(SAMPLED_FROM, lumen_proxy.GetID())
                line_proxy.SetNodeReferenceID(DRAWN_FROM, field_proxy.GetID())
            field_proxy.CreateDefaultDisplayNodes()
            arrows = field_proxy.GetDisplayNode()
            arrows.SetName("Aorta velocity arrows")
            arrows.SetVisualizationMode(slicer.vtkMRMLTransformDisplayNode.VIS_MODE_GLYPH)
            arrows.SetGlyphType(slicer.vtkMRMLTransformDisplayNode.GLYPH_TYPE_ARROW)
            # A second display node of the same transform draws the contours,
            # so arrows and contours can be shown together.
            contours = scene.AddNewNodeByClass(
                "vtkMRMLTransformDisplayNode", "Aorta velocity contours"
            )
            contours.SetVisualizationMode(slicer.vtkMRMLTransformDisplayNode.VIS_MODE_CONTOUR)
            field_proxy.AddAndObserveDisplayNodeID(contours.GetID())
            self.speed_colors = self._speed_color_node()
            for display in (arrows, contours):
                if region is not None:
                    display.SetAndObserveRegionNode(region)
                display.SetAndObserveColorNodeID(self.speed_colors.GetID())
                display.SetVisibility3D(True)
            created += [arrows, contours, self.speed_colors]
            self.arrows, self.contours = arrows, contours
            self.style_arrows()
            self.style_contours()
            self.set_speed_range(*self.speed_range)
        browser.SetPlaybackRateFps(1.0 / float(flow["frame_interval_s"]))
        browser.SetPlaybackLooped(True)

        if "inlet" in flow and field_proxy is not None:
            center, radius = self.seed_ball(flow["inlet"])
            point, ball = self._seed_center(center), self._seed_ball_model()
            output = scene.AddNewNodeByClass("vtkMRMLModelNode", "Aorta streamlines from seeds")
            output.CreateDefaultDisplayNodes()
            self._color_by_speed(output, self.streamline_table)
            for drawn in (ball, output):
                drawn.SetNodeReferenceID(DRAWN_FROM, field_proxy.GetID())
            created += [point, ball, output]
            self.streamlines = FlowStreamlines(
                point, output, lumen=lumen_proxy,
                field=None if lumen_proxy is not None else field_proxy,
                frame_interval_s=float(flow["frame_interval_s"]), radius_mm=radius,
                axes=image_directions, ball=ball,
            )
            self.streamlines.speed_range = self.speed_range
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
            self._show_in_slices(flow.get("inlet"))
            toolbar = slicer.modules.sequences.toolBar()
            if toolbar is not None:
                toolbar.setActiveBrowserNode(browser)
        if play:
            browser.SetPlaybackActive(True)
        return created

    @staticmethod
    def _show_in_slices(inlet: Optional[dict[str, Any]]) -> None:
        """Outline the labels, so arrows and contours drawn in the slice views
        stay visible, and center the slice views on the aortic root, so they
        cut the aorta. Axial slices cut the flow across, so its in-plane arrows
        are short there; sagittal and coronal slices show it lengthwise."""
        layout = slicer.app.layoutManager()
        for name in layout.sliceViewNames():
            node = layout.sliceWidget(name).mrmlSliceNode()
            node.SetUseLabelOutline(True)
            if inlet is not None:
                center = [s * v for s, v in zip(LPS_TO_RAS, inlet["center_mm"])]
                node.JumpSliceByCentering(*center)

    def style_arrows(
        self, visible: bool = True, spacing_mm: float = DEFAULT_ARROW_SPACING_MM,
        scale_percent: float = DEFAULT_ARROW_SCALE_PERCENT,
        diameter_mm: float = DEFAULT_ARROW_DIAMETER_MM, slice_views: bool = False,
    ) -> None:
        """Show or hide the 'Aorta velocity' arrows and set their spacing,
        length (percent of the displacement in one frame interval) and
        diameter, in the 3D views and optionally the slice views. Only arrows
        within the speed range are drawn (set_speed_range)."""
        if self.arrows is None:
            return
        self.arrows.SetGlyphSpacingMm(float(spacing_mm))
        self.arrows.SetGlyphScalePercent(float(scale_percent))
        self.arrows.SetGlyphDiameterMm(float(diameter_mm))
        self.arrows.SetVisibility2D(bool(slice_views))
        self.arrows.SetVisibility(bool(visible))
        self._keep_speed_colors(self.arrows)

    def _keep_speed_colors(self, display: Any) -> None:
        """Showing a transform display in Slicer can give it Slicer's default
        'Displacement to color' colors; give it back the speed colors."""
        if self.speed_colors is not None and display.GetColorNodeID() != self.speed_colors.GetID():
            display.SetAndObserveColorNodeID(self.speed_colors.GetID())

    @staticmethod
    def contour_speeds_within(low: float, high: float, count: int) -> list[float]:
        """count speeds dividing [low, high] into count + 1 equal parts."""
        if count < 1:
            raise ValueError("Outline at least one contour")
        return [low + (high - low) * i / (count + 1) for i in range(1, count + 1)]

    def _set_contour_levels(self, count: int) -> None:
        self.contour_speeds = self.contour_speeds_within(*self.speed_range, int(count))
        # Speeds become displacements in one frame interval (mm).
        to_mm = self.frame_interval_s * 1e3
        self.contours.SetContourLevelsMmFromString(
            " ".join(f"{v * to_mm:g}" for v in self.contour_speeds)
        )

    def style_contours(
        self, visible: bool = False, count: int = DEFAULT_CONTOUR_COUNT,
        resolution_mm: float = DEFAULT_CONTOUR_RESOLUTION_MM,
        opacity: float = DEFAULT_CONTOUR_OPACITY, slice_views: bool = False,
    ) -> None:
        """Show or hide the 'Aorta velocity' contours and set how many evenly
        spaced speeds within the speed range they outline (self.contour_speeds
        holds them, in m/s), their resolution and opacity, in the 3D views
        (surfaces) and optionally the slice views (lines)."""
        if self.contours is None:
            return
        self._set_contour_levels(count)
        self.contours.SetContourResolutionMm(float(resolution_mm))
        self.contours.SetContourOpacity(float(opacity))
        self.contours.SetVisibility2D(bool(slice_views))
        self.contours.SetVisibility(bool(visible))
        self._keep_speed_colors(self.contours)

    @staticmethod
    def summary_rows(result: dict[str, Any]) -> list[tuple[str, str]]:
        """(quantity, value) rows: the inflow, then the flow summary."""
        rows = [("model", str(result["model"]))]
        # The branches of the segmentation; the flow's outlets are those of
        # outlet_flow_shares (the geometry can drop a branch too small to open).
        rows.append((
            "segmented branches",
            ", ".join(result["aorta"].get("branches", [])) or "none",
        ))
        # The inflow's quantities come from the heart's LV volume curve, the
        # summary's of the same names from the simulated last beat.
        heart = [(f"heart {key}", value) for key, value in result["inflow"].items()]
        for key, value in [*heart, *result["summary"].items()]:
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
        self.usd: Optional[Path] = None  # The flow of the last run.
        self.heart_color = HEART_COLOR
        self.inlet: Optional[dict[str, Any]] = None
        self.helper.flow_setup = True
        self.helper.build_header(self.layout)
        self.helper.setup_button.toolTip = (
            "Install into Slicer's Python, after asking: MONAI-Physio with the "
            "PyTorch build chosen above, and the packages the flow simulation "
            "adds (scikit-image, netgen-mesher (LGPL-2.1, bundles OpenCASCADE) "
            "and NVIDIA cuDSS). Needs a CUDA 12 or 13 PyTorch build."
        )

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

        form = self.helper.section(self.layout, "Heart Segmentation")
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

        form = self.helper.section(self.layout, "Heart Motion Simulation")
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

        form = self.helper.section(self.layout, "Aorta Segmentation")
        self.aorta_segmenter = self._combo(
            AORTA_SEGMENTERS, self._setting("aortaSegmenter", DEFAULT_AORTA_SEGMENTER)
        )
        self.aorta_segmenter.toolTip = (
            "Segmenter of the aorta and its arch branches (brachiocephalic trunk, "
            "left common carotid and left subclavian arteries), each branch an "
            "outlet of the flow. TotalSegmentator's open 'total' task needs no "
            "license; with the TotalSegmentator heart segmenter its labels are "
            "reused instead of segmenting again. NV-Segment-CTMR is for "
            "non-commercial research use."
        )
        form.addRow("Aorta segmenter", self.aorta_segmenter)

        form = self.helper.section(self.layout, "Aorta Flow Simulation")
        self.model_buttons: dict[str, Any] = {}
        saved_model = self._setting("model", MODELS[0][0])
        for key, label, _ in MODELS:
            button = qt.QRadioButton(label)
            button.checked = key == saved_model
            button.toolTip = MODEL_TOOLTIPS[key] + RUNTIME_NOTE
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
        self.helper.build_view_button(form, lambda: self.usd)
        self.reuse = qt.QCheckBox("Reuse completed steps stored in output folder")
        self.reuse.checked = self._setting("reuse", "true") == "true"
        self.reuse.toolTip = (
            "Skip a step (heart, inflow, aorta, flow) whose inputs and outputs are "
            "unchanged since it last completed in this folder, so changing only "
            "the flow model or the pressures reruns only the flow."
        )
        form.addRow(self.reuse)

        # The display settings, each in its own panel inside this one.
        visualization = ctk.ctkCollapsibleButton()
        visualization.text = "Visualization"
        self.layout.addWidget(visualization)
        self.visualization = qt.QVBoxLayout(visualization)
        self._build_speed_controls()
        self._build_streamline_controls()
        self._build_field_controls()
        self._update_display_controls()
        self.helper.build_footer(self.layout)
        self.helper.apply_button.toolTip = (
            "Simulate the heart, the inflow, the aorta and the flow, then load "
            "the results as sequences"
        )
        self.helper.apply_button.clicked.connect(self._run)
        self.heart_segmenter.currentIndexChanged.connect(self._update_ui)
        self._update_ui()

    def _build_speed_controls(self) -> None:
        """The speed range shared by the streamlines, lumen, arrows and
        contours."""
        form = self.helper.section(self.visualization, "Speed range")
        note = qt.QLabel(
            "The colors of the lumen, arrows and contours span these "
            "speeds, from dark blue (slow) through cyan, green, yellow and "
            "orange to dark red (fast); the streamlines' colors span them "
            "from black (slow) through red and yellow to white (fast). "
            "Arrows are drawn only within them, the streamlines are cut "
            "to them and the contours divide them evenly. Loading "
            "results sets the maximum to their peak. The heart is colored "
            "separately, white to magenta by how far it has moved."
        )
        note.wordWrap = True
        form.addRow(note)
        self.speed_min = self._spin(LOWEST_SPEED, 10.0, 2, 0.01, "speedMin",
                                    DEFAULT_SPEED_MIN)
        self.speed_min.toolTip = (
            "Slower blood takes the lowest color and has no arrow, for example "
            "to hide the slow flow near the wall."
        )
        form.addRow("Minimum (m/s)", self.speed_min)
        self.speed_max = self._spin(0.02, 10.0, 2, 0.01, "speedMax", DEFAULT_SPEED_MAX)
        self.speed_max.toolTip = "Faster blood takes the highest color and has no arrow."
        peak = qt.QPushButton("Use peak")
        peak.toolTip = (
            "Set the maximum to the fastest speed shown in any frame of the "
            "loaded results."
        )
        peak.clicked.connect(self._use_peak_speed)
        row = qt.QHBoxLayout()
        row.addWidget(self.speed_max, 1)
        row.addWidget(peak)
        form.addRow("Maximum (m/s)", row)
        self.speed_status = qt.QLabel("")
        self.speed_status.wordWrap = True
        form.addRow(self.speed_status)
        for box in (self.speed_min, self.speed_max):
            box.valueChanged.connect(self._style_field)

    def _use_peak_speed(self) -> None:
        """Set the maximum to the peak speed of all frames, rounded up to
        the box's 0.01 m/s so that the peak stays within the range."""
        if self.logic.peak_speed > 0:
            self.speed_max.value = math.ceil(self.logic.peak_speed * 100.0 - 1e-9) / 100.0

    def _peak_text(self) -> str:
        """The loaded results' peak speed over all frames, and the
        simulation's own peak when it differs."""
        if self.logic.arrows is None:
            return ""
        text = f"Peak speed over all frames: {self.logic.peak_speed:.2f} m/s."
        simulated = self.logic.simulated_peak_speed
        if simulated is not None and round(simulated, 2) != round(self.logic.peak_speed, 2):
            text += (
                f" The simulation's peak in the same frames is "
                f"{simulated:.2f} m/s: it counts every node of its elements, "
                f"the shown lumen only their corner nodes."
            )
        return text

    def _build_streamline_controls(self) -> None:
        """Visibility, seed ball radius, seed spacing, length and tube radius
        of the seeded streamlines."""
        form = self.helper.section(self.visualization, "Streamlines")
        self.show_streamlines = self._check("Show streamlines", "showStreamlines", True)
        self.show_streamlines.toolTip = (
            "Show the streamlines, their seed point and ball. Hidden streamlines "
            "are not traced."
        )
        form.addRow(self.show_streamlines)
        note = qt.QLabel(
            "After a run, drag the 'Streamline seeds' point (placed just inside "
            "the aortic root) in the 3D or slice views. Streamlines are traced "
            "from the seeds filling the ball around it through the shown "
            "frame's velocity."
        )
        note.wordWrap = True
        form.addRow(note)
        self.seed_radius = self._spin(0.0, 50.0, 1, 0.5, "seedRadius", 2.0)
        self.seed_radius.toolTip = (
            "Radius of the seed ball. Each run starts with half the radius of "
            "the aortic root; 0 seeds one streamline at the point."
        )
        form.addRow("Seed radius (mm)", self.seed_radius)
        self.seed_spacing = self._spin(0.5, 20.0, 1, 0.5, "seedSpacing",
                                       DEFAULT_SEED_SPACING_MM)
        self.seed_spacing.toolTip = (
            "Distance between the seeds filling the ball; a smaller spacing "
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
        reset = qt.QPushButton("Reset seeds")
        reset.toolTip = "Put the seed ball back just inside the aortic root, at its first size"
        reset.clicked.connect(self._reset_seeds)
        self.streamline_status = qt.QLabel("No results loaded.")
        row = qt.QHBoxLayout()
        row.addWidget(reset)
        row.addWidget(self.streamline_status, 1)
        form.addRow(row)
        self.reset_seeds = reset
        self.show_streamlines.toggled.connect(self._configure_streamlines)
        for box in (self.seed_radius, self.seed_spacing, self.streamline_length,
                    self.tube_radius):
            box.valueChanged.connect(self._configure_streamlines)

    def _build_field_controls(self) -> None:
        """Arrows and contours of the 'Aorta velocity' transform: the
        Transforms module's glyph and contour displays, shown together."""
        form = self.helper.section(self.visualization, "Arrows")
        self.show_arrows = self._check("Show arrows", "showArrows", True)
        self.show_arrows.toolTip = (
            "Arrows of the 'Aorta velocity' transform inside the lumen. The "
            "Transforms module edits the same arrows ('Aorta velocity' display)."
        )
        form.addRow(self.show_arrows)
        self.arrow_spacing = self._spin(1.0, 50.0, 1, 1.0, "arrowSpacing",
                                        DEFAULT_ARROW_SPACING_MM)
        self.arrow_spacing.toolTip = "Distance between arrows; a larger spacing draws fewer."
        form.addRow("Spacing (mm)", self.arrow_spacing)
        self.arrow_scale = self._spin(1.0, 2000.0, 0, 10.0, "arrowScale",
                                      DEFAULT_ARROW_SCALE_PERCENT)
        self.arrow_scale.toolTip = (
            "Arrow length as a percentage of the distance blood moves in one "
            "frame interval: at 100%, 1 m/s draws a 30 mm arrow with the "
            "worker's 0.03 s frames."
        )
        form.addRow("Length scale (%)", self.arrow_scale)
        self.arrow_diameter = self._spin(0.1, 20.0, 1, 0.5, "arrowDiameter",
                                         DEFAULT_ARROW_DIAMETER_MM)
        self.arrow_diameter.toolTip = "Diameter of each arrow."
        form.addRow("Diameter (mm)", self.arrow_diameter)
        self.arrow_slices = self._check("Also in slice views", "arrowSlices", False)
        self.arrow_slices.toolTip = "Also draw the arrows in the slice views."
        form.addRow(self.arrow_slices)

        form = self.helper.section(self.visualization, "Contours")
        self.show_contours = self._check("Show contours", "showContours", False)
        self.show_contours.toolTip = (
            "Surfaces (3D views) or lines (slice views) where the blood moves at "
            "evenly spaced speeds within the speed range, from the 'Aorta "
            "velocity' transform."
        )
        form.addRow(self.show_contours)
        self.contour_count = qt.QSpinBox()
        self.contour_count.setRange(1, MAX_CONTOURS)
        self.contour_count.value = int(self._setting("contourCount", str(DEFAULT_CONTOUR_COUNT)))
        self.contour_count.toolTip = (
            "How many speeds to outline, dividing the speed range evenly. For "
            "1D the speed is the section-mean speed."
        )
        form.addRow("Number of contours", self.contour_count)
        self.contour_resolution = self._spin(0.5, 20.0, 1, 0.5, "contourResolution",
                                             DEFAULT_CONTOUR_RESOLUTION_MM)
        self.contour_resolution.toolTip = (
            "Grid spacing on which the contours are computed; smaller is "
            "smoother and slower. The velocity grid itself is 2 mm."
        )
        form.addRow("Resolution (mm)", self.contour_resolution)
        self.contour_opacity = self._spin(0.0, 1.0, 2, 0.1, "contourOpacity",
                                          DEFAULT_CONTOUR_OPACITY)
        self.contour_opacity.toolTip = "Opacity of the contour surfaces."
        form.addRow("Opacity", self.contour_opacity)
        self.contour_slices = self._check("Also in slice views", "contourSlices", False)
        self.contour_slices.toolTip = "Also draw the contours as lines in the slice views."
        form.addRow(self.contour_slices)
        # The speeds outlined, at the bottom of the section.
        self.contour_status = qt.QLabel("")
        self.contour_status.wordWrap = True
        form.addRow(self.contour_status)

        for check in (self.show_arrows, self.arrow_slices, self.show_contours,
                      self.contour_slices):
            check.toggled.connect(self._style_field)
        for box in (self.arrow_spacing, self.arrow_scale, self.arrow_diameter,
                    self.contour_count, self.contour_resolution, self.contour_opacity):
            box.valueChanged.connect(self._style_field)

    def _check(self, text: str, key: str, default: bool) -> Any:
        check = qt.QCheckBox(text)
        check.checked = self._setting(key, "true" if default else "false") == "true"
        return check

    def _spin(self, low: float, high: float, decimals: int, step: float,
              key: str, default: float) -> Any:
        box = qt.QDoubleSpinBox()
        box.setRange(low, high)
        box.decimals = decimals
        box.singleStep = step
        box.value = float(self._setting(key, f"{default:g}"))
        return box

    @staticmethod
    def _save(values: dict[str, Any]) -> None:
        settings = qt.QSettings()
        for key, value in values.items():
            if isinstance(value, bool):
                value = "true" if value else "false"
            elif isinstance(value, float):
                value = f"{value:g}"
            settings.setValue(SETTINGS + key, value)

    def _update_display_controls(self) -> None:
        """Apply the Speed range, Streamlines, Arrows and Contours settings to
        the loaded results; the seed radius starts at the results' own."""
        streamlines = self.logic.streamlines
        self.reset_seeds.enabled = streamlines is not None
        if streamlines is not None:
            streamlines.on_traced = self._show_streamline_count
            self._show_seed_radius()
            self._configure_streamlines()
        elif self.created:
            self.streamline_status.text = (
                "These results have no root inlet; run again to trace from a seed ball."
            )
        self._style_field()

    def _show_seed_radius(self) -> None:
        """Show the seed ball's radius without tracing again."""
        self.seed_radius.blockSignals(True)
        self.seed_radius.value = self.logic.streamlines.radius_mm
        self.seed_radius.blockSignals(False)

    def _configure_streamlines(self, *args: Any) -> None:
        self._save({
            "showStreamlines": self.show_streamlines.checked,
            "seedSpacing": self.seed_spacing.value,
            "streamlineLength": self.streamline_length.value,
            "tubeRadius": self.tube_radius.value,
        })
        streamlines = self.logic.streamlines
        if streamlines is None:
            return
        streamlines.set_visible(self.show_streamlines.checked)
        streamlines.configure(self.seed_spacing.value, self.streamline_length.value,
                              self.tube_radius.value, self.seed_radius.value)
        if not streamlines.visible:
            self.streamline_status.text = "Streamlines hidden."

    def _style_field(self, *args: Any) -> None:
        self._save({
            "speedMin": self.speed_min.value,
            "speedMax": self.speed_max.value,
            "showArrows": self.show_arrows.checked,
            "arrowSpacing": self.arrow_spacing.value,
            "arrowScale": self.arrow_scale.value,
            "arrowDiameter": self.arrow_diameter.value,
            "arrowSlices": self.arrow_slices.checked,
            "showContours": self.show_contours.checked,
            "contourCount": str(self.contour_count.value),
            "contourResolution": self.contour_resolution.value,
            "contourOpacity": self.contour_opacity.value,
            "contourSlices": self.contour_slices.checked,
        })
        try:
            self.logic.set_speed_range(self.speed_min.value, self.speed_max.value)
            self.speed_status.text = self._peak_text()
        except ValueError:
            self.speed_status.text = (
                "The maximum must exceed the minimum; the previous range is kept."
            )
        self.logic.style_arrows(
            self.show_arrows.checked, self.arrow_spacing.value, self.arrow_scale.value,
            self.arrow_diameter.value, self.arrow_slices.checked,
        )
        self.logic.style_contours(
            self.show_contours.checked, self.contour_count.value,
            self.contour_resolution.value, self.contour_opacity.value,
            self.contour_slices.checked,
        )
        speeds = self.logic.contour_speeds or self.logic.contour_speeds_within(
            *self.logic.speed_range, self.contour_count.value
        )
        self.contour_status.text = (
            "Contour speeds: " + ", ".join(f"{v:.2f}" for v in speeds) + " m/s"
        )

    def _show_streamline_count(self, streamlines: FlowStreamlines) -> None:
        self.streamline_status.text = (
            f"{streamlines.line_count} streamlines from {streamlines.seed_count} seeds"
        )

    def _reset_seeds(self) -> None:
        streamlines = self.logic.streamlines
        if streamlines is not None and self.inlet is not None:
            self.logic.place_seed_ball(streamlines, self.inlet)
            self._show_seed_radius()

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

    def _image_directions(self) -> Any:
        """The selected CT's axes as RAS columns, or None without a CT."""
        volume = self.volume.currentNode()
        if volume is None:
            return None
        directions = [[0.0] * 3 for _ in range(3)]
        volume.GetIJKToRASDirections(directions)
        return directions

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
            self.usd = None  # "View USD" must not open that of an earlier run.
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
            self.usd = Path(result["usd"])
            for node in self.created:
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)
            self.created = self.logic.load_results(
                result, self.heart_color, play=True,
                image_directions=self._image_directions(),
            )
            self.inlet = result["flow"].get("inlet")
            self._update_display_controls()
            # The colors span these results' speeds.
            self._use_peak_speed()
            self.helper.log.appendPlainText(
                f"Loaded the last simulated beat as the 'Aortic flow' sequence "
                f"({len(result['flow']['velocity'])} frames of the heart, lumen and "
                "velocity), now playing; pause it in the Sequences toolbar. The "
                "panels under Visualization show and adjust each view of the "
                "flow; drag the 'Streamline seeds' point "
                "to trace streamlines from elsewhere."
            )
            for message in self.logic.messages:
                self.helper.log.appendPlainText(message)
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
        and the settings; the arrows and contours are shown and styled
        independently."""
        with tempfile.TemporaryDirectory() as work:
            self._load_synthetic_results(Path(work))

    def _load_synthetic_results(self, folder: Path) -> None:
        import numpy as np
        import SimpleITK as sitk
        import vtk
        from vtk.util import numpy_support

        # Two heart stages, told apart by their radius (mm), that moved 0.5
        # and 3 mm from the reference heart.
        hearts = []
        for radius, moved in ((1.0, 0.5), (2.0, 3.0)):
            sphere = vtk.vtkSphereSource()
            sphere.SetRadius(radius)
            sphere.Update()
            surface = sphere.GetOutput()
            motion = numpy_support.numpy_to_vtk(
                np.full(surface.GetNumberOfPoints(), moved), deep=True
            )
            motion.SetName(HEART_MOTION)
            surface.GetPointData().AddArray(motion)
            hearts.append(str(folder / f"heart_{radius:g}.vtp"))
            writer = vtk.vtkXMLPolyDataWriter()
            writer.SetInputData(surface)
            writer.SetFileName(hearts[-1])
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
        # The second frame is faster (0.8 m/s): the peak of all frames.
        fast = vtk.vtkUnstructuredGrid()
        fast.DeepCopy(grid)
        for name, values in (
            ("velocity_m_s", np.tile([0.0, 0.0, 0.8], (count, 1))),
            ("speed_m_s", np.full(count, 0.8)),
        ):
            array = numpy_support.numpy_to_vtk(values, deep=True)
            array.SetName(name)
            fast.GetPointData().AddArray(array)
        fast_lumen = str(folder / "lumen_fast.vtu")
        writer.SetInputData(fast)
        writer.SetFileName(fast_lumen)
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
            # A 1 s heartbeat; the flow frames (simulated from 2.54 s, which
            # started at -0.3 s of the heartbeat) fall at phases 0.24, nearest
            # stage 0 (radius 1), and 0.27, nearest stage 0.5 (radius 2).
            "heart": {"stages": [0.0, 0.5], "frames_per_second": 2.0,
                      "surfaces": hearts},
            "inflow": {"stroke_volume_ml": 31.5, "ejection_fraction": 0.44},
            "aorta": {"labelmap": labelmap, "branches": ["BCT"]},
            "flow": {"times_s": [0.0, 0.03], "frame_interval_s": 0.03,
                     "lumen": [lumen, fast_lumen], "streamlines": [lines, lines],
                     "velocity": [velocity, velocity], "inlet": inlet,
                     "start_s": 2.54, "inflow_start_s": -0.3},
            "summary": {"root_systolic_mmhg": 111.2, "peak_speed_m_s": 0.9,
                        "outlet_flow_shares": {"bct": 0.2, "distal": 0.8}},
        }
        logic = MONAIPhysioAortaFlowLogic()
        created = logic.load_results(result)
        try:
            names = {n.GetName() for n in created if n is not None}
            for name in ("Aortic flow", "Heart surfaces", "Aorta lumen",
                         "Aorta streamlines", "Aorta velocity", "Aorta labels",
                         "Aortic flow summary", "Streamline seeds",
                         "Streamline seed ball", "Aorta streamlines from seeds",
                         "Aorta speed colors", "Aorta speed scale",
                         "Aorta streamline scale"):
                self.assertIn(name, names)
            self.assertNotIn("Cardiac motion", names)
            self.assertEqual(logic.messages, [])
            # The peak is the fastest of all frames, not the shown one's.
            self.assertAlmostEqual(logic.peak_speed, 0.8)
            self.assertAlmostEqual(logic.simulated_peak_speed, 0.9)
            sequence = next(n for n in created if n.GetName() == "Aorta velocity")
            self.assertEqual(sequence.GetNumberOfDataNodes(), 2)
            self.assertEqual(sequence.GetIndexUnit(), "s")
            browser = slicer.modules.sequences.logic().GetFirstBrowserNodeForSequenceNode(
                sequence
            )
            self.assertAlmostEqual(browser.GetPlaybackRateFps(), 1.0 / 0.03)
            self.assertFalse(browser.GetPlaybackActive())
            # One browser plays the heart with the flow, at the matching stage.
            heart = next(n for n in created if n.GetName() == "Heart surfaces")
            self.assertEqual(browser.GetNumberOfSynchronizedSequenceNodes(True), 4)
            self.assertTrue(browser.IsSynchronizedSequenceNode(heart, True))
            radii = []
            for item in range(heart.GetNumberOfDataNodes()):
                bounds = [0.0] * 6
                heart.GetNthDataNode(item).GetPolyData().GetBounds(bounds)
                radii.append((bounds[1] - bounds[0]) / 2)
            # The tessellated spheres fall slightly inside their radii.
            np.testing.assert_allclose(radii, [1.0, 2.0], rtol=0.05)
            # The heart is colored by its motion over all stages, in colors
            # other than the flow's.
            heart_display = browser.GetProxyNode(heart).GetDisplayNode()
            self.assertEqual(heart_display.GetColorNodeID(), HEART_MOTION_COLORS)
            self.assertEqual(heart_display.GetActiveScalarName(), HEART_MOTION)
            np.testing.assert_allclose(heart_display.GetScalarRange(), (0.0, 3.0))
            self.assertNotEqual(HEART_MOTION_COLORS, logic.speed_table.GetID())
            self.assertEqual(
                logic.heart_stage_indices([0.0, 0.25, 0.5, 0.75], [0.0, 0.1, 0.9], 0.95, 1.0),
                [0, 0, 3],
            )
            # Without the simulation's start on the heartbeat's time axis the
            # heart cannot be matched to the flow.
            self.assertIsNone(logic.flow_start_s({"start_s": 2.0}))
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
            self.assertEqual(rows["segmented branches"], "BCT")
            converged = {"steps": 0, "shown": 0}
            self.assertIsNone(logic.convergence_note(None))
            self.assertIsNone(logic.convergence_note(
                {"steps": 1200, "flow": converged, "wall": converged,
                 "wall_mismatch_um": 0.0}
            ))
            record = {"steps": 1200, "flow": converged,
                      "wall": {"steps": 2, "shown": 0}, "wall_mismatch_um": 0.0734}
            note = logic.convergence_note(record)
            self.assertIn("wall in 2 (their positions differ by up to 0.073", note)
            self.assertIn("None is in the heartbeat shown", note)
            record["wall"]["shown"] = 1
            self.assertIn("In the heartbeat shown: 1,",
                          logic.convergence_note(record))
            self.assertIn("flow solve in 3 did not", logic.convergence_note(
                {"steps": 600, "flow": {"steps": 3, "shown": 3}}
            ))
            self.assertEqual(rows["heart stroke_volume_ml"], "31.5")
            self._check_streamlines(logic.streamlines)
            # Showing another frame traces again, from the lumen (3D) or from
            # the velocity field (1D).
            output = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode")
            created.append(output)
            from_field = FlowStreamlines(logic.streamlines.center, output, field=proxy)
            try:
                for streamlines in (logic.streamlines, from_field):
                    streamlines.update()
                for item in (1, 0):
                    browser.SetSelectedItemNumber(item)
                    self.assertTrue(logic.streamlines._pending)
                    self.assertTrue(from_field._pending)
                    for streamlines in (logic.streamlines, from_field):
                        streamlines.update()
            finally:
                from_field.cleanup()
            # At once, if an export asks for the lines of the shown frame.
            browser.SetSelectedItemNumber(1)
            lines = logic.streamlines.output
            traced_at = lines.GetPolyData().GetMTime()
            lines.InvokeEvent(REDRAW)
            self.assertFalse(logic.streamlines._pending)
            redrawn_at = lines.GetPolyData().GetMTime()
            self.assertGreater(redrawn_at, traced_at)
            slicer.app.processEvents()  # Nothing is left to trace.
            self.assertEqual(lines.GetPolyData().GetMTime(), redrawn_at)
            # What the nodes mean, for the export: one flow, as velocities.
            for item in (0, 1):
                browser.SetSelectedItemNumber(item)
                self.assertEqual(proxy.GetAttribute(QUANTITY), "velocity")
                self.assertAlmostEqual(float(proxy.GetAttribute(FRAME_INTERVAL)), 0.03)
            self.assertIs(
                proxy.GetNodeReference(SAMPLED_FROM), logic.streamlines.lumen
            )
            drawings = [
                node for node in slicer.util.getNodesByClass("vtkMRMLModelNode")
                if node.GetNodeReference(DRAWN_FROM) is proxy
            ]
            self.assertEqual(len(drawings), 3)
            self.assertIn(lines, drawings)
            self.assertIn(logic.streamlines.ball, drawings)
            self._check_field_display(logic, proxy)
        finally:
            if logic.streamlines is not None:
                logic.streamlines.cleanup()
            for node in created:
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)

    def _check_streamlines(self, streamlines: FlowStreamlines) -> None:
        import numpy as np
        import vtk
        from vtk.util import numpy_support

        center = streamlines.center
        self.assertEqual(center.GetNumberOfControlPoints(), 1)
        self.assertTrue(center.GetFixedNumberOfControlPoints())
        # Inlet center LPS (5, 5, 0) is RAS (-5, -5, 0); the flow runs +z.
        # Radius 2 (half the inlet's 4), near surface SEED_OFFSET_MM inside.
        self.assertAlmostEqual(streamlines.radius_mm, 2.0)
        ball_center = SEED_OFFSET_MM + 2.0
        np.testing.assert_allclose(streamlines.center_point(), [-5.0, -5.0, ball_center])
        # An oblique inlet: the center lies along the flow, RAS (0.8, 0, 0.6).
        oblique = {"center_mm": [0.0, 0.0, 0.0], "normal": [0.8, 0.0, -0.6],
                   "radius_mm": 4.0}
        point, radius = MONAIPhysioAortaFlowLogic.seed_ball(oblique)
        np.testing.assert_allclose(point, np.array([0.8, 0.0, 0.6]) * (SEED_OFFSET_MM + 2.0))
        self.assertAlmostEqual(radius, 2.0)

        def traced(**settings: float) -> Any:
            streamlines.configure(**settings)
            streamlines.update()
            mesh = streamlines.output.GetPolyData()
            return numpy_support.vtk_to_numpy(mesh.GetPoints().GetData())

        points = traced(spacing_mm=1.5, length_mm=500.0, tube_radius_mm=0.0)
        # The grid points within 2 mm: the center and its 6 neighbors 1.5 mm
        # away (diagonal neighbors lie 2.1 mm away).
        self.assertEqual(streamlines.seed_count, 7)
        self.assertEqual(streamlines.line_count, 7)
        np.testing.assert_allclose(points[:, :2].min(axis=0), [-6.5, -6.5], atol=1e-6)
        np.testing.assert_allclose(points[:, :2].max(axis=0), [-3.5, -3.5], atol=1e-6)
        self.assertAlmostEqual(points[:, 2].min(), ball_center - 1.5, places=5)
        self.assertGreater(points[:, 2].max(), 19.0)  # to the far face
        speed = streamlines.output.GetPolyData().GetPointData().GetArray("speed_m_s")
        self.assertAlmostEqual(speed.GetRange()[1], 0.5, places=5)
        # The ball shows the seeded sphere.
        bounds = [0.0] * 6
        streamlines.ball.GetPolyData().GetBounds(bounds)
        np.testing.assert_allclose(bounds[4:], [ball_center - 2.0, ball_center + 2.0],
                                   atol=1e-6)
        # The maximum length bounds each line.
        points = traced(length_mm=5.0)
        self.assertLess(points[:, 2].max(), ball_center + 1.5 + 5.0 + 1e-3)
        # Moving the point moves the seeds; radius 0 seeds the point alone.
        center.SetNthControlPointPositionWorld(0, -4.0, -4.0, ball_center + 4.0)
        self.assertTrue(streamlines._pending)
        points = traced()
        self.assertAlmostEqual(points[:, 2].min(), ball_center + 2.5, places=5)
        np.testing.assert_allclose(points[:, :2].min(axis=0), [-5.5, -5.5], atol=1e-6)
        traced(radius_mm=0.0)
        self.assertEqual(streamlines.seed_count, 1)
        # The grid follows the image axes, here turned 45 degrees about z.
        turn = np.sqrt(0.5)
        axes = np.array([[turn, -turn, 0.0], [turn, turn, 0.0], [0.0, 0.0, 1.0]])
        turned = FlowStreamlines(center, streamlines.output, lumen=streamlines.lumen,
                                 radius_mm=2.0, axes=axes)
        try:
            turned.spacing_mm = 1.5
            offsets = turned.seeds() - turned.center_point()
            self.assertEqual(len(offsets), 7)
            self.assertTrue(np.any(np.all(np.isclose(offsets, 1.5 * axes[:, 0]), axis=1)))
        finally:
            turned.cleanup()
        # Reset puts the ball back.
        MONAIPhysioAortaFlowLogic().place_seed_ball(
            streamlines, {"center_mm": [5.0, 5.0, 0.0], "normal": [0.0, 0.0, -1.0],
                          "radius_mm": 4.0},
        )
        np.testing.assert_allclose(streamlines.center_point(), [-5.0, -5.0, ball_center])
        self.assertAlmostEqual(streamlines.radius_mm, 2.0)
        # Tubes enclose the lines.
        self.assertGreater(len(traced(tube_radius_mm=0.3)), len(points))
        # Lines whose speed (0.5 m/s) lies outside the speed range are hidden
        # but still counted.
        shown_range = streamlines.speed_range
        streamlines.speed_range = (0.6, 1.0)
        streamlines.configure(tube_radius_mm=0.0)
        streamlines.update()
        self.assertEqual(streamlines.output.GetPolyData().GetNumberOfPoints(), 0)
        self.assertEqual(streamlines.line_count, 7)
        streamlines.speed_range = shown_range
        # A line from 0 to 1 m/s keeps only its part within the range, cut
        # at the bounds.
        line = vtk.vtkLineSource()
        line.SetPoint1(0.0, 0.0, 0.0)
        line.SetPoint2(10.0, 0.0, 0.0)
        line.SetResolution(10)
        line.Update()
        ramp = line.GetOutput()
        speeds = numpy_support.numpy_to_vtk(np.linspace(0.0, 1.0, 11), deep=True)
        speeds.SetName("speed_m_s")
        ramp.GetPointData().SetScalars(speeds)
        kept = clip_to_speeds(ramp, 0.25, 0.75)
        x = numpy_support.vtk_to_numpy(kept.GetPoints().GetData())[:, 0]
        self.assertAlmostEqual(x.min(), 2.5, places=5)
        self.assertAlmostEqual(x.max(), 7.5, places=5)
        kept_speeds = numpy_support.vtk_to_numpy(kept.GetPointData().GetArray("speed_m_s"))
        self.assertGreaterEqual(kept_speeds.min(), 0.25 - 1e-6)
        self.assertLessEqual(kept_speeds.max(), 0.75 + 1e-6)
        # Hidden streamlines, their point and ball are not shown or traced.
        streamlines.set_visible(False)
        for node in (streamlines.output, center, streamlines.ball):
            self.assertFalse(node.GetDisplayNode().GetVisibility())
        traced_at = streamlines.output.GetPolyData().GetMTime()
        streamlines.update()
        self.assertEqual(streamlines.output.GetPolyData().GetMTime(), traced_at)
        streamlines.set_visible(True)
        streamlines.update()
        self.assertTrue(streamlines.output.GetDisplayNode().GetVisibility())
        self.assertEqual(streamlines.line_count, 7)

    def _check_field_display(self, logic: MONAIPhysioAortaFlowLogic, proxy: Any) -> None:
        """Arrows and contours are two display nodes of the velocity proxy,
        shown and styled independently; one speed range sets the colors of
        the streamlines, lumen, arrows and contours, the speeds of the arrows
        drawn and the contour speeds, as displacements in one frame interval
        (0.03 s) for the arrows and contours."""
        import numpy as np
        import vtk

        mode = slicer.vtkMRMLTransformDisplayNode
        arrows, contours = logic.arrows, logic.contours
        self.assertEqual(proxy.GetNumberOfDisplayNodes(), 2)
        self.assertEqual(proxy.GetDisplayNode().GetID(), arrows.GetID())
        self.assertEqual(arrows.GetVisualizationMode(), mode.VIS_MODE_GLYPH)
        self.assertEqual(contours.GetVisualizationMode(), mode.VIS_MODE_CONTOUR)
        self.assertTrue(arrows.GetVisibility())
        self.assertFalse(contours.GetVisibility())
        self.assertAlmostEqual(arrows.GetGlyphSpacingMm(), DEFAULT_ARROW_SPACING_MM)
        logic.style_arrows(True, 6.0, 50.0, 2.0, slice_views=True)
        self.assertEqual((arrows.GetGlyphSpacingMm(), arrows.GetGlyphScalePercent(),
                          arrows.GetGlyphDiameterMm()), (6.0, 50.0, 2.0))
        self.assertTrue(arrows.GetVisibility2D())
        # The default range; speeds become displacements in one frame interval.
        self.assertEqual(logic.speed_range, (DEFAULT_SPEED_MIN, DEFAULT_SPEED_MAX))
        self.assertAlmostEqual(arrows.GetGlyphDisplayRangeMinMm(), DEFAULT_SPEED_MIN * 30.0)
        self.assertAlmostEqual(arrows.GetGlyphDisplayRangeMaxMm(), DEFAULT_SPEED_MAX * 30.0)
        np.testing.assert_allclose(
            logic.contour_speeds, [0.2875, 0.525, 0.7625], atol=1e-12
        )
        # The streamlines (seeded and fixed) and the lumen take the range.
        self.assertEqual(len(logic.speed_displays), 3)
        logic.set_speed_range(0.1, 0.5)
        for display in logic.speed_displays:
            np.testing.assert_allclose(display.GetScalarRange(), (0.1, 0.5))
        # The streamlines use their own scale, the lumen the arrows' one.
        self.assertEqual(
            logic.streamlines.output.GetDisplayNode().GetColorNodeID(),
            logic.streamline_table.GetID(),
        )
        used = sorted(d.GetColorNodeID() for d in logic.speed_displays)
        self.assertEqual(used, sorted([logic.speed_table.GetID()]
                                      + [logic.streamline_table.GetID()] * 2))
        lines = vtk.vtkLookupTable()
        lines.DeepCopy(logic.streamline_table.GetLookupTable())
        last = lines.GetNumberOfTableValues() - 1
        np.testing.assert_allclose(lines.GetTableValue(0)[:3], (0, 0, 0), atol=1 / 255)
        np.testing.assert_allclose(lines.GetTableValue(last)[:3], (1, 1, 1), atol=1 / 255)
        np.testing.assert_allclose(lines.GetTableValue(last // 3)[:3], (1, 0, 0), atol=0.02)
        self.assertAlmostEqual(arrows.GetGlyphDisplayRangeMinMm(), 3.0)
        self.assertAlmostEqual(arrows.GetGlyphDisplayRangeMaxMm(), 15.0)
        self.assertEqual(contours.GetContourLevelsMmAsString(), "6 9 12")
        # Arrows and contours show a speed in the streamlines' color for it.
        self.assertEqual(arrows.GetColorNodeID(), logic.speed_colors.GetID())
        self.assertEqual(contours.GetColorNodeID(), logic.speed_colors.GetID())
        table = vtk.vtkLookupTable()
        table.DeepCopy(logic.speed_table.GetLookupTable())
        table.SetTableRange(0.1, 0.5)
        # Dark blue (slow) to dark red (fast); the table holds 8-bit colors.
        count = table.GetNumberOfTableValues()
        np.testing.assert_allclose(table.GetTableValue(0)[:3], SPEED_SCALE[0][1], atol=1 / 255)
        np.testing.assert_allclose(table.GetTableValue(count - 1)[:3], SPEED_SCALE[-1][1],
                                   atol=1 / 255)
        # Speeds a tenth of the range apart have clearly different colors.
        tenths = np.array([table.GetTableValue(int(f * (count - 1)))[:3]
                           for f in np.linspace(0.05, 0.95, 10)])
        self.assertGreater(np.abs(np.diff(tenths, axis=0)).max(axis=1).min(), 0.2)
        function = arrows.GetColorMap()
        for speed in (0.05, 0.1, 0.23, 0.37, 0.5, 0.9):
            model = [0.0, 0.0, 0.0]
            table.GetColor(speed, model)
            np.testing.assert_allclose(function.GetColor(speed * 30.0), model, atol=0.02)
        # A minimum of zero would draw the still points outside the lumen.
        logic.set_speed_range(0.0, 0.5)
        self.assertAlmostEqual(arrows.GetGlyphDisplayRangeMinMm(), LOWEST_SPEED * 30.0)
        with self.assertRaises(ValueError):
            logic.set_speed_range(0.6, 0.5)
        self.assertEqual(logic.speed_range, (LOWEST_SPEED, 0.5))
        logic.set_speed_range(0.1, 0.6)
        logic.style_contours(True, 4, 1.0, 0.4)
        self.assertEqual(contours.GetContourLevelsMmAsString(), "6 9 12 15")
        np.testing.assert_allclose(logic.contour_speeds, [0.2, 0.3, 0.4, 0.5])
        self.assertAlmostEqual(contours.GetContourResolutionMm(), 1.0)
        self.assertAlmostEqual(contours.GetContourOpacity(), 0.4)
        self.assertTrue(contours.GetVisibility())
        self.assertFalse(contours.GetVisibility2D())
        # A new range keeps the number of contours.
        logic.set_speed_range(0.1, 1.1)
        self.assertEqual(contours.GetContourLevelsMmAsString(), "9 15 21 27")
        with self.assertRaises(ValueError):
            logic.contour_speeds_within(0.1, 1.0, 0)
        logic.style_arrows(False)
        self.assertFalse(arrows.GetVisibility())
        self.assertTrue(contours.GetVisibility())
