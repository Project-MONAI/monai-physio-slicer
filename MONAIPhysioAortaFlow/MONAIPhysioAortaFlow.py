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
            "centerline colored by section-mean velocity (1D), instantaneous "
            "streamlines from the aortic root (3D), and the velocity as a "
            "transform sequence ('Aorta velocity'): the distance blood moves in "
            "one frame interval. Show it in the Transforms module as glyphs, grid "
            "or contours. For 1D it is the section-mean velocity along the "
            "centerline, in the trunk only.\n\n"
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


class MONAIPhysioAortaFlowLogic(ScriptedLoadableModuleLogic):
    """Worker command line and loading of the results into the scene."""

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

        Returns the created nodes so a rerun can replace them.
        """
        scene = slicer.mrmlScene
        created: list[Any] = []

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
        region = None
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
        else:
            velocities = [float("inf"), float("-inf")]
            line, line_proxy = self._sequence(
                browser, "Aorta centerline", "time", "s", times,
                self._models(flow["centerline"], "velocity_m_s", velocities),
            )
            self._color_by(line_proxy, "velocity_m_s", *velocities)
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

        self.helper.build_footer(self.layout)
        self.helper.apply_button.toolTip = (
            "Simulate the heart, the inflow, the aorta and the flow, then load "
            "the results as sequences"
        )
        self.helper.apply_button.clicked.connect(self._run)
        self.heart_segmenter.currentIndexChanged.connect(self._update_ui)
        self._update_ui()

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
            self.helper.log.appendPlainText(
                f"Loaded {len(result['heart']['surfaces'])} heart surfaces and "
                f"{len(result['flow']['velocity'])} flow frames as sequences. "
                "Show 'Aorta velocity' in the Transforms module to change its "
                "glyphs, grid or contours."
            )
        except Exception as exc:
            self.helper.log.appendPlainText(f"Could not load results: {exc}")
            slicer.util.errorDisplay(f"Could not load results: {exc}")

    def cleanup(self) -> None:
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
        """Synthetic 3D results load, and the velocity transform moves an RAS
        point by the LPS field vector converted to RAS."""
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

        points = vtk.vtkPoints()
        for point in ((0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)):
            points.InsertNextPoint(*point)
        tet = vtk.vtkTetra()
        for i in range(4):
            tet.GetPointIds().SetId(i, i)
        grid = vtk.vtkUnstructuredGrid()
        grid.SetPoints(points)
        grid.InsertNextCell(tet.GetCellType(), tet.GetPointIds())
        speed = numpy_support.numpy_to_vtk(np.array([0.0, 0.5, 1.0, 1.5]), deep=True)
        speed.SetName("speed_m_s")
        grid.GetPointData().AddArray(speed)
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
                     "velocity": [velocity, velocity]},
            "summary": {"root_systolic_mmhg": 111.2,
                        "outlet_flow_shares": {"bct": 0.2, "distal": 0.8}},
        }
        logic = MONAIPhysioAortaFlowLogic()
        created = logic.load_results(result)
        try:
            names = {n.GetName() for n in created if n is not None}
            for name in ("Cardiac motion", "Aortic flow", "Heart surfaces", "Aorta lumen",
                         "Aorta streamlines", "Aorta velocity", "Aorta labels",
                         "Aortic flow summary"):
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
            rows = dict(logic.summary_rows(result))
            self.assertEqual(rows["outlet_flow_shares bct"], "0.2")
            self.assertEqual(rows["branches"], "BCT")
        finally:
            for node in created:
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)
