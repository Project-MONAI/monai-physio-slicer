# SPDX-License-Identifier: Apache-2.0
"""Scripted 3D Slicer module that shows USD files in MONAI-Physio's viewer, and
converts the scene to USD."""

from __future__ import annotations

import subprocess
import tempfile
from functools import partial
from pathlib import Path
from typing import IO, Any, Optional

import qt
import slicer
import vtk
from MONAIPhysioLib.helper import MONAIPhysioHelper, MONAIPhysioLogic
from MONAIPhysioLib.snapshot import capture_model, capture_segment, capture_volume
from MONAIPhysioLib.runtime import (
    RELEASE_URL,
    preparation_problem,
    start_preparation,
    start_viewer,
    view_dependency_problem,
)
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

LAST_OUTPUT_KEY = "MONAIPhysio/lastOutput"
COLORS_KEY = "MONAIPhysio/colors"
MESH_KEY = "MONAIPhysio/meshType"
RESOLUTION_KEY = "MONAIPhysio/resolution"
FIELDS_KEY = "MONAIPhysio/flowAndMotion"
VIEW_KEY = "MONAIPhysio/viewWhenConverted"
# Scene of segmented chest and abdomen models (TotalSegmentator structures).
SAMPLE_MODELS = {
    "sampleName": "MONAI-Physio-Sample-Models",
    "uris": f"{RELEASE_URL}/MONAI-Physio-Sample-Models.mrb",
    "fileNames": "MONAI-Physio-Sample-Models.mrb",
    "nodeNames": "MONAI-Physio-Sample-Models",
    "checksums": "SHA256:6c070daf42bebe70c4dd3d7561e3125595e25fdb6f82ddf14c86235188ccce2f",
    "loadFileType": "SceneFile",
}


def register_sample_data() -> None:
    """List the sample models in Slicer's Sample Data module under Simulation."""
    import SampleData

    SampleData.SampleDataLogic.registerCustomSampleDataSource(
        category="Simulation",
        thumbnailFileName=str(
            Path(__file__).parent / "Resources/Icons/MONAIPhysioUSDViewer.png"
        ),
        **SAMPLE_MODELS,
    )


class MONAIPhysioUSDViewer(ScriptedLoadableModule):
    """Register the module in Slicer's Simulation category."""

    def __init__(self, parent: Any) -> None:
        super().__init__(parent)
        parent.title = "MONAI-Physio USD Viewer"
        parent.categories = ["Simulation"]
        parent.contributors = ["Stephen Aylward"]
        parent.dependencies = []
        parent.icon = qt.QIcon(str(
            Path(__file__).parent / "Resources/Icons/MONAIPhysioUSDViewer.png"
        ))
        parent.helpText = (
            "Show 3D and 4D data in MONAI-Physio's viewer, a window of its own: "
            "open a USD file, or convert the scene to USD and view it. The "
            "visible models and segments, the volumes in the slice views and "
            "all frames of sequences are converted, or a single model, as "
            "surfaces or as tetrahedra or hexahedra of a chosen size. Flow and "
            "motion are written as fields, from which the viewer draws arrows, "
            "streamlines or particles, or as the surfaces that Slicer shows. AutoRun "
            "converts again when parameters or the scene change, and the open "
            "viewer follows. The USD file can also be opened in an Omniverse "
            "application.\n\n"
            "Requirements: the viewer and tetrahedra need a CUDA GPU supported "
            "by the installed PyTorch; other conversions run on the CPU.\n\n"
            "Downloads: 'Set up MONAI-Physio USD Viewer' asks first, then "
            "installs PyTorch (download.pytorch.org), torch-scatter "
            "(data.pyg.org or this extension's GitHub 'Data' release), "
            "MONAI-Physio with its dependencies, and the viewer's packages "
            "Newton, pyglet and imgui-bundle (PyPI) into Slicer's Python: "
            "several GB, so the first setup takes a while. It ends by preparing "
            "the viewer (compiling its GPU kernels), which then opens in a few "
            "seconds. 'Download sample models' fetches an 80 MB scene. Nothing "
            "else is downloaded or sent.\n\n"
            "Opening this module prepares the viewer in the background for a few "
            "seconds (reads its files and compiles missing GPU kernels). This "
            "preparation shows no window and ends by itself."
        )
        parent.acknowledgementText = "Built on MONAI-Physio, 3D Slicer and OpenUSD."
        slicer.app.connect("startupCompleted()", register_sample_data)


class MONAIPhysioUSDViewerWidget(ScriptedLoadableModuleWidget):
    """Capture on Slicer's thread, then convert in an asynchronous worker.

    Laid out like Slicer's CLI modules: the Apply button converts and opens the
    viewer, and the AutoRun menu button re-runs on parameter or input changes.
    """

    UPDATE_DELAY_MS = 750

    def setup(self) -> None:
        super().setup()
        self.helper = MONAIPhysioHelper()
        self.helper.view_setup = True
        self.helper.done_message = "Done. The USD file is written."
        self.pending = False
        # Open the viewer when the running conversion ends.
        self.view_result = False
        # Holds the converted scene when no output file is chosen.
        self.temporary = tempfile.TemporaryDirectory(
            prefix="monai-physio-scene-", ignore_cleanup_errors=True
        )
        # Open viewers: (process, its log file, USD file).
        self.viewers: list[tuple[subprocess.Popen[bytes], Path, Path]] = []
        self.viewer_timer = qt.QTimer()
        self.viewer_timer.setInterval(1000)
        self.viewer_timer.timeout.connect(self._check_viewers)
        # The background preparation of the viewer, started once: the running
        # process and its messages.
        self.warmed_up = False
        self.warm_up: Optional[tuple[subprocess.Popen[bytes], IO[bytes]]] = None
        self.warm_up_timer = qt.QTimer()
        self.warm_up_timer.setSingleShot(True)
        self.warm_up_timer.timeout.connect(self._start_warm_up)
        self.observations: list[tuple[Any, int]] = []
        self.timer = qt.QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._auto_run)
        self.helper.on_finished = self._run_finished
        self.helper.build_header(self.layout)
        self._build_file_section()
        self.helper.build_scene(self.layout)
        download = qt.QPushButton("Download sample models")
        download.toolTip = (
            "Download and load a scene of segmented chest and abdomen models "
            "(80 MB, cached after the first download)"
        )
        download.clicked.connect(self._download_sample)
        # Right after the checkbox, before the row's trailing stretch.
        self.helper.export_all_row.insertWidget(1, download)
        self.helper.export_all.toggled.connect(self._parameter_changed)
        self.helper.model.currentNodeChanged.connect(self._parameter_changed)
        self.helper.volumes.toggled.connect(self._parameter_changed)
        self.helper.all_frames.toggled.connect(self._parameter_changed)

        form = self.helper.section(self.layout, "USD output")
        self.colors = qt.QComboBox()
        self.colors.addItem("Slicer display colors", "slicer")
        self.colors.addItem("MONAI-Physio anatomy materials", "anatomy")
        self.colors.toolTip = (
            "Slicer: each model's current color, opacity and shading. "
            "Anatomy: MONAI-Physio's color and OmniSurface material, chosen "
            "from the model name (e.g. 'Left Lung' -> lung)."
        )
        mode = qt.QSettings().value(COLORS_KEY, "slicer")
        self.colors.currentIndex = max(0, self.colors.findData(mode))
        self.helper.colors = self._color_mode()
        self.colors.currentIndexChanged.connect(self._colors_changed)
        form.addRow("Colors and materials", self.colors)
        self.mesh_type = qt.QComboBox()
        self.mesh_type.addItem("Surface", "surface")
        self.mesh_type.addItem("Tetrahedra", "tetrahedra")
        self.mesh_type.addItem("Hexahedra", "hexahedra")
        self.mesh_type.toolTip = (
            "Surface: the model's own triangles. Tetrahedra or hexahedra: "
            "fill each closed model with voxel elements of the chosen "
            "resolution (a USD TetMesh, or a Mesh of the boundary quads with "
            "the cells in physio:hexVertexIndices). Tetrahedra are relaxed "
            "onto the smooth surface; hexahedra keep the voxel staircase."
        )
        mesh_type = qt.QSettings().value(MESH_KEY, "surface")
        self.mesh_type.currentIndex = max(0, self.mesh_type.findData(mesh_type))
        form.addRow("Mesh", self.mesh_type)
        self.resolution = qt.QDoubleSpinBox()
        self.resolution.decimals = 2
        self.resolution.minimum = 0.1
        self.resolution.maximum = 100.0
        self.resolution.singleStep = 0.5
        self.resolution.suffix = " mm"
        self.resolution.value = float(qt.QSettings().value(RESOLUTION_KEY, 2.0))
        self.resolution.toolTip = (
            "Edge length of the voxel elements; smaller is finer and slower"
        )
        form.addRow("Sampling resolution", self.resolution)
        self._mesh_changed()
        self.mesh_type.currentIndexChanged.connect(self._mesh_changed)
        self.resolution.valueChanged.connect(self._mesh_changed)
        self.fields = qt.QComboBox()
        self.fields.addItem("As fields (drawn by the viewer)", "fields")
        self.fields.addItem(
            "As surfaces (arrows, contours and streamlines, as Slicer shows them)",
            "surfaces",
        )
        self.fields.toolTip = (
            "As fields: the vectors of every nonlinear transform, shown or not, and "
            "of the visible tetrahedral models with a velocity or displacement. The "
            "viewer draws its own arrows, streamlines or particles from them; "
            "other USD applications show nothing of them. "
            "As surfaces: what the 3D views show of them, with its size and "
            "colors, which any USD application shows."
        )
        fields = qt.QSettings().value(FIELDS_KEY, "fields")
        self.fields.currentIndex = max(0, self.fields.findData(fields))
        self.helper.write_fields = self._writes_fields()
        self.fields.currentIndexChanged.connect(self._fields_changed)
        form.addRow("Flow and motion", self.fields)
        self.output = qt.QLineEdit()
        self.output.placeholderText = "Temporary file; choose one to keep it"
        self.output.text = qt.QSettings().value(LAST_OUTPUT_KEY, "")
        self.output.editingFinished.connect(self._parameter_changed)
        browse = qt.QToolButton()
        browse.text = "..."
        browse.toolTip = "Choose the output USD file"
        browse.clicked.connect(self._choose_file)
        row = qt.QHBoxLayout()
        row.addWidget(self.output)
        row.addWidget(browse)
        form.addRow("Output USD file", row)
        self.view_converted = qt.QCheckBox("Open in the viewer when converted")
        self.view_converted.checked = (
            str(qt.QSettings().value(VIEW_KEY, "true")).lower() == "true"
        )
        self.view_converted.toolTip = (
            "Uncheck to only write the file, for example for Omniverse"
        )
        self.view_converted.toggled.connect(self._view_converted_changed)
        form.addRow(self.view_converted)

        self.helper.build_footer(self.layout, auto_run=True)
        self._view_converted_changed(self.view_converted.checked)
        self.helper.apply_button.clicked.connect(self._apply)
        self.helper.auto_run_button.toggled.connect(self._auto_run_toggled)
        self.helper.auto_run_actions["on_input"].toggled.connect(
            lambda on: self._rebind()
        )

    def enter(self) -> None:
        """Warm the viewer up when the user opens the module.

        Slicer enters its home module at startup, before it shows the main
        window; nothing is started then. The timer lets the module appear first,
        and a "View USD" button that switched here open its file.
        """
        window = slicer.util.mainWindow()
        if window is not None and window.visible:
            self.warm_up_timer.start(0)

    def _start_warm_up(self) -> None:
        """Prepare the viewer in the background, once and only if it is of use.

        The process ends by itself, also when Slicer closes before.
        """
        if (
            self.warmed_up
            or self.viewers
            or MONAIPhysioHelper.setup_running
            or slicer.app.testingEnabled()
        ):
            return
        try:
            if view_dependency_problem():
                return
            self.warmed_up = True
            output = tempfile.TemporaryFile()
            self.warm_up = (start_preparation(output), output)
        except Exception as exc:
            self.helper.log.appendPlainText(f"The viewer was not prepared: {exc}")
            return
        self.viewer_timer.start()

    def _check_warm_up(self) -> None:
        """Log why the warm-up failed; the viewer can be opened all the same."""
        if self.warm_up is None or self.warm_up[0].poll() is None:
            return
        process, output = self.warm_up
        self.warm_up = None
        with output:
            problem = preparation_problem(process, output)
        if problem:
            self.helper.log.appendPlainText(f"The viewer was not prepared: {problem}")

    def _build_file_section(self) -> None:
        """The USD file to view as it is."""
        form = self.helper.section(self.layout, "USD file")
        self.file = qt.QLineEdit()
        self.file.placeholderText = "Choose a .usd, .usda or .usdc file to view"
        browse = qt.QToolButton()
        browse.text = "..."
        browse.toolTip = "Choose the USD file to view"
        browse.clicked.connect(self._choose_view_file)
        row = qt.QHBoxLayout()
        row.addWidget(self.file)
        row.addWidget(browse)
        form.addRow("USD file", row)
        self.view_button = qt.QPushButton("View USD file")
        self.view_button.toolTip = (
            "Open this file in MONAI-Physio's viewer, which takes a few seconds. "
            "The viewer shows the file again when it is rewritten."
        )
        self.view_button.clicked.connect(self._view_chosen_file)
        form.addRow(self.view_button)

    def _choose_view_file(self) -> None:
        path = qt.QFileDialog.getOpenFileName(
            self.parent, "View USD", self.file.text.strip(),
            "USD (*.usd *.usda *.usdc)",
        )
        if path:
            self.file.text = path

    def _view_chosen_file(self) -> None:
        if not self.file.text.strip():
            self._choose_view_file()
        if self.file.text.strip():
            self.view_file(Path(self.file.text.strip()))

    def view_file(self, usd: Path) -> None:
        """Open a USD file in the viewer; a failed start is reported."""
        self.file.text = str(usd)
        try:
            problem = view_dependency_problem()
            if problem:
                raise RuntimeError(problem)
            if not usd.is_file():
                raise FileNotFoundError(f"There is no USD file {usd}.")
            with tempfile.NamedTemporaryFile(
                prefix="monai-physio-view-", suffix=".log", delete=False
            ) as output:
                log = Path(output.name)
                process = start_viewer(usd, output)
        except Exception as exc:
            self.helper.log.appendPlainText(str(exc))
            slicer.util.errorDisplay(f"The viewer could not be started: {exc}")
            return
        self.helper.log.appendPlainText(
            f"Opening {usd} in the viewer; its window appears in a few seconds."
        )
        self.viewers.append((process, log, usd))
        self.viewer_timer.start()

    def _check_viewers(self) -> None:
        """Forget the viewers that were closed, and report those that failed."""
        self._check_warm_up()
        ended = [viewer for viewer in self.viewers if viewer[0].poll() is not None]
        self.viewers = [viewer for viewer in self.viewers if viewer not in ended]
        if not self.viewers and self.warm_up is None:
            self.viewer_timer.stop()
        for process, log, usd in ended:
            message = log.read_text(encoding="utf-8", errors="replace").strip()
            log.unlink(missing_ok=True)
            if process.returncode:
                self.helper.log.appendPlainText(message)
                slicer.util.errorDisplay(
                    f"The viewer of {usd} stopped with an error.",
                    detailedText=message,
                )

    def _view_converted_changed(self, on: bool) -> None:
        """Remember the choice and name the button after what it does."""
        qt.QSettings().setValue(VIEW_KEY, "true" if on else "false")
        button = self.helper.apply_button
        button.text = "Convert and view" if on else "Convert"
        button.toolTip = "Write the scene to the output USD file" + (
            " and open it in the viewer" if on else ""
        )

    def _download_sample(self) -> None:
        """Download (or reuse the cached) sample model scene and load it."""
        import SampleData

        try:
            with slicer.util.WaitCursor():
                SampleData.SampleDataLogic().downloadFromURL(
                    uris=SAMPLE_MODELS["uris"],
                    fileNames=SAMPLE_MODELS["fileNames"],
                    nodeNames=SAMPLE_MODELS["nodeNames"],
                    checksums=SAMPLE_MODELS["checksums"],
                    loadFileTypes=SAMPLE_MODELS["loadFileType"],
                    # SampleData returns scene files unloaded unless asked.
                    loadFiles=True,
                )
        except Exception as exc:
            slicer.util.errorDisplay(f"Could not download the sample models: {exc}")
            return
        count = len(self.helper.logic.visible_models())
        self.helper.log.appendPlainText(
            f"Loaded the sample models: {count} visible surface models to convert."
        )

    def _color_mode(self) -> str:
        return self.colors.itemData(self.colors.currentIndex) or "slicer"

    def _colors_changed(self, index: Any = None) -> None:
        self.helper.colors = self._color_mode()
        qt.QSettings().setValue(COLORS_KEY, self.helper.colors)
        self._parameter_changed()

    def _mesh_changed(self, *args: Any) -> None:
        mesh_type = self.mesh_type.itemData(self.mesh_type.currentIndex) or "surface"
        self.resolution.enabled = mesh_type != "surface"
        self.helper.mesh_type = mesh_type
        self.helper.resolution = self.resolution.value
        settings = qt.QSettings()
        settings.setValue(MESH_KEY, mesh_type)
        settings.setValue(RESOLUTION_KEY, self.resolution.value)
        if args:
            self._parameter_changed()

    def _writes_fields(self) -> bool:
        return self.fields.itemData(self.fields.currentIndex) != "surfaces"

    def _fields_changed(self, index: Any = None) -> None:
        self.helper.write_fields = self._writes_fields()
        qt.QSettings().setValue(
            FIELDS_KEY, "fields" if self.helper.write_fields else "surfaces"
        )
        self._parameter_changed()

    def _target(self) -> Path:
        text = self.output.text.strip()
        return Path(text) if text else Path(self.temporary.name) / "scene.usdc"

    def _choose_file(self) -> None:
        """Ask where to save, starting at the current or last saved file."""
        start = self.output.text.strip() or qt.QSettings().value(
            LAST_OUTPUT_KEY, ""
        )
        path = qt.QFileDialog.getSaveFileName(
            self.parent, "Save USD", start or "model.usdc",
            "USD (*.usd *.usda *.usdc)",
        )
        if not path:
            return
        self.output.text = path
        self._parameter_changed()

    def _apply(self) -> None:
        """Convert the scene, then open it in the viewer if chosen."""
        if self.view_converted.checked:
            problem = view_dependency_problem()
            if problem:
                slicer.util.errorDisplay(problem)
                return
        self.view_result = self.view_converted.checked
        self._convert()

    def _convert(self, quiet: bool = False) -> None:
        qt.QSettings().setValue(LAST_OUTPUT_KEY, self.output.text.strip())
        self.running_target = self._target()
        self.helper.run(self.running_target, quiet)
        # Capturing steps through the sequences, which looks like modified input.
        self.timer.stop()

    # AutoRun: re-run on parameter changes and/or on model, display, transform
    # and scene changes; debounce a burst of events into one export, and either
    # wait for or cancel a running export.
    def _auto_run_toggled(self, enabled: bool) -> None:
        self.timer.stop()
        self.pending = False
        self._rebind()
        if enabled:
            self._schedule()

    def _rebind(self) -> None:
        self._unobserve()
        if self.helper.auto_run_button.checked and self.helper.auto_run_option(
            "on_input"
        ):
            self._observe()

    def _observe(self) -> None:
        scene = slicer.mrmlScene
        for event in (scene.NodeAddedEvent, scene.NodeRemovedEvent):
            self.observations.append(
                (scene, scene.AddObserver(event, self._scene_changed))
            )
        self._observe_nodes()

    def _observe_nodes(self) -> None:
        """Watch the content, placement and display of what can be converted."""
        modified = vtk.vtkCommand.ModifiedEvent
        watched: list[tuple[Any, int]] = []
        for node_class, content_event in (
            ("vtkMRMLModelNode", "MeshModifiedEvent"),
            ("vtkMRMLVolumeNode", "ImageDataModifiedEvent"),
            ("vtkMRMLTransformNode", "TransformModifiedEvent"),
            ("vtkMRMLSegmentationNode", None),
        ):
            for node in slicer.util.getNodesByClass(node_class):
                watched += [(node, modified), (node, node.TransformModifiedEvent)]
                if content_event is not None:
                    watched.append((node, getattr(node, content_event)))
                elif node.GetSegmentation() is not None:
                    segmentation = node.GetSegmentation()
                    watched += [
                        (segmentation, segmentation.SourceRepresentationModified),
                        (segmentation, segmentation.SegmentAdded),
                        (segmentation, segmentation.SegmentRemoved),
                        (segmentation, segmentation.SegmentModified),
                    ]
                watched += [
                    (node.GetNthDisplayNode(index), modified)
                    for index in range(node.GetNumberOfDisplayNodes())
                    if node.GetNthDisplayNode(index) is not None
                ]
        # They choose the volumes that are converted, or change what they contain.
        for node_class in (
            "vtkMRMLSliceCompositeNode", "vtkMRMLVolumeRenderingDisplayNode",
            "vtkMRMLLayoutNode", "vtkMRMLFolderDisplayNode",
        ):
            watched += [
                (node, modified) for node in slicer.util.getNodesByClass(node_class)
            ]
        for node, event in watched:
            self.observations.append(
                (node, node.AddObserver(event, self._input_changed))
            )

    def _unobserve(self) -> None:
        for node, tag in self.observations:
            node.RemoveObserver(tag)
        self.observations = []

    def _scene_changed(self, caller: Any = None, event: Any = None) -> None:
        # Nodes came or went: rebind the observers, then convert the new state.
        scene_tags = [o for o in self.observations if o[0] is slicer.mrmlScene]
        for node, tag in self.observations:
            if node is not slicer.mrmlScene:
                node.RemoveObserver(tag)
        self.observations = scene_tags
        self._observe_nodes()
        self._schedule()

    def _input_changed(self, caller: Any = None, event: Any = None) -> None:
        self._schedule()

    def _parameter_changed(self, *args: Any) -> None:
        if self.helper.auto_run_option("on_parameter"):
            self._schedule()

    def _schedule(self) -> None:
        button = getattr(self.helper, "auto_run_button", None)
        if button is not None and button.checked:
            self.timer.start(self.UPDATE_DELAY_MS)

    def _auto_run(self) -> None:
        if self.helper.process is not None:
            self.pending = True
            if self.helper.auto_run_option("cancels"):
                self.helper.cancel()
        elif self.helper.auto_run_button.checked:
            if any(
                browser.GetPlaybackActive()
                for browser in slicer.util.getNodesByClass("vtkMRMLSequenceBrowserNode")
            ):
                self._schedule()  # Look again: converting would disturb the playback.
            else:
                self._convert(quiet=True)

    def _run_finished(self, success: bool) -> None:
        view, self.view_result = self.view_result, False
        if success:
            usd = self.running_target
            self.file.text = str(usd)
            if any(shown == usd for _, _, shown in self.viewers):
                self.helper.log.appendPlainText("The open viewer shows the new file.")
            elif view:
                self.view_file(usd)
        if self.pending:
            self.pending = False
            self._schedule()

    def cleanup(self) -> None:
        self.timer.stop()
        self._unobserve()
        self.warm_up_timer.stop()  # A running warm-up ends by itself.
        self.viewer_timer.stop()  # The viewers themselves stay open.
        self.helper.cleanup()
        self.temporary.cleanup()


class MONAIPhysioUSDViewerTest(ScriptedLoadableModuleTest):
    """Run a real MRML capture smoke test inside Slicer without external SDKs."""

    def runTest(self) -> None:
        self.test_model_capture()
        self.test_colors_outside_the_range()
        self.test_segment_capture()
        self.test_scene_capture()
        self.test_sequences_are_kept()
        self.test_frames_that_show_nothing()
        self.test_field_capture()
        self.test_tetrahedra_capture()
        self.test_fields_or_drawings()
        self.test_drawings_follow_their_field()
        self.test_field_that_rests_in_some_frames()
        self.test_lines_become_tubes()
        self.test_panel()

    def test_colors_outside_the_range(self) -> None:
        """Values outside the shown range have the first or the last color."""
        import json

        import numpy as np
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

        scene = slicer.mrmlScene
        model = scene.AddNewNodeByClass("vtkMRMLModelNode")
        table = scene.AddNewNodeByClass("vtkMRMLColorTableNode")
        try:
            ball = vtk.vtkSphereSource()
            ball.Update()
            mesh = ball.GetOutput()
            values = numpy_to_vtk(np.arange(float(mesh.GetNumberOfPoints())), deep=True)
            values.SetName("Value")
            mesh.GetPointData().AddArray(values)
            model.SetAndObservePolyData(mesh)
            model.CreateDefaultDisplayNodes()
            table.SetTypeToUser()
            table.SetNumberOfColors(2)
            table.SetColor(0, "Low", 0.0, 0.0, 1.0, 1.0)
            table.SetColor(1, "High", 1.0, 0.0, 0.0, 1.0)
            display = model.GetDisplayNode()
            display.SetActiveScalarName("Value")
            display.SetAndObserveColorNodeID(table.GetID())
            display.SetScalarRangeFlag(display.UseManualScalarRange)
            display.SetScalarRange(20.0, 30.0)
            display.SetScalarVisibility(True)
            with tempfile.TemporaryDirectory() as temporary:
                snapshot = capture_model(model, Path(temporary))
                metadata = json.loads(snapshot.read_text(encoding="utf-8"))
                reader = vtk.vtkXMLPolyDataReader()
                reader.SetFileName(str(snapshot.parent / "model.vtp"))
                reader.Update()
            shown = vtk_to_numpy(reader.GetOutput().GetPointData().GetArray("Value"))
            np.testing.assert_array_equal(
                metadata["rgba"],
                np.where(shown[:, None] < 25.0, (0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 0.0, 1.0)),
            )
        finally:
            display = model.GetDisplayNode()
            for node in (model, display, table):
                if node is not None:
                    scene.RemoveNode(node)

    def test_segment_capture(self) -> None:
        """Capture a segment that a transform mirrors, as Slicer displays it."""
        import json

        import numpy as np

        scene = slicer.mrmlScene
        segmentation = scene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        mirror = scene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        try:
            segmentation.CreateDefaultDisplayNodes()
            source = vtk.vtkSphereSource()
            source.SetCenter(30, 0, 0)
            source.Update()
            segment_id = segmentation.AddSegmentFromClosedSurfaceRepresentation(
                source.GetOutput(), "Ball", (0.0, 1.0, 0.0)
            )
            display = segmentation.GetDisplayNode()
            display.SetSegmentOverrideColor(segment_id, 1.0, 0.0, 0.0)
            display.SetOpacity(0.5)
            matrix = vtk.vtkMatrix4x4()
            matrix.SetElement(0, 0, -1)
            mirror.SetMatrixTransformToParent(matrix)
            segmentation.SetAndObserveTransformNodeID(mirror.GetID())
            # A folder's opacity counts, and its color once it applies it.
            hierarchy = scene.GetSubjectHierarchyNode()
            folder = hierarchy.CreateFolderItem(hierarchy.GetSceneItemID(), "Folder")
            hierarchy.SetItemParent(hierarchy.GetItemByDataNode(segmentation), folder)
            look = scene.AddNewNodeByClass("vtkMRMLFolderDisplayNode")
            hierarchy.SetItemDataNode(folder, look)
            look.SetOpacity(0.5)
            look.SetColor(0.0, 0.0, 1.0)
            look.SetApplyDisplayPropertiesOnBranch(True)
            with tempfile.TemporaryDirectory() as temporary:
                snapshot = capture_segment(segmentation, segment_id, Path(temporary))
                shown = json.loads(snapshot.read_text(encoding="utf-8"))["display"]
            folders = slicer.vtkMRMLFolderDisplayNode
            self.assertEqual(shown["color"], [0.0, 0.0, 1.0])
            self.assertAlmostEqual(
                shown["opacity"], 0.5 * folders.GetHierarchyOpacity(segmentation)
            )
            hierarchy.SetItemParent(
                hierarchy.GetItemByDataNode(segmentation), hierarchy.GetSceneItemID()
            )
            hierarchy.RemoveItem(folder)
            with tempfile.TemporaryDirectory() as temporary:
                snapshot = capture_segment(segmentation, segment_id, Path(temporary))
                shown = json.loads(snapshot.read_text(encoding="utf-8"))["display"]
                reader = vtk.vtkXMLPolyDataReader()
                reader.SetFileName(str(snapshot.parent / "model.vtp"))
                reader.Update()
            self.assertEqual(shown["color"], [1.0, 0.0, 0.0])
            self.assertAlmostEqual(shown["opacity"], 0.5)
            surface = reader.GetOutput()
            center = np.array(surface.GetCenter())
            np.testing.assert_allclose(center, (-30, 0, 0), atol=0.05)
            for index in range(surface.GetNumberOfCells()):
                points = surface.GetCell(index).GetPoints()
                a, b, c = (np.array(points.GetPoint(i)) for i in range(3))
                self.assertGreater(np.dot(np.cross(b - a, c - a), a - center), 0)
        finally:
            display = segmentation.GetDisplayNode()
            scene.RemoveNode(segmentation)
            if display:
                scene.RemoveNode(display)
            scene.RemoveNode(mirror)

    def test_sequences_are_kept(self) -> None:
        """Capture all frames without changing the items of a sequence, and
        refuse what cannot be stepped through."""
        import json

        scene = slicer.mrmlScene
        before = {scene.GetNthNode(i).GetID() for i in range(scene.GetNumberOfNodes())}
        try:
            step = slicer.vtkMRMLLinearTransformNode()
            sequences = []
            for name, items in (("Full", "0123"), ("Sparse", "02"), ("Other", "01")):
                sequence = scene.AddNewNodeByClass("vtkMRMLSequenceNode", name)
                for item in items:
                    sequence.SetDataNodeAtValue(step, item)
                sequences.append(sequence)
            full, sparse, other = sequences
            browser = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Browser")
            browser.SetAndObserveMasterSequenceNodeID(full.GetID())
            browser.AddSynchronizedSequenceNodeID(sparse.GetID())
            browser.SetSaveChanges(sparse, True)
            source = vtk.vtkSphereSource()
            source.Update()
            segments = scene.AddNewNodeByClass("vtkMRMLSequenceNode", "Segments")
            for item in "0123":
                segmentation = slicer.vtkMRMLSegmentationNode()
                segmentation.AddSegmentFromClosedSurfaceRepresentation(
                    source.GetOutput(), f"Segment {item}", (1.0, 0.0, 0.0)
                )
                segments.SetDataNodeAtValue(segmentation, item)
            browser.AddSynchronizedSequenceNodeID(segments.GetID())
            browser.SetSaveChanges(segments, True)

            def stored() -> list[str]:
                return [
                    segmentation.GetNthSegment(0).GetName()
                    if segmentation.GetNumberOfSegments() == 1 else "none"
                    for segmentation in (
                        segments.GetNthDataNode(i).GetSegmentation() for i in range(4)
                    )
                ]

            second = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Second")
            second.SetAndObserveMasterSequenceNodeID(other.GetID())
            model = scene.AddNewNodeByClass("vtkMRMLModelNode", "Moving")
            model.SetAndObservePolyData(source.GetOutput())
            model.CreateDefaultDisplayNodes()
            motion = browser.GetProxyNode(full)
            model.SetAndObserveTransformNodeID(motion.GetID())
            count = sparse.GetNumberOfDataNodes()
            logic = MONAIPhysioLogic()

            def problems() -> list[str]:
                with tempfile.TemporaryDirectory() as temporary:
                    return logic.capture_objects(
                        [("Moving", model, lambda d: capture_model(model, d))],
                        Path(temporary),
                    )[1]

            self.assertEqual(problems(), [])
            self.assertEqual(sparse.GetNumberOfDataNodes(), count)
            self.assertEqual(stored(), [f"Segment {i}" for i in range(4)])

            # A gap repeats the item before it, and an edit that no sequence saves
            # is converted and kept.
            def shift(node: Any, x: float) -> None:
                matrix = vtk.vtkMatrix4x4()
                matrix.SetElement(0, 3, x)
                node.SetMatrixTransformToParent(matrix)

            shift(sparse.GetNthDataNode(1), 20.0)
            shift(motion, 3.0)
            motion.SetAndObserveTransformNodeID(browser.GetProxyNode(sparse).GetID())
            with tempfile.TemporaryDirectory() as temporary:
                (snapshot,), _ = logic.capture_objects(
                    [("Moving", model, lambda d: capture_model(model, d))],
                    Path(temporary),
                )
                centers = []
                for frame in json.loads(snapshot.read_text(encoding="utf-8"))["frames"]:
                    reader = vtk.vtkXMLPolyDataReader()
                    reader.SetFileName(str(Path(frame["snapshot"]).parent / "model.vtp"))
                    reader.Update()
                    centers.append(round(reader.GetOutput().GetCenter()[0]))
            self.assertEqual(centers, [3, 0, 20, 20])
            self.assertEqual(sparse.GetNumberOfDataNodes(), count)
            matrix = vtk.vtkMatrix4x4()
            motion.GetMatrixTransformToParent(matrix)
            self.assertEqual(matrix.GetElement(0, 3), 3.0)

            # The look of segments survives, also when their sequence is not saved.
            browser.SetSaveChanges(segments, False)
            balls = scene.AddNewNodeByClass("vtkMRMLSequenceNode", "Balls")
            for item in "0123":
                ball = slicer.vtkMRMLSegmentationNode()
                ball.AddSegmentFromClosedSurfaceRepresentation(
                    source.GetOutput(), "Ball", (1.0, 0.0, 0.0), "ball"
                )
                balls.SetDataNodeAtValue(ball, item)
            browser.AddSynchronizedSequenceNodeID(balls.GetID())
            slicer.app.processEvents()
            proxy = browser.GetProxyNode(balls)
            proxy.CreateDefaultDisplayNodes()
            look = proxy.GetDisplayNode()
            look.SetSegmentOverrideColor("ball", 0.0, 1.0, 0.0)
            look.SetSegmentOpacity3D("ball", 0.25)
            with tempfile.TemporaryDirectory() as temporary:
                (snapshot,), _ = logic.capture_objects(
                    [("Ball", proxy, lambda d: capture_segment(proxy, "ball", d))],
                    Path(temporary),
                )
                for frame in json.loads(snapshot.read_text(encoding="utf-8"))["frames"]:
                    shown = json.loads(
                        Path(frame["snapshot"]).read_text(encoding="utf-8")
                    )["display"]
                    self.assertEqual(shown["color"], [0.0, 1.0, 0.0])
                    self.assertAlmostEqual(shown["opacity"], 0.25)
            self.assertAlmostEqual(look.GetSegmentOpacity3D("ball"), 0.25)
            self.assertEqual(list(look.GetSegmentColor("ball")), [0.0, 1.0, 0.0])

            # Also if the sequence is saved, but a frame lacks the segment.
            balls.GetNthDataNode(2).GetSegmentation().RemoveAllSegments()
            browser.SetSaveChanges(balls, True)
            look.SetSegmentOpacity3D("ball", 0.25)
            problems()
            self.assertAlmostEqual(look.GetSegmentOpacity3D("ball"), 0.25)
            still = browser.GetProxyNode(sparse)
            self.assertIs(logic.sequence_browser(still), browser)
            browser.SetPlayback(sparse, False)
            self.assertIsNone(logic.sequence_browser(still))
            browser.SetPlayback(sparse, True)
            browser.SetPlaybackRateFps(0.0)
            self.assertIn("playback rate", problems()[0])
            browser.SetPlaybackRateFps(4.0)
            browser.SetRecordingActive(True)
            self.assertIn("is recording", problems()[0])
            browser.SetRecordingActive(False)
            motion.SetAndObserveTransformNodeID(second.GetProxyNode(other).GetID())
            self.assertIn("Several sequence browsers", problems()[0])
        finally:
            added = [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]
            for node in added:
                if node.GetID() not in before and scene.IsNodePresent(node):
                    scene.RemoveNode(node)

    def test_frames_that_show_nothing(self) -> None:
        """Hide a model in the frames in which it has no points or no cells, as
        streamlines of a flow at rest have, instead of leaving it out."""
        import json

        scene = slicer.mrmlScene
        before = {scene.GetNthNode(i).GetID() for i in range(scene.GetNumberOfNodes())}
        try:
            ball = vtk.vtkSphereSource()
            ball.Update()
            seeds = vtk.vtkPolyData()
            seeds.SetPoints(ball.GetOutput().GetPoints())
            sequence = scene.AddNewNodeByClass("vtkMRMLSequenceNode", "Lines")
            for item, shape in enumerate(
                (vtk.vtkPolyData(), seeds, ball.GetOutput(), seeds)
            ):
                model = slicer.vtkMRMLModelNode()
                model.SetAndObservePolyData(shape)
                sequence.SetDataNodeAtValue(model, str(item))
            browser = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Browser")
            browser.SetAndObserveMasterSequenceNodeID(sequence.GetID())
            proxy = browser.GetProxyNode(sequence)
            proxy.CreateDefaultDisplayNodes()
            logic = MONAIPhysioLogic()
            objects = [("Lines", proxy, lambda d: capture_model(proxy, d))]
            for shown in range(4):
                browser.SetSelectedItemNumber(shown)
                self.assertIn(proxy, logic.visible_models())
                with tempfile.TemporaryDirectory() as temporary:
                    (snapshot,), problems = logic.capture_objects(
                        objects, Path(temporary)
                    )
                    frames = json.loads(snapshot.read_text(encoding="utf-8"))["frames"]
                self.assertEqual(problems, [])
                self.assertEqual(
                    [frame["hidden"] for frame in frames], [True, True, False, True]
                )
            with tempfile.TemporaryDirectory() as temporary:
                snapshots, problems = logic.capture_objects(
                    objects, Path(temporary), all_frames=False
                )
            self.assertEqual(snapshots, [])
            self.assertEqual(problems, ["Skipped 'Lines': it shows nothing."])
        finally:
            added = [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]
            for node in added:
                if node.GetID() not in before and scene.IsNodePresent(node):
                    scene.RemoveNode(node)

    def test_drawings_follow_their_field(self) -> None:
        """Convert what is drawn of a field as it is at each frame, also while the
        sequence plays, and leave nothing to draw that would look like new input."""
        import json
        import time

        import SimpleITK as sitk

        from MONAIPhysioLib import fields

        scene = slicer.mrmlScene
        before = {scene.GetNthNode(i).GetID() for i in range(scene.GetNumberOfNodes())}
        try:
            flow, _ = self._moving_field((1.0, 2.0, 3.0, 4.0))
            browser = MONAIPhysioLogic.sequence_browser(flow)
            lines = scene.AddNewNodeByClass("vtkMRMLModelNode", "Lines")
            lines.SetNodeReferenceID(fields.DRAWN_FROM, flow.GetID())

            def draw(*args: Any) -> None:
                time.sleep(0.03)  # Longer than a frame of the playback.
                ball = vtk.vtkSphereSource()
                ball.SetCenter(10.0 * browser.GetSelectedItemNumber(), 0.0, 0.0)
                ball.Update()
                lines.SetAndObservePolyData(ball.GetOutput())

            lines.AddObserver(fields.REDRAW, draw)
            draw()
            lines.CreateDefaultDisplayNodes()
            browser.SetPlaybackRateFps(50.0)
            browser.SetSelectedItemNumber(0)
            browser.SetPlaybackActive(True)
            deadline = time.time() + 5.0
            while browser.GetSelectedItemNumber() == 0 and time.time() < deadline:
                slicer.app.processEvents()
            shown = browser.GetSelectedItemNumber()
            self.assertNotEqual(shown, 0)  # It plays.
            logic = MONAIPhysioLogic()
            with tempfile.TemporaryDirectory() as temporary:
                (drawn, field), problems = logic.capture_objects(
                    [("Lines", lines, partial(logic.capture, lines)),
                     ("Flow", flow, partial(fields.capture_field, flow))],
                    Path(temporary),
                )
                metadata = json.loads(drawn.read_text(encoding="utf-8"))
                centers = []
                for frame in metadata["frames"]:
                    reader = vtk.vtkXMLPolyDataReader()
                    reader.SetFileName(str(Path(frame["snapshot"]).parent / "model.vtp"))
                    reader.Update()
                    centers.append(round(reader.GetOutput().GetCenter()[0]))
                lengths = [
                    sitk.ReadImage(
                        str(Path(frame["snapshot"]).parent / "field.mha")
                    ).GetPixel(1, 1, 1)[2]
                    for frame in json.loads(field.read_text(encoding="utf-8"))["frames"]
                ]
            self.assertEqual(problems, [])
            self.assertEqual(centers, [0, 10, 20, 30])
            self.assertEqual(lengths, [1.0, 2.0, 3.0, 4.0])
            self.assertTrue(metadata["drawing"])
            self.assertTrue(browser.GetPlaybackActive())
            self.assertEqual(browser.GetSelectedItemNumber(), shown)
            self.assertEqual(round(lines.GetPolyData().GetCenter()[0]), 10 * shown)
        finally:
            for browser in slicer.util.getNodesByClass("vtkMRMLSequenceBrowserNode"):
                if browser.GetID() not in before:
                    browser.SetPlaybackActive(False)
            added = [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]
            for node in added:
                if node.GetID() not in before and scene.IsNodePresent(node):
                    scene.RemoveNode(node)

    @staticmethod
    def _moving_field(lengths: tuple[float, ...]) -> tuple[Any, Any]:
        """The shown transform, and the sequence, of a field of vectors with a length
        [mm] for each item. The transform of a length of 0 is the identity."""
        scene = slicer.mrmlScene
        sequence = scene.AddNewNodeByClass("vtkMRMLSequenceNode", "Fields")
        for item, length in enumerate(lengths):
            transform = vtk.vtkTransform()
            if length:
                vectors = vtk.vtkImageData()
                vectors.SetDimensions(3, 3, 3)
                vectors.AllocateScalars(vtk.VTK_DOUBLE, 3)
                vectors.GetPointData().GetScalars().Fill(length)
                transform = slicer.vtkOrientedGridTransform()
                transform.SetDisplacementGridData(vectors)
            node = slicer.vtkMRMLTransformNode()
            node.SetAndObserveTransformToParent(transform)
            sequence.SetDataNodeAtValue(node, str(item))
        browser = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Browser")
        browser.SetAndObserveMasterSequenceNodeID(sequence.GetID())
        return browser.GetProxyNode(sequence), sequence

    def test_field_that_rests_in_some_frames(self) -> None:
        """Convert a motion whose reference frame has the identity, whichever of its
        frames is shown, but no sequence of linear transforms."""
        import json

        from MONAIPhysioLib import fields

        scene = slicer.mrmlScene
        before = {scene.GetNthNode(i).GetID() for i in range(scene.GetNumberOfNodes())}
        try:
            motion, _ = self._moving_field((0.0, 2.0, 0.0))
            still, _ = self._moving_field((0.0, 0.0))
            logic = MONAIPhysioLogic()
            objects = [("Motion", motion, partial(fields.capture_field, motion))]
            for shown in range(3):
                logic.sequence_browser(motion).SetSelectedItemNumber(shown)
                self.assertIn(motion, logic.nonlinear_transforms())
                self.assertNotIn(still, logic.nonlinear_transforms())
                with tempfile.TemporaryDirectory() as temporary:
                    (snapshot,), problems = logic.capture_objects(
                        objects, Path(temporary)
                    )
                    frames = json.loads(snapshot.read_text(encoding="utf-8"))["frames"]
                self.assertEqual(problems, [])
                self.assertEqual([f["hidden"] for f in frames], [True, False, True])
        finally:
            added = [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]
            for node in added:
                if node.GetID() not in before and scene.IsNodePresent(node):
                    scene.RemoveNode(node)

    def test_panel(self) -> None:
        """The choice for flow and motion reaches the export, and AutoRun sees a
        transform change."""
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        panel = slicer.util.getModuleWidget("MONAIPhysioUSDViewer")
        chosen = panel.fields.currentIndex
        try:
            for kind in ("surfaces", "fields"):
                panel.fields.currentIndex = panel.fields.findData(kind)
                self.assertEqual(panel.helper.write_fields, kind == "fields")
        finally:
            panel.fields.currentIndex = chosen
        # A second click while the scene is captured starts nothing.
        helper = panel.helper
        with patch.object(helper, "work", Mock()), patch.object(
            helper, "_chosen_objects"
        ) as choose:
            helper.run(Path("unused.usd"), quiet=True)
        choose.assert_not_called()
        all_frames = helper.all_frames.checked
        try:
            for frames in (True, False):
                helper.all_frames.checked = frames
                with patch.object(helper, "mesh_type", "surface"), patch.object(
                    helper, "_chosen_objects", side_effect=ValueError("A test.")
                ) as choose:
                    helper.run(Path("unused.usd"), quiet=True)
                choose.assert_called_once_with(frames)
        finally:
            helper.all_frames.checked = all_frames
        seen: list[Any] = []
        watcher = SimpleNamespace(
            observations=[], _input_changed=lambda caller, event: seen.append(caller)
        )
        transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTransformNode")
        try:
            MONAIPhysioUSDViewerWidget._observe_nodes(watcher)
            transform.SetAndObserveTransformToParent(slicer.vtkOrientedGridTransform())
            self.assertIn(transform, seen)
        finally:
            MONAIPhysioUSDViewerWidget._unobserve(watcher)
            slicer.mrmlScene.RemoveNode(transform)

    def test_lines_become_tubes(self) -> None:
        """Convert lines, which USD would draw without a width that suits them."""
        line = vtk.vtkLineSource()
        line.SetPoint1(0.0, 0.0, 0.0)
        line.SetPoint2(10.0, 0.0, 0.0)
        line.Update()
        model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", "Line")
        try:
            model.SetAndObservePolyData(line.GetOutput())
            model.CreateDefaultDisplayNodes()
            with tempfile.TemporaryDirectory() as temporary:
                capture_model(model, Path(temporary))
                reader = vtk.vtkXMLPolyDataReader()
                reader.SetFileName(str(Path(temporary) / "model.vtp"))
                reader.Update()
            bounds = reader.GetOutput().GetBounds()
            for value, expected in zip(bounds, (0.0, 10.0, -0.3, 0.3, -0.3, 0.3)):
                self.assertAlmostEqual(value, expected, places=5)
        finally:
            display = model.GetDisplayNode()
            slicer.mrmlScene.RemoveNode(model)
            slicer.mrmlScene.RemoveNode(display)

    def test_scene_capture(self) -> None:
        """Capture a segment, a moved volume, and a model whose transform a
        sequence changes, and leave the scene as it was."""
        import json

        import numpy as np

        scene = slicer.mrmlScene
        before = {scene.GetNthNode(i).GetID() for i in range(scene.GetNumberOfNodes())}
        try:
            volume = scene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Image")
            array = np.zeros((20, 20, 20), np.int32)
            array[5:15, 5:15, 5:15] = 1
            slicer.util.updateVolumeFromArray(volume, array)
            volume.CreateDefaultDisplayNodes()
            volume.SetSpacing(1, 2, 3)
            labels = scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "Labels")
            slicer.util.updateVolumeFromArray(labels, array.astype(np.uint8))
            segmentation = scene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Segments")
            segmentation.CreateDefaultDisplayNodes()
            slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(
                labels, segmentation
            )
            source = vtk.vtkSphereSource()
            source.Update()
            model = scene.AddNewNodeByClass("vtkMRMLModelNode", "Moving")
            model.SetAndObservePolyData(source.GetOutput())
            model.CreateDefaultDisplayNodes()

            sequence = scene.AddNewNodeByClass("vtkMRMLSequenceNode", "Motion")
            shift = vtk.vtkMatrix4x4()
            step = slicer.vtkMRMLLinearTransformNode()
            for frame in range(3):
                shift.SetElement(0, 3, 10.0 * frame)
                step.SetMatrixTransformToParent(shift)
                sequence.SetDataNodeAtValue(step, str(frame))
            browser = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Browser")
            browser.SetAndObserveMasterSequenceNodeID(sequence.GetID())
            browser.SetPlaybackRateFps(4.0)
            browser.SetSelectedItemNumber(1)
            motion = browser.GetProxyNode(sequence)
            model.SetAndObserveTransformNodeID(motion.GetID())
            volume.SetAndObserveTransformNodeID(motion.GetID())

            logic = MONAIPhysioLogic()
            self.assertIs(logic.sequence_browser(model), browser)
            self.assertIsNone(logic.sequence_browser(segmentation))
            ((node, segment_id),) = [
                s for s in logic.visible_segments() if s[0] is segmentation
            ]
            with tempfile.TemporaryDirectory() as temporary:
                snapshots, problems = logic.capture_objects([
                    ("Moving", model, lambda d: capture_model(model, d)),
                    ("Segment", node, lambda d: capture_segment(node, segment_id, d)),
                    ("Image", volume, lambda d: capture_volume(volume, d)),
                    ("Bad", model, lambda d: capture_model(None, d)),
                ], Path(temporary))
                self.assertEqual(len(problems), 1)
                self.assertIn("Skipped 'Bad'", problems[0])
                moving, segment, image = [
                    json.loads(s.read_text(encoding="utf-8")) for s in snapshots
                ]
                self.assertEqual(
                    [f["time_s"] for f in moving["frames"]], [0.0, 0.25, 0.5]
                )
                self.assertNotIn("frames", segment)
                reader = vtk.vtkXMLPolyDataReader()
                centers = []
                for frame in moving["frames"]:
                    reader.SetFileName(str(Path(frame["snapshot"]).parent / "model.vtp"))
                    reader.Update()
                    centers.append(reader.GetOutput().GetCenter()[0])
                np.testing.assert_allclose(np.diff(centers), 10.0, atol=1e-4)
                last = Path(image["frames"][2]["snapshot"]).parent / "volume.mha"
                loaded = slicer.util.loadVolume(str(last))
                np.testing.assert_allclose(loaded.GetOrigin(), (20.0, 0.0, 0.0))
                np.testing.assert_allclose(loaded.GetSpacing(), (1.0, 2.0, 3.0))
                np.testing.assert_array_equal(slicer.util.arrayFromVolume(loaded), array)
            self.assertEqual(browser.GetSelectedItemNumber(), 1)
            self.assertFalse(
                segmentation.GetSegmentation().ContainsRepresentation("Closed surface")
            )
        finally:
            added = [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]
            for node in added:
                if node.GetID() not in before and scene.IsNodePresent(node):
                    scene.RemoveNode(node)

    def test_field_capture(self) -> None:
        """Capture transforms as fields that move points as Slicer moves them, and
        as the arrows and contours that it draws."""
        import json

        import numpy as np
        import SimpleITK as sitk
        from vtk.util.numpy_support import numpy_to_vtk

        from MONAIPhysioLib import fields

        scene = slicer.mrmlScene
        before = {scene.GetNthNode(i).GetID() for i in range(scene.GetNumberOfNodes())}
        flip = np.array([-1.0, -1.0, 1.0])

        def lattice(size: tuple[int, int, int], spacing: Any, scale: float) -> Any:
            """Smooth vectors [mm] on a grid that does not start at the origin."""
            image = vtk.vtkImageData()
            image.SetDimensions(*size)
            image.SetSpacing(*spacing)
            image.SetOrigin(-20.0, 5.0, 10.0)
            k, j, i = np.indices(size[::-1]).reshape(3, -1)
            vectors = scale * np.stack(
                [np.sin(0.5 * i), np.cos(0.4 * j), np.sin(0.3 * (k + i))], axis=1
            )
            image.GetPointData().SetScalars(numpy_to_vtk(vectors, deep=True))
            return image

        turn = vtk.vtkMatrix4x4()
        for row, values in enumerate(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0, 0, 1.0))):
            for column, value in enumerate(values):
                turn.SetElement(row, column, value)
        # Mirrors, shears and scales.
        above = vtk.vtkMatrix4x4()
        for row, values in enumerate(
            ((-1.0, 0.3, 0.0, 12.0), (0.0, 1.2, 0.1, -7.0), (0.2, 0.0, 0.9, 3.0))
        ):
            for column, value in enumerate(values):
                above.SetElement(row, column, value)
        try:
            parent = scene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "Above")
            parent.SetMatrixTransformToParent(above)
            grid = slicer.vtkOrientedGridTransform()
            grid.SetDisplacementGridData(lattice((9, 8, 7), (4.0, 5.0, 6.0), 1.5))
            grid.SetGridDirectionMatrix(turn)
            grid.SetDisplacementScale(1.7)
            grid.SetDisplacementShift(0.4)
            inverse = slicer.vtkOrientedGridTransform()
            inverse.SetDisplacementGridData(lattice((9, 8, 7), (4.0, 5.0, 6.0), 1.5))
            inverse.Inverse()
            spline = slicer.vtkOrientedBSplineTransform()
            spline.SetCoefficientData(lattice((8, 7, 6), (9.0, 8.0, 10.0), 3.0))
            nodes = {}
            for name, transform in (
                ("Grid", grid), ("Inverse", inverse), ("Spline", spline),
            ):
                kind = "BSpline" if name == "Spline" else "Grid"
                nodes[name] = scene.AddNewNodeByClass(f"vtkMRML{kind}TransformNode", name)
                nodes[name].SetAndObserveTransformToParent(transform)
                nodes[name].SetAndObserveTransformNodeID(parent.GetID())
            for name, node in nodes.items():
                with tempfile.TemporaryDirectory() as temporary:
                    snapshot = fields.capture_field(node, Path(temporary))
                    metadata = json.loads(snapshot.read_text(encoding="utf-8"))
                    field = sitk.ReadImage(str(snapshot.parent / metadata["field"]))
                self.assertEqual(
                    (metadata["quantity"], metadata["factor"], metadata["shown"]),
                    ("displacement", 1e-3, False),
                )
                self.assertIn(node, MONAIPhysioLogic.nonlinear_transforms())
                to_world, from_world = vtk.vtkGeneralTransform(), vtk.vtkGeneralTransform()
                node.GetTransformToWorld(to_world)
                parent.GetTransformFromWorld(from_world)
                rng = np.random.default_rng(0)
                for index in rng.integers(0, field.GetSize(), (40, 3)).tolist():
                    place = np.array(field.TransformIndexToPhysicalPoint(index)) * flip
                    moved = to_world.TransformPoint(from_world.TransformPoint(place))
                    np.testing.assert_allclose(
                        np.array(field.GetPixel(*index)) * flip, moved - place,
                        atol=2e-3, err_msg=name,
                    )
            # A velocity, which its transform holds as millimeters per frame.
            nodes["Grid"].SetAttribute(fields.QUANTITY, "velocity")
            nodes["Grid"].SetAttribute(fields.FRAME_INTERVAL, "0.05")
            with tempfile.TemporaryDirectory() as temporary:
                snapshot = fields.capture_field(nodes["Grid"], Path(temporary))
                metadata = json.loads(snapshot.read_text(encoding="utf-8"))
            self.assertEqual(metadata["quantity"], "velocity")
            self.assertAlmostEqual(metadata["factor"], 0.02)

            # Slicer draws the whole motion to the world, with that of the parent.
            node = nodes["Grid"]
            node.SetAndObserveTransformNodeID(None)
            # Without a region it draws nothing.
            self.assertEqual(fields.shown_displays(node), [])
            node.CreateDefaultDisplayNodes()
            display = node.GetDisplayNode()
            self.assertEqual(fields.shown_displays(node), [])
            region = scene.AddNewNodeByClass("vtkMRMLMarkupsROINode", "Region")
            region.SetSize(60.0, 60.0, 60.0)
            region.SetCenter(-37.0, 21.0, 28.0)
            display.SetAndObserveRegionNode(region)
            display.SetVisibility(True)
            display.SetVisibility3D(True)
            self.assertEqual(fields.shown_displays(node), [display])
            for mode, kind in (
                (display.VIS_MODE_GLYPH, "arrows"), (display.VIS_MODE_GRID, "grid"),
                (display.VIS_MODE_CONTOUR, "contours"),
            ):
                display.SetVisualizationMode(mode)
                display.SetContourLevelsMmFromString("1.5")
                self.assertEqual(fields.drawing_name(node, display), f"Grid {kind}")
                with tempfile.TemporaryDirectory() as temporary:
                    snapshot = fields.capture_transform_display(
                        node, display, Path(temporary)
                    )
                    metadata = json.loads(snapshot.read_text(encoding="utf-8"))
                    reader = vtk.vtkXMLPolyDataReader()
                    reader.SetFileName(str(snapshot.parent / metadata["mesh"]))
                    reader.Update()
                drawn = reader.GetOutput()
                self.assertGreater(drawn.GetNumberOfPolys(), 0)
                self.assertTrue(metadata["drawing"])
                self.assertEqual(metadata["color_by"], "speed_m_s")
                self.assertEqual(len(metadata["rgba"]), drawn.GetNumberOfPoints())
                if kind == "contours":
                    low, high = drawn.GetPointData().GetArray("speed_m_s").GetRange()
                    self.assertAlmostEqual(low, 1.5 * 0.02, places=5)
                    self.assertAlmostEqual(high, 1.5 * 0.02, places=5)

            # What has no grid of its own, or is moved by a nonlinear one, is refused.
            points = [vtk.vtkPoints(), vtk.vtkPoints()]
            for x, y, z in ((0, 0, 0), (9, 0, 0), (0, 9, 0), (0, 0, 9), (9, 9, 9)):
                points[0].InsertNextPoint(x, y, z)
                points[1].InsertNextPoint(x + 0.1 * y, y, z + 0.02 * x * y)
            plate = vtk.vtkThinPlateSplineTransform()
            plate.SetSourceLandmarks(points[0])
            plate.SetTargetLandmarks(points[1])
            plate.SetBasisToR()
            general = scene.AddNewNodeByClass("vtkMRMLTransformNode", "Plate")
            general.SetAndObserveTransformToParent(plate)
            empty = scene.AddNewNodeByClass("vtkMRMLGridTransformNode", "Empty")
            nodes["Spline"].SetAndObserveTransformNodeID(node.GetID())
            with tempfile.TemporaryDirectory() as temporary:
                for refused, reason in (
                    (general, "no grid of its own"), (empty, "two points or more"),
                    (nodes["Spline"], "nonlinear"),
                ):
                    with self.assertRaisesRegex(ValueError, reason):
                        fields.capture_field(refused, Path(temporary))
        finally:
            added = [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]
            for node in added:
                if node.GetID() not in before and scene.IsNodePresent(node):
                    scene.RemoveNode(node)

    def test_fields_or_drawings(self) -> None:
        """Convert a flow once: as its fields, or as what Slicer draws of it."""
        from types import SimpleNamespace

        from MONAIPhysioLib import fields

        scene = slicer.mrmlScene
        before = {scene.GetNthNode(i).GetID() for i in range(scene.GetNumberOfNodes())}
        try:
            mesh = vtk.vtkUnstructuredGrid()
            points = vtk.vtkPoints()
            for corner in ((0, 0, 0), (9, 0, 0), (0, 8, 0), (0, 0, 7)):
                points.InsertNextPoint(*corner)
            mesh.SetPoints(points)
            mesh.InsertNextCell(vtk.VTK_TETRA, 4, (0, 1, 2, 3))
            velocity = vtk.vtkFloatArray()
            velocity.SetName("velocity_m_s")
            velocity.SetNumberOfComponents(3)
            velocity.SetNumberOfTuples(4)
            velocity.Fill(1.0)
            mesh.GetPointData().AddArray(velocity)
            ball = vtk.vtkSphereSource()
            ball.Update()
            models = {}
            for name, shape in (
                ("Lumen", mesh), ("Wall", ball.GetOutput()), ("Lines", ball.GetOutput()),
            ):
                models[name] = scene.AddNewNodeByClass("vtkMRMLModelNode", name)
                models[name].SetAndObserveMesh(shape)
                models[name].CreateDefaultDisplayNodes()
            transforms = {}
            for name in ("Flow", "Motion"):
                vectors = vtk.vtkImageData()
                vectors.SetDimensions(3, 3, 3)
                vectors.AllocateScalars(vtk.VTK_DOUBLE, 3)
                vectors.GetPointData().GetScalars().Fill(1.0)
                grid = slicer.vtkOrientedGridTransform()
                grid.SetDisplacementGridData(vectors)
                transforms[name] = scene.AddNewNodeByClass("vtkMRMLGridTransformNode", name)
                transforms[name].SetAndObserveTransformToParent(grid)
            transforms["Flow"].SetNodeReferenceID(
                fields.SAMPLED_FROM, models["Lumen"].GetID()
            )
            models["Lines"].SetNodeReferenceID(
                fields.DRAWN_FROM, transforms["Flow"].GetID()
            )
            transforms["Flow"].CreateDefaultDisplayNodes()
            display = transforms["Flow"].GetDisplayNode()
            display.SetAndObserveRegionNode(models["Lumen"])
            display.SetVisibility(True)
            display.SetVisibility3D(True)
            display.SetVisualizationMode(display.VIS_MODE_GLYPH)

            def chosen(
                write_fields: bool, model: Any = None, all_frames: bool = True
            ) -> list[tuple[str, str]]:
                """The name of each of the test's objects, and what captures it."""
                panel = SimpleNamespace(
                    logic=MONAIPhysioLogic(), write_fields=write_fields,
                    export_all=SimpleNamespace(checked=model is None),
                    model=SimpleNamespace(currentNode=lambda: model),
                    volumes=SimpleNamespace(checked=False),
                )
                objects = MONAIPhysioHelper._chosen_objects(panel, all_frames)
                return sorted(
                    (name, capture.func.__name__) for name, node, capture in objects
                    if node.GetID() not in before
                )

            surfaces = [("Lumen", "capture"), ("Wall", "capture")]
            lumen = ("Lumen (field)", "capture_tetrahedra")
            flow = ("Flow (field)", "capture_field")
            motion = ("Motion (field)", "capture_field")
            self.assertEqual(chosen(True), sorted([*surfaces, lumen, motion]))
            self.assertEqual(
                chosen(False),
                sorted([
                    *surfaces, ("Lines", "capture"),
                    ("Flow arrows", "capture_transform_display"),
                ]),
            )
            # The resampled field is what there is of the flow if its source cannot
            # be captured,
            models["Lumen"].SetAndObserveTransformNodeID(transforms["Motion"].GetID())
            self.assertEqual(chosen(True), sorted([*surfaces, lumen, flow, motion]))
            # also if the transform is so in another frame,
            bends, _ = self._moving_field((0.0, 1.0))
            above = ("Fields (field)", "capture_field")
            models["Lumen"].SetAndObserveTransformNodeID(bends.GetID())
            self.assertEqual(
                chosen(True), sorted([*surfaces, lumen, flow, motion, above])
            )
            once = sorted([*surfaces, lumen, motion, above])
            self.assertEqual(chosen(True, all_frames=False), once)
            # or if several sequence browsers move it,
            moved, _ = self._moving_field((0.0, 0.0))
            again, _ = self._moving_field((0.0, 0.0))
            again.SetAndObserveTransformNodeID(moved.GetID())
            models["Lumen"].SetAndObserveTransformNodeID(moved.GetID())
            self.assertEqual(chosen(True), once)
            models["Lumen"].SetAndObserveTransformNodeID(again.GetID())
            self.assertEqual(
                chosen(True), sorted([*surfaces, lumen, flow, motion, above])
            )
            self.assertEqual(chosen(True, all_frames=False), once)
            models["Lumen"].SetAndObserveTransformNodeID(None)
            # Its browser would make it anew.
            scene.RemoveNode(MONAIPhysioLogic.sequence_browser(bends))
            scene.RemoveNode(bends)
            # has no tetrahedra in some frames,
            sequence = scene.AddNewNodeByClass("vtkMRMLSequenceNode", "Lumens")
            for item, shape in enumerate((mesh, vtk.vtkUnstructuredGrid())):
                state = slicer.vtkMRMLModelNode()
                state.SetAndObserveMesh(shape)
                sequence.SetDataNodeAtValue(state, str(item))
            browser = scene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "Browser")
            browser.SetAndObserveMasterSequenceNodeID(sequence.GetID())
            moving = browser.GetProxyNode(sequence)
            moving.CreateDefaultDisplayNodes()
            transforms["Flow"].SetNodeReferenceID(fields.SAMPLED_FROM, moving.GetID())
            for item in range(2):
                browser.SetSelectedItemNumber(item)
                self.assertEqual(
                    chosen(True),
                    sorted([
                        *surfaces, lumen, ("Lumens", "capture"),
                        ("Lumens (field)", "capture_tetrahedra"), flow, motion,
                    ]),
                )
            with tempfile.TemporaryDirectory() as temporary:
                _, problems = MONAIPhysioLogic().capture_objects(
                    [("Lumens (field)", moving,
                      partial(fields.capture_tetrahedra, moving))], Path(temporary),
                )
            self.assertIn("in some frames", problems[0])
            moving.GetDisplayNode().SetVisibility(False)
            transforms["Flow"].SetNodeReferenceID(
                fields.SAMPLED_FROM, models["Lumen"].GetID()
            )
            # or is hidden.
            models["Lumen"].GetDisplayNode().SetVisibility(False)
            self.assertEqual(chosen(True), sorted([flow, motion, ("Wall", "capture")]))
            self.assertEqual(chosen(True, models["Lumen"]), [surfaces[0], lumen])
            self.assertEqual(chosen(False, models["Lumen"]), [surfaces[0]])
            self.assertEqual(chosen(True, models["Lines"]), [("Lines", "capture")])
        finally:
            added = [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]
            for node in added:
                if node.GetID() not in before and scene.IsNodePresent(node):
                    scene.RemoveNode(node)

    def test_tetrahedra_capture(self) -> None:
        """Capture a mirrored tetrahedral model with its fields and its surface."""
        import json

        import numpy as np
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

        from MONAIPhysioLib import fields

        scene = slicer.mrmlScene
        model = scene.AddNewNodeByClass("vtkMRMLModelNode", "Lumen")
        mirror = scene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        try:
            mesh = vtk.vtkUnstructuredGrid()
            points = vtk.vtkPoints()
            corners = np.array(
                [[0, 0, 0], [9, 0, 0], [0, 8, 0], [0, 0, 7], [9, 8, 7]], dtype=float
            )
            for corner in corners:
                points.InsertNextPoint(*corner)
            mesh.SetPoints(points)
            for cell in ((0, 1, 2, 3), (1, 2, 3, 4)):
                a, b, c, d = corners[list(cell)]
                if np.dot(np.cross(b - a, c - a), d - a) < 0:
                    cell = (cell[1], cell[0], *cell[2:])
                mesh.InsertNextCell(vtk.VTK_TETRA, 4, cell)
            velocity = np.array([[1.0, 2.0, 3.0]] * 5)
            for name, values in (
                ("velocity_m_s", velocity), ("pressure_mmhg", np.arange(5.0)),
            ):
                array = numpy_to_vtk(values, deep=True)
                array.SetName(name)
                mesh.GetPointData().AddArray(array)
            model.SetAndObserveMesh(mesh)
            model.CreateDefaultDisplayNodes()
            matrix = vtk.vtkMatrix4x4()
            matrix.SetElement(0, 0, -1.0)
            matrix.SetElement(1, 3, 50.0)
            mirror.SetMatrixTransformToParent(matrix)
            model.SetAndObserveTransformNodeID(mirror.GetID())
            self.assertIn(model, MONAIPhysioLogic.visible_models())
            self.assertTrue(fields.has_field(model))
            with tempfile.TemporaryDirectory() as temporary:
                snapshot = fields.capture_tetrahedra(model, Path(temporary) / "field")
                metadata = json.loads(snapshot.read_text(encoding="utf-8"))
                reader = vtk.vtkXMLUnstructuredGridReader()
                reader.SetFileName(str(snapshot.parent / metadata["field"]))
                reader.Update()
                surface = capture_model(model, Path(temporary) / "surface")
                outside = vtk.vtkXMLPolyDataReader()
                outside.SetFileName(str(surface.parent / "model.vtp"))
                outside.Update()
            field = reader.GetOutput()
            # World RAS is (-x, y + 50, z) and LPS (x, -y - 50, z).
            places = vtk_to_numpy(field.GetPoints().GetData())
            np.testing.assert_allclose(places, corners * (1, -1, 1) - (0, 50, 0))
            np.testing.assert_allclose(
                vtk_to_numpy(field.GetPointData().GetArray("velocity_m_s")),
                velocity * (1, -1, 1), atol=1e-6,
            )
            for index in range(2):
                ids = field.GetCell(index).GetPointIds()
                a, b, c, d = (places[ids.GetId(i)] for i in range(4))
                self.assertGreater(np.dot(np.cross(b - a, c - a), d - a), 0)
            self.assertEqual(outside.GetOutput().GetNumberOfPolys(), 6)
            data = outside.GetOutput().GetPointData()
            self.assertTrue(data.HasArray("pressure_mmhg"))
            self.assertFalse(data.HasArray("velocity_m_s"))
        finally:
            display = model.GetDisplayNode()
            scene.RemoveNode(model)
            if display:
                scene.RemoveNode(display)
            scene.RemoveNode(mirror)

    def test_model_capture(self) -> None:
        """Verify a transformed sphere and source immutability in Slicer."""
        import json

        import vtk

        source = vtk.vtkSphereSource()
        source.Update()
        model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode")
        transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        try:
            model.SetAndObservePolyData(source.GetOutput())
            model.CreateDefaultDisplayNodes()
            model.GetDisplayNode().SetColor(0.7, 0.2, 0.1)
            model.GetDisplayNode().SetOpacity(0.6)
            matrix = vtk.vtkMatrix4x4()
            matrix.Identity()
            matrix.SetElement(0, 3, 100.0)
            transform.SetMatrixTransformToParent(matrix)
            model.SetAndObserveTransformNodeID(transform.GetID())
            before = model.GetPolyData().GetPoint(0)
            with tempfile.TemporaryDirectory() as temporary:
                work = Path(temporary)
                logic = MONAIPhysioLogic()
                self.assertIn(model, logic.visible_models())
                snapshot = logic.capture(model, work)
                metadata = json.loads(snapshot.read_text(encoding="utf-8"))
                self.assertAlmostEqual(metadata["display"]["opacity"], 0.6)
                reader = vtk.vtkXMLPolyDataReader()
                reader.SetFileName(str(work / "model.vtp"))
                reader.Update()
                self.assertAlmostEqual(
                    reader.GetOutput().GetPoint(0)[0], before[0] + 100.0, places=4
                )
                self.assertEqual(model.GetPolyData().GetPoint(0), before)
                arguments = logic.worker_arguments([snapshot], work / "model.usdc")
                self.assertTrue(Path(arguments[1]).is_file())
        finally:
            display = model.GetDisplayNode()
            slicer.mrmlScene.RemoveNode(model)
            if display:
                slicer.mrmlScene.RemoveNode(display)
            slicer.mrmlScene.RemoveNode(transform)
