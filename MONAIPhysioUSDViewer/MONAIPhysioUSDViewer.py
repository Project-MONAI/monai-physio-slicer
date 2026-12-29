# SPDX-License-Identifier: Apache-2.0
"""Scripted 3D Slicer module that shows USD files in MONAI-Physio's viewer, and
converts the scene to USD."""

from __future__ import annotations

import subprocess
import tempfile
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
            "surfaces or as tetrahedra or hexahedra of a chosen size. AutoRun "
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
            ("vtkMRMLModelNode", "PolyDataModifiedEvent"),
            ("vtkMRMLVolumeNode", "ImageDataModifiedEvent"),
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
                if node.GetDisplayNode() is not None:
                    watched.append((node.GetDisplayNode(), modified))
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
        self.test_segment_capture()
        self.test_scene_capture()
        self.test_sequences_are_kept()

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
