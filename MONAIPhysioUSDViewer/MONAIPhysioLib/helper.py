# SPDX-License-Identifier: Apache-2.0
"""Helper class and logic shared by the MONAI Physio Slicer modules."""

from __future__ import annotations

import re
import tempfile
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import ScriptedLoadableModuleLogic

from MONAIPhysioLib.fields import (
    DRAWN_FROM,
    REDRAW,
    SAMPLED_FROM,
    capture_field,
    capture_tetrahedra,
    capture_transform_display,
    drawing_name,
    has_field,
    shown_displays,
)
from MONAIPhysioLib.snapshot import (
    NothingDrawnError,
    capture_model,
    capture_segment,
    capture_volume,
    join_frames,
)
from MONAIPhysioLib.runtime import (
    ensure_native_dependencies,
    installed_torch,
    kill_worker,
    monai_physio_problem,
    python_slicer,
    torch_choices,
)

# Workers print "PROGRESS <percent> <message>" to drive the progress bar.
PROGRESS_LINE = re.compile(r"^PROGRESS (\d{1,3})(?: (.*))?$")


def _visible_in_3d(node: Any, display: Any = None) -> bool:
    """Whether a node, and the folders that it is in, are shown in 3D views.

    display is the display node to look at, by default the first one.
    """
    display = display or node.GetDisplayNode()
    return bool(
        display is not None
        and display.GetVisibility()
        and display.GetVisibility3D()
        and (
            not display.GetFolderDisplayOverrideAllowed()
            or slicer.vtkMRMLFolderDisplayNode.GetHierarchyVisibility(node)
        )
    )


class MONAIPhysioLogic(ScriptedLoadableModuleLogic):
    """Scene discovery, capture and worker invocation independent of the GUI."""

    @staticmethod
    def visible_models() -> list[Any]:
        """Visible, non-hidden model nodes with something to export, now or, for
        those that a sequence changes, in some of its frames."""

        def changes(model: Any) -> bool:
            try:
                return MONAIPhysioLogic.sequence_browser(model) is not None
            except ValueError:
                return True

        return [
            model for model in slicer.util.getNodesByClass("vtkMRMLModelNode")
            if not model.GetHideFromEditors()
            and _visible_in_3d(model)
            and model.GetMesh() is not None
            and (model.GetMesh().GetNumberOfPoints() or changes(model))
        ]

    @staticmethod
    def states(node: Any, all_frames: bool = True) -> list[Any]:
        """A node as it is and, for all frames, as the items of the sequence that
        changes it."""
        if not all_frames:
            return [node]
        try:
            browser = MONAIPhysioLogic.sequence_browser(node)
        except ValueError:
            browser = None
        sequence = browser.GetSequenceNode(node) if browser is not None else None
        count = sequence.GetNumberOfDataNodes() if sequence is not None else 0
        return [node, *(sequence.GetNthDataNode(index) for index in range(count))]

    @staticmethod
    def writes_field(model: Any, all_frames: bool = True) -> bool:
        """Whether the field of a tetrahedral model can be captured, in all frames or
        as it is."""
        parents, parent = [], model.GetParentTransformNode()
        while parent is not None:
            parents.append(parent)
            parent = parent.GetParentTransformNode()
        if all_frames:
            try:
                MONAIPhysioLogic.sequence_browser(model)
            except ValueError:
                return False
        states = partial(MONAIPhysioLogic.states, all_frames=all_frames)
        return all(has_field(state) for state in states(model)) and all(
            state.IsLinear() for parent in parents for state in states(parent)
        )

    @staticmethod
    def nonlinear_transforms() -> list[Any]:
        """The transforms that are fields of vectors, shown or not, now or in some
        frames of a sequence."""
        return [
            transform
            for transform in slicer.util.getNodesByClass("vtkMRMLTransformNode")
            if not transform.GetHideFromEditors()
            and not all(
                state.IsLinear() for state in MONAIPhysioLogic.states(transform)
            )
        ]

    @staticmethod
    def visible_segments() -> list[tuple[Any, str]]:
        """(segmentation, segment ID) of the segments that are visible in 3D,
        also when Slicer has not computed their surface yet."""
        segments = []
        for segmentation in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
            if segmentation.GetHideFromEditors() or not _visible_in_3d(segmentation):
                continue
            display = segmentation.GetDisplayNode()
            segments += [
                (segmentation, segment_id)
                for segment_id in segmentation.GetSegmentation().GetSegmentIDs()
                if display.GetSegmentVisibility(segment_id)
                and display.GetSegmentVisibility3D(segment_id)
            ]
        return segments

    @staticmethod
    def shown_volumes() -> list[Any]:
        """Volumes shown in the slice views, or by volume rendering."""
        shown = []
        # A view keeps its volumes when a layout without it is chosen.
        views = [
            view.GetLayoutName()
            for view in slicer.util.getNodesByClass("vtkMRMLSliceNode")
            if view.IsMappedInLayout() or view.GetSliceVisible()
        ]
        for view in slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode"):
            if view.GetLayoutName() not in views:
                continue
            opacity = view.GetForegroundOpacity()
            if (
                view.GetForegroundVolumeID()
                and view.GetCompositing() == view.ReverseAlpha
            ):
                back, front = opacity > 0, opacity < 1
            else:
                back, front = True, opacity > 0
            shown += [
                view.GetBackgroundVolumeID() if back else None,
                view.GetForegroundVolumeID() if front else None,
                view.GetLabelVolumeID() if view.GetLabelOpacity() else None,
            ]
            shown += [
                view.GetNthLayerVolumeID(view.Layer_Last + index)
                for index in range(view.GetNumberOfAdditionalLayers())
                if view.GetNthLayerOpacity(view.Layer_Last + index)
            ]
        for display in slicer.util.getNodesByClass("vtkMRMLVolumeRenderingDisplayNode"):
            volume = display.GetDisplayableNode()
            if volume is not None and _visible_in_3d(volume, display):
                shown.append(volume.GetID())
        return [
            volume for volume in slicer.util.getNodesByClass("vtkMRMLVolumeNode")
            if volume.GetID() in shown
        ]

    @staticmethod
    def sequence_browser(node: Any) -> Optional[Any]:
        """The sequence browser that changes a node, its display or its place.

        None if there is no such browser. The display of a volume does not count.

        Raises ValueError if its frames cannot be stepped through: if several
        browsers change the node, whose items need not belong together, if the
        browser is recording, which stops it from showing its items, or if its
        playback rate is 0.
        """
        changing = []
        if not node.IsA("vtkMRMLVolumeNode"):
            changing += [
                node.GetNthDisplayNode(i) for i in range(node.GetNumberOfDisplayNodes())
            ]
        changing.append(node.GetNodeReference(DRAWN_FROM))
        while node is not None:
            changing.append(node)
            node = node.GetParentTransformNode()
        browsers = [
            browser
            for browser in slicer.util.getNodesByClass("vtkMRMLSequenceBrowserNode")
            if browser.GetNumberOfItems() > 1
            and any(
                browser.IsProxyNodeID(node.GetID())
                and browser.GetPlayback(browser.GetSequenceNode(node))
                for node in changing if node is not None
            )
        ]
        if len(browsers) > 1:
            names = ", ".join(f"'{browser.GetName()}'" for browser in browsers)
            raise ValueError(
                f"Several sequence browsers change it ({names}). Put its sequences "
                "in one browser, or convert the shown frame only."
            )
        if browsers and browsers[0].GetRecordingActive():
            raise ValueError(
                f"The sequence browser '{browsers[0].GetName()}' is recording. "
                "Stop the recording first."
            )
        if browsers and not browsers[0].GetPlaybackRateFps() > 0:
            raise ValueError(
                f"The playback rate of the sequence browser '{browsers[0].GetName()}' "
                "is 0. Set the frames per second first."
            )
        return browsers[0] if browsers else None

    def capture(self, model: Any, directory: Path) -> Path:
        """Capture one model's geometry and supported appearance without edits."""
        return capture_model(
            model, directory, model.GetNodeReference(DRAWN_FROM) is not None
        )

    def capture_objects(
        self, objects: list[tuple[str, Any, Callable[[Path], Path]]],
        directory: Path, all_frames: bool = True,
    ) -> tuple[list[Path], list[str]]:
        """Capture objects as they are, or over all frames of their sequence.

        Each object is a name, its node, and a function that captures it into a
        folder. A sequence browser is stepped through its items, so an object is
        captured as Slicer shows it, also when only a transform above it moves;
        the browser then returns to its item. Items of the sequences, and edits
        of the shown item that its sequence does not save, are kept. Frames
        follow each other at the browser's playback rate. An object is hidden in
        the frames in which it shows nothing. Returns the snapshots, and why
        objects were left out.

        Slicer must not handle its events meanwhile: a browser that plays would go
        on to another item, and AutoRun could start a second export.
        """
        browsers: dict[str, Any] = {}
        groups: dict[str, list[int]] = {}
        problems: dict[int, str] = {}
        for index, (name, node, _) in enumerate(objects):
            try:
                browser = self.sequence_browser(node) if all_frames else None
            except ValueError as exc:
                problems[index] = f"Skipped '{name}': {exc}"
                continue
            key = browser.GetID() if browser is not None else ""
            browsers[key] = browser
            groups.setdefault(key, []).append(index)
        frames: dict[int, dict[int, Optional[Path]]] = {
            i: {} for i in range(len(objects))
        }

        def capture_group(indices: list[int], frame: int) -> None:
            for index in indices:
                if index in problems:
                    continue
                name, _, capture = objects[index]
                try:
                    frames[index][frame] = capture(
                        directory / f"object{index}" / f"frame{frame}"
                    )
                except NothingDrawnError:
                    frames[index][frame] = None
                except Exception as exc:
                    problems[index] = f"Skipped '{name}': {exc}"

        times: dict[int, list[float]] = {}
        with slicer.util.RenderBlocker():
            for key, indices in groups.items():
                browser = browsers[key]
                if browser is None:
                    capture_group(indices, 0)
                    continue
                shown = browser.GetSelectedItemNumber()
                count = browser.GetNumberOfItems()
                # Slicer adds an item to a sequence that saves changes wherever it
                # has none for the shown one, and overwrites the edits of a node
                # whose sequence does not save them. Undo both afterwards.
                sequences = vtk.vtkCollection()
                browser.GetSynchronizedSequenceNodes(sequences, True)
                items: list[tuple[Any, set[str]]] = []
                edited: list[tuple[Any, Any]] = []
                looks: list[tuple[Any, Any]] = []
                for sequence in sequences:
                    node = browser.GetProxyNode(sequence)
                    if browser.GetSaveChanges(sequence):
                        items.append((sequence, _index_values(sequence)))
                    elif browser.GetPlayback(sequence) and node is not None:
                        copy = node.NewInstance()
                        copy.CopyContent(node, True)
                        edited.append((node, copy))
                    # Slicer also resets the colors, opacity and visibility of
                    # segments when it replaces them or a frame lacks them, unless
                    # a sequence holds the display.
                    if node is None or not node.IsA("vtkMRMLSegmentationNode"):
                        continue
                    look = node.GetDisplayNode()
                    if look is not None and not browser.IsProxyNodeID(look.GetID()):
                        copy = look.NewInstance()
                        copy.CopyContent(look, True)
                        looks.append((look, copy))
                try:
                    # The shown item first, before stepping discards its edits.
                    # Then all in order: a gap may keep what the item before it showed.
                    first = [shown] if 0 <= shown < count else []
                    for step, frame in enumerate([*first, *range(count)]):
                        browser.SetSelectedItemNumber(frame)
                        for look, copy in looks:
                            look.CopyContent(copy, True)
                        for index in indices:
                            if objects[index][1].GetNodeReference(DRAWN_FROM):
                                objects[index][1].InvokeEvent(REDRAW)
                        if step == 0 or frame != shown:
                            capture_group(indices, frame)
                finally:
                    browser.SetSelectedItemNumber(shown)
                    for sequence, values in items:
                        for value in _index_values(sequence) - values:
                            sequence.RemoveDataNodeAtValue(value)
                    for node, copy in edited + looks:
                        node.CopyContent(copy, True)
                    # Now, since AutoRun would take a later change for new input.
                    for model in slicer.util.getNodesByClass("vtkMRMLModelNode"):
                        if model.GetNodeReference(DRAWN_FROM):
                            model.InvokeEvent(REDRAW)
                rate = browser.GetPlaybackRateFps()
                for index in indices:
                    times[index] = [frame / rate for frame in range(count)]
        for index, paths in frames.items():
            if index not in problems and not any(paths.values()):
                problems[index] = f"Skipped '{objects[index][0]}': it shows nothing."
        snapshots = [
            join_frames([paths[frame] for frame in sorted(paths)], times[index])
            if index in times else paths[0]
            for index, paths in frames.items() if index not in problems
        ]
        return snapshots, [problems[index] for index in sorted(problems)]

    @staticmethod
    def worker_arguments(
        snapshots: Any,
        output: Path,
        overwrite: bool = False,
        colors: str = "slicer",
        mesh_type: str = "surface",
        resolution: float = 2.0,
        staging: Optional[Path] = None,
    ) -> list[str]:
        """Return argv for the bundled worker, usable from source or install."""
        worker = Path(__file__).resolve().parent / "export_worker.py"
        if not worker.is_file():
            raise FileNotFoundError(f"Bundled export worker is missing: {worker}")
        if isinstance(snapshots, (str, Path)):
            snapshots = [snapshots]
        arguments = ["-u", str(worker), str(output), *map(str, snapshots)]
        if overwrite:
            arguments.append("--overwrite")
        if colors != "slicer":
            arguments.extend(["--colors", colors])
        if mesh_type != "surface":
            arguments.extend(
                ["--mesh", mesh_type, "--resolution", f"{resolution:.6g}"]
            )
        if staging is not None:
            arguments.extend(["--staging", str(staging)])
        return arguments


def _index_values(sequence: Any) -> set[str]:
    """The index values that a sequence has an item for."""
    return {
        sequence.GetNthIndexValue(i) for i in range(sequence.GetNumberOfDataNodes())
    }


class MONAIPhysioHelper:
    """Common widget parts: setup button, scene choice, worker process, log.

    The layout follows Slicer's CLI modules (e.g. Model Maker): parameter
    sections in collapsible boxes, then a progress bar and a bottom row with
    an optional AutoRun menu button, Cancel and Apply. A module widget builds
    its sections between build_header() and build_footer(), connects
    apply_button, and calls run() or start_worker(). on_finished, if set, is
    called with a success flag after each run ends (used to chain AutoRun).
    """

    AUTO_RUN_OPTIONS = (
        ("on_parameter", "AutoRun on changed parameter",
         "As long as the AutoRun button is down, the module is run anytime a "
         "parameter value is changed.", True),
        ("on_input", "AutoRun on modified input",
         "As long as the AutoRun button is down, the module is run anytime an "
         "input model, its display or its transform is modified, or models "
         "are added or removed.", True),
        ("cancels", "AutoRun cancels running process",
         "When checked, a new AutoRun stops the running export; otherwise it "
         "waits for the running export to finish.", False),
    )
    # Whether the setup of any of the modules is running.
    setup_running = False

    def __init__(self) -> None:
        self.logic = MONAIPhysioLogic()
        self.process: Optional[Any] = None
        self.work: Optional[tempfile.TemporaryDirectory[str]] = None
        # Beside the USD file, for the unfinished one.
        self.staging: Optional[tempfile.TemporaryDirectory[str]] = None
        self.action_buttons: list[Any] = []
        self.on_finished: Optional[Any] = None
        # "slicer" display colors or "anatomy" MONAI-Physio materials.
        self.colors = "slicer"
        # "surface", or "tetrahedra"/"hexahedra" of resolution millimeters.
        self.mesh_type = "surface"
        self.resolution = 2.0
        # Whether velocity and displacement fields are written as fields, or as
        # what Slicer draws of them.
        self.write_fields = True
        # Whether setup also installs the aortic flow's packages.
        self.flow_setup = False
        # Whether setup also installs the USD viewer's packages and prepares it.
        self.view_setup = False
        self.done_message = "Done. Open or reference the USD asset in Omniverse."
        self._partial = ""  # incomplete last line of worker output
        self._finished_success = False
        self._notify_timer = qt.QTimer()
        self._notify_timer.setSingleShot(True)
        self._notify_timer.timeout.connect(self._notify_finished)

    def build_header(self, layout: Any) -> None:
        """PyTorch choice and setup button, then a large gap."""
        torch_row = qt.QFormLayout()
        layout.addLayout(torch_row)
        self.torch_build = qt.QComboBox()
        self.torch_build.toolTip = (
            "PyTorch build that setup installs. Keep the installed build, or "
            "pick another (it is force-reinstalled, then Slicer must restart). "
            "RTX 50 / Blackwell GPUs need CUDA 12.8 or newer."
        )
        current = installed_torch()
        self.torch_build.addItem(
            f"{current} (installed)" if current else "Not installed (pip default)",
            current or "",
        )
        for label, build in torch_choices():
            if build != current:
                self.torch_build.addItem(label, build)
        torch_row.addRow("PyTorch", self.torch_build)
        self.setup_button = qt.QPushButton(
            "Set up MONAI-Physio for Flow Simulation" if self.flow_setup
            else "Set up MONAI-Physio USD Viewer" if self.view_setup
            else "Set up MONAI-Physio in Slicer..."
        )
        self.setup_button.clicked.connect(self._setup_dependencies)
        layout.addWidget(self.setup_button)
        layout.addSpacing(60)

    def build_scene(self, layout: Any) -> None:
        """The choice of what in the scene run() converts."""
        models = self.section(layout, "Scene")
        self.export_all = qt.QCheckBox("Convert everything visible")
        self.export_all.checked = True
        self.export_all.toolTip = (
            "The visible models and segments, and the volumes below. "
            "Uncheck to convert a single model."
        )
        # A row layout, so modules can add widgets after the checkbox.
        self.export_all_row = qt.QHBoxLayout()
        self.export_all_row.addWidget(self.export_all)
        self.export_all_row.addStretch(1)
        models.addRow(self.export_all_row)
        self.model = slicer.qMRMLNodeComboBox()
        self.model.nodeTypes = ["vtkMRMLModelNode"]
        self.model.addEnabled = False
        self.model.removeEnabled = False
        self.model.setMRMLScene(slicer.mrmlScene)
        self.model.enabled = False
        self.export_all.toggled.connect(lambda all_: self.model.setEnabled(not all_))
        models.addRow("Single model", self.model)
        self.volumes = qt.QCheckBox("Include the volumes shown in the slice views")
        self.volumes.checked = True
        self.volumes.toolTip = (
            "Written with all their voxels, and also when shown by volume "
            "rendering. The viewer shows slices of them."
        )
        self.export_all.toggled.connect(self.volumes.setEnabled)
        models.addRow(self.volumes)
        self.all_frames = qt.QCheckBox("Include all frames of sequences")
        self.all_frames.checked = True
        self.all_frames.toolTip = (
            "Objects that a sequence browser changes or moves are written for "
            "every item, at the browser's playback rate. Uncheck to write the "
            "shown item only. A long 4D volume makes a large file."
        )
        models.addRow(self.all_frames)

    @staticmethod
    def section(layout: Any, title: str) -> Any:
        """Add a collapsible parameter section and return its form layout."""
        import ctk

        box = ctk.ctkCollapsibleButton()
        box.text = title
        layout.addWidget(box)
        return qt.QFormLayout(box)

    def build_footer(self, layout: Any, auto_run: bool = False) -> None:
        """Log section, then progress bar and [AutoRun] ... [Cancel] [Apply]."""
        log_form = self.section(layout, "Log")
        self.log = qt.QPlainTextEdit()
        self.log.readOnly = True
        log_form.addRow(self.log)
        layout.addStretch(1)
        self.progress = qt.QProgressBar()
        self.progress.visible = False
        layout.addWidget(self.progress)
        row = qt.QHBoxLayout()
        layout.addLayout(row)
        self.auto_run_button = None
        self.auto_run_actions: dict[str, Any] = {}
        if auto_run:
            import ctk

            self.auto_run_button = ctk.ctkMenuButton()
            self.auto_run_button.text = "AutoRun"
            self.auto_run_button.checkable = True
            menu = qt.QMenu(self.auto_run_button)
            settings = qt.QSettings()
            for key, text, tip, default in self.AUTO_RUN_OPTIONS:
                action = qt.QAction(text, menu)
                action.toolTip = tip
                action.checkable = True
                action.checked = str(settings.value(
                    f"MONAIPhysio/autoRun/{key}", str(default).lower()
                )).lower() == "true"
                action.toggled.connect(
                    lambda on, key=key: qt.QSettings().setValue(
                        f"MONAIPhysio/autoRun/{key}", "true" if on else "false"
                    )
                )
                menu.addAction(action)
                self.auto_run_actions[key] = action
            menu.toolTipsVisible = True
            self.auto_run_button.setMenu(menu)
            row.addWidget(self.auto_run_button)
        row.addStretch(1)
        self.cancel_button = qt.QPushButton("Cancel")
        self.cancel_button.toolTip = "Cancel the running export"
        self.cancel_button.enabled = False
        self.cancel_button.clicked.connect(self.cancel)
        row.addWidget(self.cancel_button)
        self.apply_button = qt.QPushButton("Apply")
        self.apply_button.toolTip = "Run the module"
        row.addWidget(self.apply_button)
        self.add_action_button(self.apply_button)

    def build_view_button(
        self, form: Any, written: Callable[[], Optional[Path]]
    ) -> None:
        """Add a button that shows the USD file written() names in the viewer
        module, to which Slicer switches."""

        def view() -> None:
            usd = written()
            slicer.util.selectModule("MONAIPhysioUSDViewer")
            if usd is not None and usd.is_file():
                slicer.util.getModuleWidget("MONAIPhysioUSDViewer").view_file(usd)

        self.view_button = qt.QPushButton("View USD")
        self.view_button.toolTip = (
            "Switch to the MONAI-Physio USD Viewer module and open the USD file "
            "of the last run there"
        )
        self.view_button.clicked.connect(view)
        form.addRow("Viewer", self.view_button)

    def auto_run_option(self, key: str) -> bool:
        action = self.auto_run_actions.get(key)
        return bool(action is not None and action.checked)

    def add_action_button(self, button: Any) -> None:
        """Buttons disabled while a worker runs."""
        self.action_buttons.append(button)

    def _setup_dependencies(self) -> None:
        """Use Slicer's package manager on explicit request, never at startup."""
        if self.process is not None or MONAIPhysioHelper.setup_running:
            return
        build = self.torch_build.itemData(self.torch_build.currentIndex) or None
        changing = bool(build) and build != installed_torch()
        MONAIPhysioHelper.setup_running = True
        try:
            if ensure_native_dependencies(
                build, self.log.appendPlainText, flow=self.flow_setup,
                view=self.view_setup,
            ):
                self.log.appendPlainText(
                    "Dependency setup completed. Restart Slicer before running "
                    "the module if packages were installed or changed."
                )
                if changing and slicer.util.confirmYesNoDisplay(
                    f"PyTorch {build} is installed. Restart Slicer now to use it?",
                    windowTitle="MONAI Physio setup",
                ):
                    slicer.util.restart()
        except Exception as exc:
            self.log.appendPlainText(str(exc))
            slicer.util.errorDisplay(
                f"MONAI-Physio setup did not complete: {exc}\n"
                "See the installation guide."
            )
        finally:
            MONAIPhysioHelper.setup_running = False

    def run(self, output: Path, quiet: bool = False) -> None:
        """Capture the chosen objects and convert them in the worker process.

        An existing output file is replaced. quiet logs problems instead of
        raising a dialog, for unattended auto-updates.
        """
        # The wait cursor below lets Slicer handle a second click, or AutoRun.
        if self.process is not None or self.work is not None:
            return
        try:
            python = python_slicer()
            # Volume meshes of different frames would share no topology.
            all_frames = self.all_frames.checked and self.mesh_type == "surface"
            objects = self._chosen_objects(all_frames)
            self.log.clear()
            self.work = tempfile.TemporaryDirectory(
                prefix="slicer-monai-physio-", ignore_cleanup_errors=True
            )
            if self.all_frames.checked and not all_frames:
                self.log.appendPlainText(
                    "With tetrahedra or hexahedra, only the shown frame of the "
                    "scene is converted, also of its volumes."
                )
            with slicer.util.WaitCursor():
                snapshots, problems = self.logic.capture_objects(
                    objects, Path(self.work.name), all_frames
                )
            for problem in problems:
                self.log.appendPlainText(problem)
            if not snapshots:
                raise ValueError("Nothing could be converted. " + " ".join(problems))
            self.log.appendPlainText(
                f"Converting {len(snapshots)} object(s). Phong lighting is "
                "approximated by USD Preview Surface. Geometry and world "
                "placement are preserved; transforms are baked."
            )
            # A worker that is killed leaves its files: they go in folders that
            # _release() deletes. If output is a link, the file that it links to is
            # replaced, from a folder on the same file system.
            folder = output.resolve().parent
            folder.mkdir(parents=True, exist_ok=True)
            self.staging = tempfile.TemporaryDirectory(
                prefix="slicer-usd-", dir=folder, ignore_cleanup_errors=True
            )
            arguments = self.logic.worker_arguments(
                snapshots, output, True, self.colors,
                self.mesh_type, self.resolution, Path(self.staging.name),
            )
            self.start_worker(
                python, arguments, extra_environment={"TMPDIR": self.work.name}
            )
        except Exception as exc:
            self._release()
            if quiet:
                self.log.appendPlainText(str(exc))
            else:
                slicer.util.errorDisplay(str(exc))
            self._notify(False)

    def _chosen_objects(
        self, all_frames: bool
    ) -> list[tuple[str, Any, Callable[[Path], Path]]]:
        """The objects to convert, for MONAIPhysioLogic.capture_objects()."""
        logic = self.logic
        if self.export_all.checked:
            models = logic.visible_models()
            transforms = logic.nonlinear_transforms()
        else:
            if self.model.currentNode() is None:
                raise ValueError("Select a model to convert.")
            models, transforms = [self.model.currentNode()], []
        objects: list[tuple[str, Any, Callable[[Path], Path]]] = []
        if self.write_fields:
            objects += [
                (
                    f"{model.GetName()} (field)", model,
                    partial(capture_tetrahedra, model),
                )
                for model in models
                if any(has_field(state) for state in logic.states(model, all_frames))
            ]
            # What was resampled from a field that is written would repeat it.
            sources = [m for m in models if logic.writes_field(m, all_frames)]
            objects += [
                (
                    f"{transform.GetName()} (field)", transform,
                    partial(capture_field, transform),
                )
                for transform in transforms
                if transform.GetNodeReference(SAMPLED_FROM) not in sources
            ]
            if self.export_all.checked:
                # The viewer draws the fields itself.
                models = [m for m in models if m.GetNodeReference(DRAWN_FROM) is None]
        else:
            objects += [
                (
                    drawing_name(transform, display), transform,
                    partial(capture_transform_display, transform, display),
                )
                for transform in transforms for display in shown_displays(transform)
            ]
        objects = [
            (model.GetName(), model, partial(logic.capture, model)) for model in models
        ] + objects
        if not self.export_all.checked:
            return objects
        objects += [
            (
                node.GetSegmentation().GetSegment(segment_id).GetName(), node,
                partial(capture_segment, node, segment_id),
            )
            for node, segment_id in logic.visible_segments()
        ]
        if self.volumes.checked:
            objects += [
                (volume.GetName(), volume, partial(capture_volume, volume))
                for volume in logic.shown_volumes()
            ]
        if not objects:
            raise ValueError("Nothing visible in the scene to convert.")
        return objects

    def start_worker(
        self, python: Path, arguments: list[str],
        working_directory: Optional[Path] = None,
        extra_environment: Optional[dict[str, str]] = None,
    ) -> None:
        """Start the worker process, streaming its output to the log.

        extra_environment adds variables for the worker (and its child
        processes), for values that should not appear on its command line.

        Some MONAI-Physio steps download into paths relative to the working
        directory, so long-running workers should be given a cache folder.
        Raises RuntimeError if the installed MONAI-Physio is missing or too old.
        """
        problem = monai_physio_problem()
        if problem:
            raise RuntimeError(problem)
        # Parented, so PythonQt never deletes it when self.process is cleared:
        # that happens inside its own finished signal, and deleting the
        # sender there crashes Slicer. deleteLater() in _release frees it.
        self.process = qt.QProcess(slicer.app)
        if working_directory is not None:
            working_directory.mkdir(parents=True, exist_ok=True)
            self.process.setWorkingDirectory(str(working_directory))
        environment = qt.QProcessEnvironment()
        for key, value in slicer.util.startupEnvironment().items():
            environment.insert(key, value)
        environment.insert("PYTHONIOENCODING", "utf-8")
        for key, value in (extra_environment or {}).items():
            environment.insert(key, value)
        self.process.setProcessEnvironment(environment)
        self.process.setProcessChannelMode(qt.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_log)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self._set_busy(True)
        self.process.start(str(python), arguments)

    def _notify_finished(self) -> None:
        self._notify(self._finished_success)

    def _notify(self, success: bool) -> None:
        if self.on_finished is not None:
            self.on_finished(success)

    def _set_busy(self, busy: bool) -> None:
        for button in self.action_buttons:
            button.enabled = not busy
        self.setup_button.enabled = not busy
        self.cancel_button.enabled = busy
        # Busy indicator until the worker reports progress, as Slicer's CLI
        # progress bar shows while running.
        self.progress.visible = busy
        self.progress.setRange(0, 0 if busy else 1)
        self.progress.format = "%p%"
        self._partial = ""

    def set_progress(self, percent: int, message: str = "") -> None:
        self.progress.setRange(0, 100)
        # Label first, so the value change repaints with the matching text.
        self.progress.format = f"{message} (%p%)" if message else "%p%"
        self.progress.value = max(0, min(100, percent))

    def _read_log(self) -> None:
        if self.process is not None:
            # PythonQt's QByteArray does not support bytes(); data() does.
            data = self.process.readAllStandardOutput().data()
            message = (
                data.decode("utf-8", "replace") if isinstance(data, bytes) else str(data)
            )
            # Output arrives in arbitrary chunks; handle complete lines only.
            lines = (self._partial + message).split("\n")
            self._partial = lines.pop()
            for line in lines:
                self._handle_line(line.rstrip("\r"))

    def _flush_log(self) -> None:
        self._read_log()
        if self._partial:
            self._handle_line(self._partial.rstrip("\r"))
            self._partial = ""

    def _handle_line(self, line: str) -> None:
        """Worker "PROGRESS <percent> <message>" lines drive the progress bar."""
        match = PROGRESS_LINE.match(line)
        if match is None:
            self.log.appendPlainText(line)
            return
        percent, message = int(match.group(1)), match.group(2) or ""
        self.set_progress(percent, message)
        self.log.appendPlainText(f"[{percent}%] {message}")

    def _finished(self, code: int, status: Any = None) -> None:
        # PythonQt connects finished(int): the exit status is not passed.
        if status is None and self.process is not None:
            status = self.process.exitStatus()
        success = code == 0 and status == qt.QProcess.NormalExit
        try:
            self._flush_log()
            self.log.appendPlainText(
                self.done_message
                if success else "Run failed or was cancelled; see log above."
            )
        finally:
            self._release()
        # Run the callback after this signal handler returns. Callbacks that
        # load data pump the event loop, which would delete the QProcess
        # (deleteLater above) while Qt is still emitting its finished signal
        # and crash Slicer with an access violation.
        # A persistent single-shot timer connected to a method: a temporary
        # lambda passed to QTimer.singleShot is not kept alive by PythonQt
        # and can be freed before it fires (intermittent access violation).
        self._finished_success = success
        self._notify_timer.start(0)

    def _error(self, error: Any) -> None:
        if self.process is not None:
            self.log.appendPlainText(self.process.errorString())
            if error == qt.QProcess.FailedToStart:
                self._release()
                self._notify(False)

    def cancel(self) -> None:
        """Stop the running worker; finished/on_finished still fire."""
        if self.process is not None:
            kill_worker(self.process)

    def _release(self) -> None:
        if self.process is not None:
            self.process.deleteLater()
            self.process = None
        if self.staging is not None:
            self.staging.cleanup()
            self.staging = None
        if self.work is not None:
            self.work.cleanup()
            self.work = None
        self._set_busy(False)

    def cleanup(self) -> None:
        """Stop the worker before removing its snapshot files."""
        self.on_finished = None
        self._notify_timer.stop()
        process = self.process
        if process is not None:
            kill_worker(process)
            process.waitForFinished(3000)
        self._release()
