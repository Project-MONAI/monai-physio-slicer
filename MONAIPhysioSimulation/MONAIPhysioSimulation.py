# SPDX-License-Identifier: Apache-2.0
"""Scripted 3D Slicer module simulating respiratory lung motion, cardiac heart
motion, or both together from one CT."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleWidget,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
)

# The shared MONAIPhysioLib ships with MONAIPhysioUSDViewer. Installed modules
# share one directory; from a source checkout add the sibling module directory.
_SIBLING = Path(__file__).resolve().parent.parent / "MONAIPhysioUSDViewer"
if _SIBLING.is_dir() and str(_SIBLING) not in sys.path:
    sys.path.append(str(_SIBLING))

from MONAIPhysioLib.fields import displacement_transform  # noqa: E402
from MONAIPhysioLib.helper import MONAIPhysioHelper  # noqa: E402
from MONAIPhysioLib.runtime import python_slicer  # noqa: E402
from MONAIPhysioLib.segmenters import (  # noqa: E402
    CHEST_CT,
    DEFAULT_HEART_SEGMENTER,
    HEART_SEGMENTERS,
    LICENSE_ENVIRONMENT,
    TOTALSEGMENTATOR_HEART_MODEL,
    totalsegmentator_heart_model_present,
    totalsegmentator_home,
    totalsegmentator_license_set,
)


def register_sample_data() -> None:
    """List the chest CT in Slicer's Sample Data module under Simulation."""
    import SampleData

    SampleData.SampleDataLogic.registerCustomSampleDataSource(
        category="Simulation",
        thumbnailFileName=str(
            Path(__file__).parent
            / "Resources/Icons/MONAIPhysioSimulation.png"
        ),
        **CHEST_CT,
    )


SETTINGS = "MONAIPhysio/Simulation/"
DEFAULT_FOLDER = Path.home() / "MONAIPhysioSimulation"
# Slicer's GenericAnatomyColors lung and heart colors, if the color table is
# unavailable.
LUNG_COLOR = (197 / 255, 165 / 255, 145 / 255)
HEART_COLOR = (206 / 255, 110 / 255, 84 / 255)

# What differs between the organs. "rate_setting" keeps the respiratory rate
# under its original settings key.
ORGANS: dict[str, dict[str, Any]] = {
    "respiratory": {
        "weights": "physicsnemo_mgn_lung_motion",
        "network": "lung-motion",
        "color_name": "left_lung",
        "color": LUNG_COLOR,
        "default_rate": 12.0,
        "rate_setting": "cyclesPerMinute",
        "rate_label": "Respirations per minute",
        "surfaces": "Lung surfaces",
    },
    "cardiac": {
        "weights": "physicsnemo_mgn_duke_heart_motion",
        "network": "heart-motion",
        "color_name": "heart",
        "color": HEART_COLOR,
        "default_rate": 60.0,
        "rate_setting": "cardiacCyclesPerMinute",
        "rate_label": "Beats per minute",
        "surfaces": "Heart surfaces",
    },
}
# The simulations: which organs move, and their worker, outputs and defaults.
# "frames_setting" is the settings key of the simulation's frame count.
SIMULATIONS: dict[str, dict[str, Any]] = {
    "respiratory": {
        "worker": "respiratory_simulation_worker.py",
        "organs": ("respiratory",),
        "images": "Lung 4D-CT",
        "motion": "Lung motion",
        "browser": "Respiratory motion",
        "stage": "respiratory stage",
        "usd_suffix": "respiration",
        "frames_setting": "respiratoryFrames",
        "default_frames": 10,
        "max_frames": 50,
    },
    "cardiac": {
        "worker": "cardiac_simulation_worker.py",
        "organs": ("cardiac",),
        "images": "Heart 4D-CT",
        "motion": "Heart motion",
        "browser": "Cardiac motion",
        "stage": "cardiac stage",
        "usd_suffix": "heartbeat",
        "frames_setting": "cardiacFrames",
        "default_frames": 10,
        "max_frames": 50,
    },
    "combined": {
        "worker": "combined_simulation_worker.py",
        "organs": ("respiratory", "cardiac"),
        "images": "Lung and heart 4D-CT",
        "motion": "Lung and heart motion",
        "browser": "Respiratory and cardiac motion",
        "stage": "breathing cycle fraction",
        "usd_suffix": "simulation",
        "frames_setting": "combinedFrames",
        "default_frames": 40,
        "max_frames": 200,
    },
}


class MONAIPhysioSimulation(ScriptedLoadableModule):
    """Register the module in Slicer's Simulation category."""

    def __init__(self, parent: Any) -> None:
        super().__init__(parent)
        parent.title = "MONAI-Physio Simulation"
        parent.categories = ["Simulation"]
        parent.contributors = ["Stephen Aylward"]
        parent.dependencies = []
        parent.icon = qt.QIcon(str(
            Path(__file__).parent
            / "Resources/Icons/MONAIPhysioSimulation.png"
        ))
        parent.helpText = (
            "Simulates physiological motion for a chest CT loaded in Slicer, "
            "following MONAI-Physio's tutorial 0 notebooks and tutorial 13: "
            "respiratory lung motion, cardiac heart motion, or both together on "
            "the one CT, as chosen by the Cardiac motion and Lung motion "
            "checkboxes. Respiratory: segments the lung lobes with "
            "NV-Segment-CTMR (needs a CUDA GPU), fits a lung shape model and "
            "predicts a breathing cycle with a pretrained network. Cardiac: "
            "segments the heart with TotalSegmentator's heartchambers_highres "
            "model (the default; needs a free TotalSegmentator academic "
            "license), Simpleware Medical ASCardio (a separate commercial "
            "install, the segmenter the heart model was built from) or "
            "NV-Segment-CTMR; fits the Duke heart shape model and predicts a "
            "heartbeat with a pretrained network. Respiratory and cardiac: "
            "does both and composes the two motions in one animation, with the "
            "heart beating independently of the breath. Writes the surfaces "
            "(VTP/) and optionally a warped 4D-CT (CT/), motion fields (Motion/) "
            "and an animated USD to one output folder; results load as Slicer "
            "sequences.\n\n"
            "Requirements: a CUDA GPU supported by the installed PyTorch, "
            "with 16 GB or more of memory (about 15 GB used in testing), and "
            "about 40 GB of free system memory (RAM plus page file) for a "
            "512x512 chest CT: the lung shape-model fit peaked at 37 GB and "
            "the cardiac simulation at 24 GB in testing. The combined "
            "simulation runs the two fits one after the other, and its 4D-CT "
            "needs disk space for every frame.\n\n"
            "Downloads: 'Set up MONAI-Physio in Slicer...' asks first, then "
            "installs PyTorch, torch-scatter and MONAI-Physio into Slicer's "
            "Python (several GB). The first run of each simulation also "
            "downloads its pretrained networks (into "
            "~/.monai_physio/network_weights, after asking), NV-Segment-CTMR "
            "(about 870 MB, from Hugging Face) and the TotalSegmentator "
            "models (into ~/.totalsegmentator, after asking) when they are "
            "used, so it is much slower than later runs. "
            "'Download sample' fetches an 89 MB chest CT. Nothing else is "
            "downloaded or sent."
        )
        parent.acknowledgementText = "Built on MONAI-Physio, 3D Slicer and OpenUSD."
        slicer.app.connect("startupCompleted()", register_sample_data)


class MONAIPhysioSimulationLogic(ScriptedLoadableModuleLogic):
    """Worker command line and loading of the results into the scene."""

    @staticmethod
    def weights_directory() -> Path:
        """Where the pretrained networks are downloaded once and reused.

        The worker runs in this folder's parent, so registration weights that
        MONAI-Physio fetches into ./network_weights land here too. Kept in the
        home folder, like TotalSegmentator's ~/.totalsegmentator, because
        Slicer's cache folder can be cleared from its settings.
        """
        return Path.home() / ".monai_physio" / "network_weights"

    @staticmethod
    def weights_present(weights_dir: Path, simulation: str = "respiratory") -> bool:
        """Whether the networks of every organ the simulation moves are present."""
        return all(
            (weights_dir / ORGANS[organ]["weights"] / "mgn_stage_model.pt").exists()
            for organ in SIMULATIONS[simulation]["organs"]
        )

    @staticmethod
    def anatomy_color(organ: str = "respiratory") -> tuple[float, float, float]:
        """Organ color from Slicer's GenericAnatomyColors table."""
        spec = ORGANS[organ]
        table = slicer.mrmlScene.GetFirstNodeByName("GenericAnatomyColors")
        if table is not None:
            index = table.GetColorIndexByName(spec["color_name"])
            rgba = [0.0, 0.0, 0.0, 0.0]
            if index >= 0 and table.GetColor(index, rgba):
                return (rgba[0], rgba[1], rgba[2])
        return spec["color"]

    @staticmethod
    def lung_color() -> tuple[float, float, float]:
        """Lung color from Slicer's GenericAnatomyColors table."""
        return MONAIPhysioSimulationLogic.anatomy_color("respiratory")

    @staticmethod
    def write_volume(volume: Any, path: Path) -> None:
        """Write a volume for the worker without changing its storage node."""
        storage = slicer.vtkMRMLVolumeArchetypeStorageNode()
        storage.SetFileName(str(path))
        storage.SetUseCompression(False)
        if not storage.WriteData(volume):
            raise OSError(f"Could not write the CT to {path}")

    @staticmethod
    def worker_arguments(
        image: Path,
        name: str,
        weights_dir: Path,
        vtp_dir: Path,
        ct_dir: Optional[Path] = None,
        usd_dir: Optional[Path] = None,
        usd_colors: str = "slicer",
        slicer_color: tuple[float, float, float] = LUNG_COLOR,
        frames: int = 10,
        cycles_per_minute: float = 12.0,
        usd_name: Optional[str] = None,
        simulation: str = "respiratory",
        heart_segmenter: str = DEFAULT_HEART_SEGMENTER,
        simpleware_exe: Optional[str] = None,
        heart_color: tuple[float, float, float] = HEART_COLOR,
        cardiac_cycles_per_minute: float = 60.0,
        motion_dir: Optional[Path] = None,
    ) -> list[str]:
        """Worker command line. For the combined simulation cycles_per_minute is
        the breathing rate and cardiac_cycles_per_minute the heart rate; the
        slicer_color is then the lung color and heart_color the heart's."""
        worker_name = SIMULATIONS[simulation]["worker"]
        worker = (
            Path(__file__).resolve().parent.parent / "MONAIPhysioUSDViewer"
            / "MONAIPhysioLib" / worker_name
        )
        if not worker.is_file():
            import MONAIPhysioLib

            worker = Path(MONAIPhysioLib.__file__).resolve().parent / worker_name
        if not worker.is_file():
            raise FileNotFoundError(f"Bundled simulation worker is missing: {worker}")
        arguments = [
            "-u", str(worker), "--image", str(image), "--name", name,
            "--weights-dir", str(weights_dir), "--vtp-dir", str(vtp_dir),
        ]
        if ct_dir is not None:
            arguments.extend(["--ct-dir", str(ct_dir)])
        if motion_dir is not None:
            arguments.extend(["--motion-dir", str(motion_dir)])
        if usd_dir is not None:
            arguments.extend(["--usd-dir", str(usd_dir), "--usd-colors", usd_colors])
            arguments.extend(["--slicer-color", *(f"{c:.6g}" for c in slicer_color)])
            if usd_name:
                arguments.extend(["--usd-name", usd_name])
        arguments.extend([
            "--frames", str(frames), "--cycles-per-minute", f"{cycles_per_minute:g}",
        ])
        if "cardiac" in SIMULATIONS[simulation]["organs"]:
            arguments.extend(["--segmenter", heart_segmenter])
            if heart_segmenter == "simpleware" and simpleware_exe:
                arguments.extend(["--simpleware-exe", simpleware_exe])
        if simulation == "combined":
            arguments.extend([
                "--cardiac-cycles-per-minute", f"{cardiac_cycles_per_minute:g}",
            ])
            if usd_dir is not None:
                arguments.extend(
                    ["--slicer-heart-color", *(f"{c:.6g}" for c in heart_color)]
                )
        return arguments

    @staticmethod
    def output_directories(
        output: Path, surface_folder: str = "VTP", ct_folder: str = "CT"
    ) -> tuple[Path, Path, Path]:
        """(surface, 4D-CT, USD) folders: two subfolders of output, USD in it."""
        for label, folder in (("surface", surface_folder), ("4D-CT", ct_folder)):
            if (
                not folder
                or folder in (".", "..")
                or any(c in folder for c in '\\/:*?"<>|')
            ):
                raise ValueError(
                    f"The {label} subfolder name must be one folder name (not a path) "
                    f"inside the output folder, not '{folder}'."
                )
        return output / surface_folder, output / ct_folder, output

    @staticmethod
    def usd_file_name(text: str, default_stem: str, suffix: str = "respiration") -> str:
        """Validated USD file name; its stem names the root prim /World/<stem>."""
        name = text.strip() or f"{default_stem}_{suffix}.usd"
        if Path(name).suffix.lower() not in (".usd", ".usda", ".usdc"):
            name += ".usd"
        stem = Path(name).stem
        if Path(name).name != name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", stem):
            raise ValueError(
                f"USD file name '{name}': use letters, digits and underscores, "
                "not starting with a digit (the name also names the USD root "
                "prim), ending in .usd, .usda or .usdc."
            )
        return name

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

    def load_results(
        self, result: dict[str, Any],
        color: tuple[float, float, float] = LUNG_COLOR,
        simulation: str = "respiratory",
        heart_color: tuple[float, float, float] = HEART_COLOR,
    ) -> list[Any]:
        """Build a surface sequence per organ, and sequences of the CT and of
        the motion fields if they were written, under one browser. The color is
        the first organ's, the heart_color the heart's in the combined
        simulation. Returns the created nodes so a rerun can replace them."""
        spec = SIMULATIONS[simulation]
        scene = slicer.mrmlScene
        stages = result["stages"]
        organ_surfaces = [
            (ORGANS[spec["organs"][0]]["surfaces"], result["surfaces"], color)
        ]
        if result.get("heart_surfaces"):
            organ_surfaces.append(
                (ORGANS["cardiac"]["surfaces"], result["heart_surfaces"], heart_color)
            )
        browser = scene.AddNewNodeByClass(
            "vtkMRMLSequenceBrowserNode", spec["browser"]
        )
        created: list[Any] = [browser]
        for name, paths, organ_color in organ_surfaces:
            surfaces = scene.AddNewNodeByClass("vtkMRMLSequenceNode", name)
            surfaces.SetIndexName(spec["stage"])
            surfaces.SetIndexUnit("")
            for stage, path in zip(stages, paths):
                model = slicer.util.loadModel(path)
                surfaces.SetDataNodeAtValue(model, f"{stage:g}")
                self._discard(model)
            if len(created) == 1:
                browser.SetAndObserveMasterSequenceNodeID(surfaces.GetID())
            else:
                browser.AddSynchronizedSequenceNodeID(surfaces.GetID())
            surface_proxy = browser.GetProxyNode(surfaces)
            if surface_proxy is not None and surface_proxy.GetDisplayNode() is not None:
                surface_proxy.GetDisplayNode().SetColor(*organ_color)
            created += [surfaces, surface_proxy]
        # Play back at the simulated rate, cycle after cycle.
        if result.get("frames_per_second"):
            browser.SetPlaybackRateFps(float(result["frames_per_second"]))
        browser.SetPlaybackLooped(True)
        if result.get("images"):
            images = scene.AddNewNodeByClass("vtkMRMLSequenceNode", spec["images"])
            images.SetIndexName(spec["stage"])
            images.SetIndexUnit("")
            for stage, path in zip(stages, result["images"]):
                volume = slicer.util.loadVolume(path)
                images.SetDataNodeAtValue(volume, f"{stage:g}")
                self._discard(volume)
            browser.AddSynchronizedSequenceNodeID(images.GetID())
            image_proxy = browser.GetProxyNode(images)
            created += [images, image_proxy]
            if slicer.app.layoutManager() is not None:
                slicer.util.setSliceViewerLayers(background=image_proxy, fit=True)
        if result.get("motion"):
            motion = scene.AddNewNodeByClass("vtkMRMLSequenceNode", spec["motion"])
            motion.SetIndexName(spec["stage"])
            motion.SetIndexUnit("")
            for stage, path in zip(stages, result["motion"]):
                field = scene.AddNewNodeByClass("vtkMRMLGridTransformNode")
                field.SetAndObserveTransformToParent(displacement_transform(path))
                motion.SetDataNodeAtValue(field, f"{stage:g}")
                self._discard(field)
            browser.AddSynchronizedSequenceNodeID(motion.GetID())
            created += [motion, browser.GetProxyNode(motion)]
        if slicer.app.layoutManager() is not None:
            slicer.util.resetThreeDViews()
        return created


class _Row:
    """A form row's label and field, enabled together."""

    def __init__(self, *widgets: Any) -> None:
        self.widgets = widgets

    @property
    def enabled(self) -> bool:
        return bool(self.widgets[0].enabled)

    @enabled.setter
    def enabled(self, on: bool) -> None:
        for widget in self.widgets:
            widget.enabled = on


class MONAIPhysioSimulationWidget(ScriptedLoadableModuleWidget):
    """Run the worker asynchronously, then load its results."""

    def setup(self) -> None:
        super().setup()
        self.logic = MONAIPhysioSimulationLogic()
        self.helper = MONAIPhysioHelper()
        self.helper.done_message = "Done. Results are loaded as sequences."
        self.helper.on_finished = self._run_finished
        self.created: list[Any] = []
        self.work: Optional[tempfile.TemporaryDirectory[str]] = None
        self.vtp_dir: Optional[Path] = None
        self.usd: Optional[Path] = None  # The animated USD of the last run.
        self.color = LUNG_COLOR
        self.heart_color = HEART_COLOR
        self.run_simulation = "cardiac"
        self.own_cardiac_frames: Optional[int] = None
        self.helper.build_header(self.layout)

        form = self.helper.section(self.layout, "Input")
        self.volume = slicer.qMRMLNodeComboBox()
        self.volume.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volume.addEnabled = False
        self.volume.removeEnabled = False
        self.volume.noneEnabled = False
        self.volume.toolTip = (
            "Chest CT, loaded in Slicer, whose heart and/or lungs are simulated. "
            "NV-Segment-CTMR, used for the lungs and optionally for the heart, "
            "needs a CUDA GPU, downloads its weights once (about 870 MB) and is "
            "licensed for non-commercial research use only."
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

        both_tip = (
            "With cardiac and lung motion both enabled, the sequence covers one "
            "breath and a whole number of heartbeats, as in MONAI-Physio's "
            "tutorial 13 (the heart beats independently of the breath)."
        )
        form = self.helper.section(self.layout, "Cardiac motion")
        self.cardiac_enabled = qt.QCheckBox("Simulate cardiac motion (heart)")
        self.cardiac_enabled.checked = self._setting("cardiacEnabled", "true") == "true"
        self.cardiac_enabled.toolTip = (
            "Segment and fit the heart and predict a heartbeat with the "
            "pretrained heart-motion network. " + both_tip
        )
        form.addRow(self.cardiac_enabled)
        self.cardiac_frames = qt.QSpinBox()
        cardiac_spec = SIMULATIONS["cardiac"]
        self.cardiac_frames.setRange(2, cardiac_spec["max_frames"])
        self.cardiac_frames.value = min(
            int(self._setting(
                cardiac_spec["frames_setting"], str(cardiac_spec["default_frames"])
            )),
            cardiac_spec["max_frames"],
        )
        self.cardiac_frames.toolTip = (
            "Stages simulated over one heartbeat (at most "
            f"{cardiac_spec['max_frames']}: MONAI-Physio names stage files in "
            "0.01 steps). With lung motion also enabled this is worked out from "
            "the lung frames and the two rates instead: one breath holds a "
            "whole number of heartbeats."
        )
        self.cardiac_widgets = [
            self._indented_row(form, "Frames per heartbeat", self.cardiac_frames)
        ]
        self.cardiac_rate = qt.QDoubleSpinBox()
        self.cardiac_rate.setRange(1.0, 240.0)
        self.cardiac_rate.decimals = 1
        self.cardiac_rate.value = self._rate_setting("cardiac")
        self.cardiac_rate.toolTip = (
            "Heart rate. With lung motion also enabled, one sequence covers one "
            "breath, so the heart rate is rounded to a whole number of beats "
            "per breath."
        )
        self.cardiac_widgets.append(
            self._indented_row(form, ORGANS["cardiac"]["rate_label"], self.cardiac_rate)
        )
        self.heart_segmenter = qt.QComboBox()
        for key, label in HEART_SEGMENTERS:
            self.heart_segmenter.addItem(label, key)
        self.heart_segmenter.toolTip = (
            "TotalSegmentator heartchambers_highres separates the myocardium "
            "and the four chambers; it needs a CUDA GPU and a TotalSegmentator "
            "academic license (free, non-commercial). The heart shape model and "
            "network were built from Simpleware Medical ASCardio segmentations, "
            "so Simpleware gives the geometry they expect (needs a Simpleware "
            "Medical installation); the others only approximate ASCardio's "
            "labels. NV-Segment-CTMR is free for research use and needs a CUDA "
            "GPU, but on non-contrast CTs it can return the heart as one "
            "oversized region."
        )
        self.heart_segmenter.currentIndex = max(
            0,
            self.heart_segmenter.findData(
                self._setting("heartSegmenter", DEFAULT_HEART_SEGMENTER)
            ),
        )
        self.cardiac_widgets.append(
            self._indented_row(form, "Heart segmenter", self.heart_segmenter)
        )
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
        browse_exe = qt.QToolButton()
        browse_exe.text = "..."
        browse_exe.toolTip = "Choose ConsoleSimplewareMedical.exe"
        browse_exe.clicked.connect(self._choose_simpleware)
        self.simpleware_row = qt.QWidget()
        row = qt.QHBoxLayout(self.simpleware_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.simpleware_exe)
        row.addWidget(browse_exe)
        self.simpleware_label = qt.QLabel("Simpleware executable")
        self.simpleware_label.indent = 40
        form.addRow(self.simpleware_label, self.simpleware_row)
        self.license_number = qt.QLineEdit()
        self.license_number.echoMode = qt.QLineEdit.Password
        self.license_number.toolTip = (
            "Your TotalSegmentator academic license number (request one at "
            "https://backend.totalsegmentator.com/license-academic/). Required "
            "unless one is already set: in TotalSegmentator's configuration "
            "('totalseg_set_license' or an earlier run) or in the "
            f"{LICENSE_ENVIRONMENT} environment variable. When entered, it is "
            "passed to TotalSegmentator as license_number, which also stores it "
            "in TotalSegmentator's configuration, so it is needed only once. "
            "It is not saved by this module, shown in the log or put on a "
            "command line."
        )
        self.license_label = qt.QLabel("TotalSegmentator license")
        self.license_label.indent = 40
        form.addRow(self.license_label, self.license_number)
        # Label and field of each, shown only for the segmenter that uses them
        # (the last four of cardiac_widgets).
        self.cardiac_widgets.extend([
            self.simpleware_label, self.simpleware_row,
            self.license_label, self.license_number,
        ])

        form = self.helper.section(self.layout, "Lung motion")
        self.lung_enabled = qt.QCheckBox("Simulate lung motion (respiration)")
        self.lung_enabled.checked = self._setting("lungEnabled", "false") == "true"
        self.lung_enabled.toolTip = (
            "Segment the lung lobes with NV-Segment-CTMR, fit a lung shape model "
            "and predict a breathing cycle with the pretrained lung-motion "
            "network. " + both_tip
        )
        form.addRow(self.lung_enabled)
        self.lung_frames = qt.QSpinBox()
        self.lung_frames_key = self._lung_frames_key()
        self._show_lung_frames()
        self.lung_widgets = [
            self._indented_row(form, "Frames per breath", self.lung_frames)
        ]
        self.cycles = qt.QDoubleSpinBox()
        self.cycles.setRange(1.0, 240.0)
        self.cycles.decimals = 1
        self.cycles.value = self._rate_setting("respiratory")
        self.cycles.toolTip = "Breathing rate; sets the USD and sequence playback speed"
        self.lung_widgets.append(
            self._indented_row(form, ORGANS["respiratory"]["rate_label"], self.cycles)
        )

        form = self.helper.section(self.layout, "Output")
        self.output = qt.QLineEdit()
        self.output.text = self._setting("outputFolder", str(DEFAULT_FOLDER))
        self.output.toolTip = (
            "The surface and 4D-CT folders are created inside this folder; "
            "the USD file is written directly in it."
        )
        browse = qt.QToolButton()
        browse.text = "..."
        browse.toolTip = "Choose the output folder"
        browse.clicked.connect(self._choose_output)
        row = qt.QHBoxLayout()
        row.addWidget(self.output)
        row.addWidget(browse)
        form.addRow("Output folder", row)
        self.surface_folder = qt.QLineEdit()
        self.surface_folder.text = self._setting("surfaceSubfolder", "VTP")
        self.surface_folder.toolTip = (
            "One folder name, not a path: created inside the output folder for "
            "the organ surfaces"
        )
        form.addRow("VTK surface subfolder name", self.surface_folder)
        self.usd_enabled = qt.QCheckBox("Write an animated USD file")
        self.usd_enabled.checked = self._setting("usdEnabled", "true") == "true"
        form.addRow(self.usd_enabled)
        self.usd_name = qt.QLineEdit()
        self.usd_name.text = self._setting("usdName", "")
        self.usd_name.toolTip = (
            "File name in the output folder (.usd, .usda or .usdc). Letters, "
            "digits and underscores: it also names the USD root prim."
        )
        self._sub_row(form, "USD file name", self.usd_name, self.usd_enabled)
        self.usd_colors = qt.QComboBox()
        self.usd_colors.addItem("Slicer colors", "slicer")
        self.usd_colors.addItem("MONAI-Physio anatomy materials", "anatomy")
        self.usd_colors.toolTip = (
            "Slicer: each organ's color from Slicer's GenericAnatomyColors table. "
            "Anatomy: MONAI-Physio's lung and heart OmniSurface materials."
        )
        self.usd_colors.currentIndex = max(
            0, self.usd_colors.findData(self._setting("usdColors", "slicer"))
        )
        self._sub_row(form, "USD colors and materials", self.usd_colors, self.usd_enabled)
        self.helper.build_view_button(form, lambda: self.usd)
        self.ct_enabled = qt.QCheckBox("Write the 4D-CT (the CT warped to each stage)")
        self.ct_enabled.checked = self._setting("ctEnabled", "true") == "true"
        form.addRow(self.ct_enabled)
        self.ct_folder = qt.QLineEdit()
        self.ct_folder.text = self._setting("ctSubfolder", "CT")
        self.ct_folder.toolTip = (
            "One folder name, not a path: created inside the output folder for "
            "the warped CTs"
        )
        self._sub_row(form, "4D-CT subfolder name", self.ct_folder, self.ct_enabled)
        self.motion_enabled = qt.QCheckBox(
            "Compute motion fields (how far each point of the CT moves)"
        )
        self.motion_enabled.checked = self._setting("motionEnabled", "false") == "true"
        self.motion_enabled.toolTip = (
            "Write the displacement from the CT to each frame on a 5 mm grid, into "
            "the output folder's Motion subfolder and the USD, and load it as a "
            "sequence of transforms: show one in the Transforms module as arrows, a "
            "grid or contours, or move other nodes with it. The run takes longer."
        )
        form.addRow(self.motion_enabled)
        self.fps_label = qt.QLabel()
        form.addRow("Playback", self.fps_label)

        self.helper.build_footer(self.layout)
        self.helper.apply_button.clicked.connect(self._run)

        self.cardiac_enabled.toggled.connect(self._mode_changed)
        self.lung_enabled.toggled.connect(self._mode_changed)
        self.heart_segmenter.currentIndexChanged.connect(self._update_simulation_ui)
        self.lung_frames.valueChanged.connect(self._update_simulation_ui)
        self.cycles.valueChanged.connect(self._update_simulation_ui)
        self.cardiac_rate.valueChanged.connect(self._update_simulation_ui)
        self._update_simulation_ui()

    @staticmethod
    def _indented_row(form: Any, label: str, field: Any) -> Any:
        """Add a row indented under its section's checkbox; returns the
        widgets to enable together (the label and the field)."""
        text = qt.QLabel(label)
        text.indent = 20
        form.addRow(text, field)
        return _Row(text, field)

    @classmethod
    def _sub_row(cls, form: Any, label: str, field: Any, checkbox: Any) -> None:
        """Add a row indented under its checkbox, enabled only while checked."""
        row = cls._indented_row(form, label, field)
        checkbox.toggled.connect(lambda on: setattr(row, "enabled", on))
        row.enabled = checkbox.checked

    @staticmethod
    def _setting(key: str, default: str) -> str:
        return str(qt.QSettings().value(SETTINGS + key, default))

    def _simulation(self) -> Optional[str]:
        """Which simulation the two checkboxes select; None when neither."""
        cardiac, lung = self.cardiac_enabled.checked, self.lung_enabled.checked
        if cardiac and lung:
            return "combined"
        if cardiac:
            return "cardiac"
        return "respiratory" if lung else None

    def _heart_segmenter(self) -> str:
        return (
            self.heart_segmenter.itemData(self.heart_segmenter.currentIndex)
            or DEFAULT_HEART_SEGMENTER
        )

    def _rate_setting(self, organ: str) -> float:
        spec = ORGANS[organ]
        return float(self._setting(spec["rate_setting"], f"{spec['default_rate']:g}"))

    def _lung_frames_key(self) -> str:
        """Simulation whose frame count the lung frames show: its own, or the
        combined one (over a breath holding whole heartbeats)."""
        both = self.cardiac_enabled.checked and self.lung_enabled.checked
        return "combined" if both else "respiratory"

    def _show_lung_frames(self) -> None:
        """Show the frame range and saved frame count of the lung frames."""
        spec = SIMULATIONS[self.lung_frames_key]
        self.lung_frames.setRange(2, spec["max_frames"])
        self.lung_frames.value = min(
            int(self._setting(spec["frames_setting"], str(spec["default_frames"]))),
            spec["max_frames"],
        )
        self.lung_frames.toolTip = (
            "Frames over one breath, holding a whole number of heartbeats; the "
            f"heart needs at least two frames per beat (at most {spec['max_frames']})"
            if self.lung_frames_key == "combined" else
            "Stages simulated over one breathing cycle (at most "
            f"{spec['max_frames']}: MONAI-Physio names stage files in 0.01 steps)"
        )

    def _mode_changed(self, *args: Any) -> None:
        """Keep each simulation's own lung frame count when the checkboxes
        switch between them."""
        qt.QSettings().setValue(
            SETTINGS + SIMULATIONS[self.lung_frames_key]["frames_setting"],
            str(self.lung_frames.value),
        )
        self.lung_frames_key = self._lung_frames_key()
        self._show_lung_frames()
        self._update_simulation_ui()

    def _update_simulation_ui(self, *args: Any) -> None:
        cardiac, lung = self.cardiac_enabled.checked, self.lung_enabled.checked
        for widget in self.cardiac_widgets:
            widget.enabled = cardiac
        for widget in self.lung_widgets:
            widget.enabled = lung
        simpleware = self._heart_segmenter() == "simpleware"
        licensed = self._heart_segmenter() == "totalsegmentator-academic"
        for widget in self.cardiac_widgets[-4:-2]:
            widget.visible = simpleware
        for widget in self.cardiac_widgets[-2:]:
            widget.visible = licensed
        self.license_number.placeholderText = (
            "A license is already set; enter one to replace it"
            if totalsegmentator_license_set() else "aca_XXXXXXXXXXXXXX (required)"
        )
        # With both organs the frames per heartbeat follow from the lung frames
        # and the two rates, so the heart's own count is shown but not editable.
        if cardiac and lung:
            if self.own_cardiac_frames is None:
                self.own_cardiac_frames = self.cardiac_frames.value
            self.cardiac_frames.setMaximum(SIMULATIONS["combined"]["max_frames"])
            self.cardiac_frames.value = max(
                self.cardiac_frames.minimum,
                self.lung_frames.value // self._beats_per_breath(),
            )
            self.cardiac_widgets[0].enabled = False
        elif self.own_cardiac_frames is not None:
            self.cardiac_frames.value = self.own_cardiac_frames
            self.cardiac_frames.setMaximum(SIMULATIONS["cardiac"]["max_frames"])
            self.own_cardiac_frames = None
        simulation = self._simulation()
        if simulation is not None:
            self.usd_name.placeholderText = (
                f"<CT name>_{SIMULATIONS[simulation]['usd_suffix']}.usd"
            )
        frames = self.lung_frames.value if lung else self.cardiac_frames.value
        self.helper.apply_button.toolTip = (
            "Enable cardiac and/or lung motion first"
            if simulation is None else
            f"Segment, fit and predict {frames} frames per cycle, "
            "write the outputs and load them as sequences"
        )
        self._update_fps()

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

    def _playback_rate(self) -> float:
        """Cycles per minute of the sequence: the breath, unless only the heart moves."""
        if self._simulation() == "cardiac":
            return self.cardiac_rate.value
        return self.cycles.value

    def _fps(self) -> float:
        return self._frames() * self._playback_rate() / 60.0

    def _update_fps(self) -> None:
        simulation = self._simulation()
        if simulation is None:
            self.fps_label.text = ""
            return
        text = (
            f"{self._fps():.3g} frames per second "
            f"({60.0 / self._playback_rate():.3g} s per cycle)"
        )
        if simulation == "combined":
            text += f", {self._beats_per_breath()} heartbeats per breath"
        self.fps_label.text = text

    def _beats_per_breath(self) -> int:
        """Whole heartbeats in one breath, as the combined worker's
        heartbeats_per_cycle rounds them (that worker imports torch, so it is
        not imported here; it also checks the frame count)."""
        return max(1, round(self.cardiac_rate.value / self.cycles.value))

    def _frames(self) -> int:
        """Frames of the sequence: over a breath, or over a heartbeat if only
        the heart moves."""
        if self.lung_enabled.checked:
            return self.lung_frames.value
        return self.cardiac_frames.value

    def _choose_output(self) -> None:
        path = qt.QFileDialog.getExistingDirectory(
            self.parent, "Output folder", self.output.text
        )
        if path:
            self.output.text = path

    def _choose_simpleware(self) -> None:
        path = qt.QFileDialog.getOpenFileName(
            self.parent, "ConsoleSimplewareMedical.exe",
            self.simpleware_exe.text or self.simpleware_exe.placeholderText,
            "Executables (*.exe);;All files (*)",
        )
        if path:
            self.simpleware_exe.text = path

    def _save_settings(self) -> None:
        settings = qt.QSettings()
        for key, value in (
            ("cardiacEnabled", self.cardiac_enabled.checked),
            ("lungEnabled", self.lung_enabled.checked),
            ("usdEnabled", self.usd_enabled.checked),
            ("ctEnabled", self.ct_enabled.checked),
            ("motionEnabled", self.motion_enabled.checked),
        ):
            settings.setValue(SETTINGS + key, "true" if value else "false")
        settings.setValue(SETTINGS + "heartSegmenter", self._heart_segmenter())
        settings.setValue(SETTINGS + "simplewareExecutable", self.simpleware_exe.text.strip())
        settings.setValue(SETTINGS + "usdColors", self._usd_color_mode())
        settings.setValue(SETTINGS + "outputFolder", self.output.text.strip())
        settings.setValue(SETTINGS + "surfaceSubfolder", self.surface_folder.text.strip())
        settings.setValue(SETTINGS + "ctSubfolder", self.ct_folder.text.strip())
        settings.setValue(SETTINGS + "usdName", self.usd_name.text.strip())
        settings.setValue(
            SETTINGS + SIMULATIONS[self.lung_frames_key]["frames_setting"],
            str(self.lung_frames.value),
        )
        settings.setValue(
            SETTINGS + SIMULATIONS["cardiac"]["frames_setting"],
            str(
                self.cardiac_frames.value if self.own_cardiac_frames is None
                else self.own_cardiac_frames
            ),
        )
        for organ, rate in (
            ("respiratory", self.cycles), ("cardiac", self.cardiac_rate),
        ):
            settings.setValue(SETTINGS + ORGANS[organ]["rate_setting"], f"{rate.value:g}")

    def _usd_color_mode(self) -> str:
        return self.usd_colors.itemData(self.usd_colors.currentIndex) or "slicer"

    def _run(self) -> None:
        if self.helper.process is not None:
            return
        try:
            simulation = self._simulation()
            if simulation is None:
                raise ValueError("Enable cardiac motion, lung motion or both.")
            spec = SIMULATIONS[simulation]
            organs = spec["organs"]
            frames = self._frames()
            volume = self.volume.currentNode()
            if volume is None:
                raise ValueError("Select a chest CT loaded in Slicer.")
            if not self.output.text.strip():
                raise ValueError("Choose the output folder.")
            heart_segmenter = self._heart_segmenter()
            simpleware_exe = self.simpleware_exe.text.strip()
            if (
                "cardiac" in organs and heart_segmenter == "simpleware"
                and simpleware_exe and not Path(simpleware_exe).is_file()
            ):
                raise ValueError(
                    f"Simpleware Medical executable not found: {simpleware_exe}"
                )
            license_number = self.license_number.text.strip()
            totalsegmentator = (
                "cardiac" in organs and heart_segmenter == "totalsegmentator-academic"
            )
            if totalsegmentator and not (license_number or totalsegmentator_license_set()):
                raise ValueError(
                    "TotalSegmentator's heartchambers_highres model needs an "
                    "academic license (free, non-commercial), and none is set. "
                    "Request one at "
                    "https://backend.totalsegmentator.com/license-academic/ and "
                    "enter it in the TotalSegmentator license field, or choose "
                    "another heart segmenter."
                )
            vtp_dir, ct_dir, usd_dir = self.logic.output_directories(
                Path(self.output.text.strip()),
                self.surface_folder.text.strip(),
                # Only checked when the 4D-CT is written.
                self.ct_folder.text.strip() if self.ct_enabled.checked else "CT",
            )
            name = re.sub(r"[^A-Za-z0-9_-]+", "_", volume.GetName()).strip("_") or "CT"
            usd_name = (
                self.logic.usd_file_name(
                    self.usd_name.text, name.replace("-", "_"), spec["usd_suffix"]
                )
                if self.usd_enabled.checked else None
            )
            weights_dir = self.logic.weights_directory()
            downloads = []
            if not self.logic.weights_present(weights_dir, simulation):
                downloads.append(
                    "The pretrained "
                    + " and ".join(ORGANS[organ]["network"] for organ in organs)
                    + f" network(s) are downloaded once into {weights_dir}."
                )
            if totalsegmentator and not totalsegmentator_heart_model_present():
                downloads.append(
                    "TotalSegmentator downloads the models it runs (total, "
                    "lung_vessels, body, heartchambers_highres and "
                    "tissue_4_types; about 2 GB) once into "
                    f"{totalsegmentator_home()}."
                )
            if downloads and not slicer.util.confirmOkCancelDisplay(
                " ".join(downloads) + " Continue?",
                windowTitle="MONAI-Physio Simulation",
            ):
                return
            self._save_settings()
            self.helper.log.clear()
            if volume.GetParentTransformNode() is not None:
                self.helper.log.appendPlainText(
                    "Note: the CT's parent transform is not applied; harden it "
                    "first to simulate in the transformed space."
                )
            self.work = tempfile.TemporaryDirectory(prefix=f"slicer-{simulation}-")
            image = Path(self.work.name) / "ct.nrrd"
            self.logic.write_volume(volume, image)
            self.color = self.logic.anatomy_color(organs[0])
            self.heart_color = self.logic.anatomy_color("cardiac")
            arguments = self.logic.worker_arguments(
                image, name, weights_dir, vtp_dir,
                ct_dir if self.ct_enabled.checked else None,
                usd_dir if self.usd_enabled.checked else None,
                self._usd_color_mode(), self.color,
                frames, self._playback_rate(), usd_name,
                simulation, heart_segmenter, simpleware_exe or None,
                self.heart_color, self.cardiac_rate.value,
                usd_dir / "Motion" if self.motion_enabled.checked else None,
            )
            self.vtp_dir = vtp_dir
            self.run_simulation = simulation
            self.helper.log.appendPlainText(
                f"Simulating {simulation} motion for '{volume.GetName()}'"
            )
            self.usd = None  # "View USD" must not open that of an earlier run.
            # The shape-model fit downloads registration weights into
            # ./network_weights; run in the cache so they land beside the
            # pretrained network instead of wherever Slicer was started.
            self.helper.start_worker(
                python_slicer(), arguments, weights_dir.parent,
                {LICENSE_ENVIRONMENT: license_number}
                if totalsegmentator and license_number else None,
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
        if not success or self.vtp_dir is None:
            return
        try:
            result_file = self.vtp_dir / "result.json"
            result = json.loads(result_file.read_text(encoding="utf-8"))
            self.usd = Path(result["usd"]) if result.get("usd") else None
            for node in self.created:
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)
            self.created = self.logic.load_results(
                result, self.color, self.run_simulation, self.heart_color
            )
            surfaces = len(result["surfaces"]) + len(result.get("heart_surfaces") or [])
            self.helper.log.appendPlainText(
                f"Loaded {surfaces} surfaces"
                + (f", {len(result['images'])} CT volumes" if result["images"] else "")
                + (f", {len(result['motion'])} motion fields" if result["motion"] else "")
                + " as sequences."
                + (f" USD: {result['usd']}" if result.get("usd") else "")
            )
        except Exception as exc:
            self.helper.log.appendPlainText(f"Could not load results: {exc}")
            slicer.util.errorDisplay(f"Could not load results: {exc}")

    def cleanup(self) -> None:
        self.helper.cleanup()
        self._cleanup_work()


class MONAIPhysioSimulationTest(ScriptedLoadableModuleTest):
    """Check the worker command line for each output combination."""

    def runTest(self) -> None:
        self.test_arguments()
        self.test_cardiac_arguments()
        self.test_combined_arguments()
        self.test_totalsegmentator_license_and_models()
        self.test_motion_fields_load_as_transforms()

    def test_totalsegmentator_license_and_models(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as home, patch.dict(
            os.environ, {"TOTALSEG_HOME_DIR": home, LICENSE_ENVIRONMENT: ""}
        ):
            os.environ.pop("TOTALSEG_WEIGHTS_PATH", None)
            config = Path(home) / "config.json"
            self.assertFalse(totalsegmentator_license_set())
            config.write_text(json.dumps({"license_number": ""}), encoding="utf-8")
            self.assertFalse(totalsegmentator_license_set())
            config.write_text("not json", encoding="utf-8")
            self.assertFalse(totalsegmentator_license_set())
            config.write_text(
                json.dumps({"license_number": "aca_TEST"}), encoding="utf-8"
            )
            self.assertTrue(totalsegmentator_license_set())
            config.unlink()
            os.environ[LICENSE_ENVIRONMENT] = "aca_TEST"
            self.assertTrue(totalsegmentator_license_set())
            self.assertFalse(totalsegmentator_heart_model_present())
            model = Path(home) / "nnunet/results" / (
                f"{TOTALSEGMENTATOR_HEART_MODEL}_1559subj"
            )
            model.mkdir(parents=True)
            self.assertTrue(totalsegmentator_heart_model_present())

    def test_motion_fields_load_as_transforms(self) -> None:
        """The motion of each frame moves points as the file says, in step with the
        surfaces."""
        import numpy as np
        import SimpleITK as sitk
        import vtk

        scene = slicer.mrmlScene
        before = {scene.GetNthNode(i).GetID() for i in range(scene.GetNumberOfNodes())}
        try:
            with tempfile.TemporaryDirectory() as temporary:
                surfaces, motion = [], []
                for frame in range(3):
                    sphere = vtk.vtkSphereSource()
                    writer = vtk.vtkXMLPolyDataWriter()
                    surfaces.append(str(Path(temporary) / f"surface{frame}.vtp"))
                    writer.SetFileName(surfaces[-1])
                    writer.SetInputConnection(sphere.GetOutputPort())
                    writer.Write()
                    field = sitk.GetImageFromArray(
                        np.full((4, 4, 4, 3), (1.0, 2.0, 3.0), np.float32) * frame,
                        isVector=True,
                    )
                    field.SetSpacing((5.0, 5.0, 5.0))
                    motion.append(str(Path(temporary) / f"motion{frame}.mha"))
                    sitk.WriteImage(field, motion[-1])
                created = MONAIPhysioSimulationLogic().load_results({
                    "stages": [0.0, 0.25, 0.5], "frames_per_second": 4.0,
                    "surfaces": surfaces, "images": [], "motion": motion,
                }, simulation="cardiac")
            browser, field = created[0], created[-1]
            self.assertEqual(field.GetName(), "Heart motion")
            self.assertTrue(field.IsA("vtkMRMLGridTransformNode"))
            for frame in (2, 1):
                browser.SetSelectedItemNumber(frame)
                to_world = vtk.vtkGeneralTransform()
                field.GetTransformToWorld(to_world)
                moved = np.array(to_world.TransformPoint(-5.0, -5.0, 5.0))
                # The file is in LPS and the scene in RAS.
                np.testing.assert_allclose(
                    moved - (-5.0, -5.0, 5.0), np.array([-1.0, -2.0, 3.0]) * frame,
                    atol=1e-5,
                )
        finally:
            added = [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]
            for node in added:
                if node.GetID() not in before and scene.IsNodePresent(node):
                    scene.RemoveNode(node)

    def test_arguments(self) -> None:
        logic = MONAIPhysioSimulationLogic
        minimal = logic.worker_arguments(
            Path("ct.nrrd"), "CT", Path("w"), Path("vtp")
        )
        self.assertTrue(Path(minimal[1]).is_file())
        for flag in ("--ct-dir", "--motion-dir", "--usd-dir", "--segmenter"):
            self.assertNotIn(flag, minimal)
        vtp, ct, usd = logic.output_directories(Path("out"))
        self.assertEqual((vtp, ct, usd), (Path("out/VTP"), Path("out/CT"), Path("out")))
        self.assertEqual(
            logic.output_directories(Path("out"), "Meshes", "CT4D")[:2],
            (Path("out/Meshes"), Path("out/CT4D")),
        )
        for bad in ("", "..", "a/b", "a\\b"):
            with self.assertRaises(ValueError):
                logic.output_directories(Path("out"), bad)
        self.assertEqual(logic.usd_file_name("", "Chest_CT"), "Chest_CT_respiration.usd")
        self.assertEqual(logic.usd_file_name("Lungs", "x"), "Lungs.usd")
        self.assertEqual(logic.usd_file_name("Lungs.usdc", "x"), "Lungs.usdc")
        for bad in ("2lungs.usd", "my lungs.usd", "a/b.usd"):
            with self.assertRaises(ValueError):
                logic.usd_file_name(bad, "x")
        full = logic.worker_arguments(
            Path("ct.nrrd"), "CT", Path("w"), vtp, ct, usd, "anatomy",
            (0.5, 0.5, 0.5), motion_dir=Path("Motion"),
        )
        for flag in ("--ct-dir", "--motion-dir", "--usd-dir", "--usd-colors"):
            self.assertIn(flag, full)
        self.assertEqual(full[full.index("--usd-colors") + 1], "anatomy")

    def test_cardiac_arguments(self) -> None:
        logic = MONAIPhysioSimulationLogic
        self.assertEqual(
            logic.usd_file_name("", "Chest_CT", "heartbeat"), "Chest_CT_heartbeat.usd"
        )
        default = logic.worker_arguments(
            Path("ct.nrrd"), "CT", Path("w"), Path("vtp"), simulation="cardiac",
        )
        self.assertEqual(
            default[default.index("--segmenter") + 1], "totalsegmentator-academic"
        )
        simpleware = logic.worker_arguments(
            Path("ct.nrrd"), "CT", Path("w"), Path("vtp"),
            simulation="cardiac", heart_segmenter="simpleware",
            simpleware_exe="C:/sw/Console.exe",
        )
        self.assertTrue(Path(simpleware[1]).is_file())
        self.assertEqual(Path(simpleware[1]).name, "cardiac_simulation_worker.py")
        self.assertEqual(simpleware[simpleware.index("--segmenter") + 1], "simpleware")
        self.assertEqual(
            simpleware[simpleware.index("--simpleware-exe") + 1], "C:/sw/Console.exe"
        )
        nvsegment = logic.worker_arguments(
            Path("ct.nrrd"), "CT", Path("w"), Path("vtp"),
            simulation="cardiac", heart_segmenter="nvsegment",
            simpleware_exe="C:/sw/Console.exe",
        )
        self.assertEqual(nvsegment[nvsegment.index("--segmenter") + 1], "nvsegment")
        self.assertNotIn("--simpleware-exe", nvsegment)
        totalsegmentator = logic.worker_arguments(
            Path("ct.nrrd"), "CT", Path("w"), Path("vtp"),
            simulation="cardiac", heart_segmenter="totalsegmentator-academic",
        )
        self.assertEqual(
            totalsegmentator[totalsegmentator.index("--segmenter") + 1],
            "totalsegmentator-academic",
        )

    def test_combined_arguments(self) -> None:
        logic = MONAIPhysioSimulationLogic
        combined = logic.worker_arguments(
            Path("ct.nrrd"), "CT", Path("w"), Path("vtp"), Path("ct"), Path("usd"),
            "slicer", LUNG_COLOR, 40, 12.0, None, "combined", "nvsegment", None,
            HEART_COLOR, 60.0,
        )
        self.assertEqual(Path(combined[1]).name, "combined_simulation_worker.py")
        self.assertTrue(Path(combined[1]).is_file())
        self.assertEqual(combined[combined.index("--cycles-per-minute") + 1], "12")
        self.assertEqual(
            combined[combined.index("--cardiac-cycles-per-minute") + 1], "60"
        )
        self.assertEqual(combined[combined.index("--segmenter") + 1], "nvsegment")
        self.assertIn("--slicer-heart-color", combined)
        self.assertEqual(
            logic.usd_file_name("", "Chest_CT", "simulation"),
            "Chest_CT_simulation.usd",
        )
