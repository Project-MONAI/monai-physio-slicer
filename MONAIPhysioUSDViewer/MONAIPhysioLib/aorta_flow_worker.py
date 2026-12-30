# SPDX-License-Identifier: Apache-2.0
"""Simulate aortic blood flow driven by the simulated heart of one chest CT.

Combines MONAI-Physio 2026.12's cardiac tutorial 0 with Tutorials 19-21 on a
CT the user selected in Slicer, in four steps, each in its own process (the
segmenters and registration hold memory that only the end of a process
returns):

1. heart: segment the heart and predict one heartbeat (cardiac_simulation_worker,
   without the 4D-CT or USD).
2. inflow: warp the left ventricle (LV) through the heart's motion, as
   Tutorial 13 warps its labelmap, and turn its volume loss into the aortic
   inflow (AortaProcessFlow.lv_volumes_ml and lv_inflow), as Tutorials 19-21 do.
3. aorta: segment the aorta and its arch branches (brachiocephalic trunk, left
   common carotid and left subclavian arteries), or take them from the heart
   step's TotalSegmentator labelmap.
4. flow: simulate the 1D rigid-wall (Tutorial 19), 3D rigid-wall (Tutorial 20)
   or 3D fluid-structure interaction (Tutorial 21) flow, save it as the
   tutorials do, and write the per-frame files Slicer loads (aorta_flow_views).

Writes ``result.json`` in the output folder listing the outputs. With
``--reuse``, a step whose recorded inputs (``steps.json``) match and whose
outputs exist is skipped, unless a step it depends on ran. Run with
PythonSlicer::

    python aorta_flow_worker.py --image CT.nrrd --name NAME --weights-dir DIR
        --output-dir DIR [--model 1d|3d|fsi] [--frames N] [--heart-rate BPM]
        [--systolic MMHG] [--diastolic MMHG]
        [--heart-segmenter totalsegmentator-academic|simpleware|nvsegment]
        [--simpleware-exe PATH] [--aorta-segmenter totalsegmentator|nvsegment]
        [--reuse]

The flow results are those of the tutorials' educational models: rigid or
simple elastic walls, a Newtonian fluid, outlet parameters assumed and
calibrated to the input blood pressure; time and mesh convergence of the 3D
models are not established.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from respiratory_simulation_worker import (  # noqa: E402
    PhaseProgress,
    crop_to_mask,
    cycle_stages,
    exit_with_parent,
    progress,
    read_ct,
    release_memory,
    set_progress_range,
)

MODELS = ("1d", "3d", "fsi")
DEFAULT_MODEL = MODELS[0]
HEART_SEGMENTERS = ("totalsegmentator-academic", "simpleware", "nvsegment")
AORTA_SEGMENTERS = ("totalsegmentator", "nvsegment")
DEFAULT_FRAMES = 10
# The example patient of Tutorials 19-21 (parameters_chest_3d_ct.py): inputs
# the outlets are calibrated to, not simulation results.
DEFAULT_HEART_RATE_BPM = 60.0
DEFAULT_SYSTOLIC_MMHG = 112.0
DEFAULT_DIASTOLIC_MMHG = 78.0

# Run settings of Tutorials 19-21 (parameters_chest_3d_ct.py).
BEATS = 3
DT_S = {"3d": 0.005, "fsi": 0.0025}
ELEMENT_SIZE_MM = 2.0
FSI_SPACING_MM = 1.25
FRAME_INTERVAL_S = 0.03
# Format of the flow step's Slicer views (views.json); a change reruns the
# flow step of a reused folder. 2: views.json records the root inlet. 3: the
# lumen of a moving wall has its displacement.
VIEWS_VERSION = 3
# The line a step's child process prints once the step has written all its
# outputs, and how long the parent then waits for that process to exit. A
# finished process has at times not exited: the 3D flow step's waited for a
# click on VTK's leak report (worker_main now has VTK print it), and a
# respiratory worker once took 17 minutes. The run then goes on without it.
# A step's process normally exits within seconds.
STEP_DONE = "STEP DONE"
EXIT_GRACE_S = 60.0

# Stages of the heartbeat whose LV volume gives the inflow: Tutorial 13's
# labelmaps give 100 frames over three beats, about 33 per beat; 50 is the
# most the stage file names allow (respiratory_simulation_worker.MAX_FRAMES).
INFLOW_STAGES = 50
# Margin kept around the heart when cropping the LV for its warp: past the
# heart's 2 mm slip layer and its normal fade, which reaches about twice the
# heart's normal motion (a few mm).
INFLOW_MARGIN_MM = 20.0
LV_ID = 1  # Simpleware ASCardio's left ventricle (cardiac_simulation_worker)

# Labels of the aorta labelmap this worker writes, whatever the segmenter.
AORTA_ID = 1
BRANCH_IDS = {"BCT": 2, "LCCA": 3, "LSA": 4}
# Organ names of each segmenter's taxonomy. TotalSegmentator's licensed
# heartchambers_highres task labels the aortic root highres_aorta.
AORTA_NAMES = {
    "totalsegmentator": {
        "aorta": ("aorta", "highres_aorta"),
        "BCT": "brachiocephalic_trunk",
        "LCCA": "common_carotid_artery_left",
        "LSA": "left_subclavian_artery",
    },
    "nvsegment": {
        "aorta": ("aorta",),
        "BCT": "brachiocephalic_trunk",
        "LCCA": "common_carotid_artery_left",
        "LSA": "subclavian_artery_left",
    },
}

STEPS = ("heart", "inflow", "aorta", "flow")
# Share of the progress bar each step reports into.
PROGRESS = {"heart": (0, 45), "inflow": (45, 55), "aorta": (55, 65), "flow": (65, 100)}


def reuses_heart_segmentation(heart_segmenter: str, aorta_segmenter: str) -> bool:
    """Whether the aorta is taken from the heart step's labelmap: the licensed
    TotalSegmentator run also performs the 'total' task that labels it."""
    return (
        heart_segmenter == "totalsegmentator-academic"
        and aorta_segmenter == "totalsegmentator"
    )


def dependencies(args: argparse.Namespace) -> dict[str, tuple[str, ...]]:
    """Steps whose outputs each step reads."""
    aorta = (
        ("heart",)
        if reuses_heart_segmentation(args.heart_segmenter, args.aorta_segmenter)
        else ()
    )
    return {"heart": (), "inflow": ("heart",), "aorta": aorta, "flow": ("inflow", "aorta")}


def step_inputs(args: argparse.Namespace, ct_sha256: str) -> dict[str, dict[str, Any]]:
    """What each step's result depends on, besides the steps it reads."""
    try:
        version = importlib.metadata.version("monai-physio")
    except importlib.metadata.PackageNotFoundError:
        version = None
    common = {"ct_sha256": ct_sha256, "name": args.name, "monai_physio": version}
    return {
        "heart": {
            **common,
            "heart_segmenter": args.heart_segmenter,
            "simpleware_exe": args.simpleware_exe,
            "frames": args.frames,
            "heart_rate_bpm": args.heart_rate,
        },
        "inflow": {**common, "heart_rate_bpm": args.heart_rate,
                   "stages": INFLOW_STAGES},
        "aorta": {
            **common,
            "aorta_segmenter": args.aorta_segmenter,
            "from_heart": reuses_heart_segmentation(
                args.heart_segmenter, args.aorta_segmenter
            ),
        },
        "flow": {
            **common,
            "model": args.model,
            "heart_rate_bpm": args.heart_rate,
            "systolic_mmhg": args.systolic,
            "diastolic_mmhg": args.diastolic,
            "views": VIEWS_VERSION,
        },
    }


def steps_to_run(
    inputs: dict[str, dict[str, Any]],
    recorded: dict[str, Any],
    outputs_exist: dict[str, bool],
    depends: dict[str, tuple[str, ...]],
    reuse: bool,
) -> list[str]:
    """Steps that must run: all without reuse; otherwise those whose inputs
    changed or outputs are missing, and every step that reads one of them."""
    run: list[str] = []
    for step in STEPS:
        if (
            not reuse
            or recorded.get(step) != inputs[step]
            or not outputs_exist[step]
            or any(d in run for d in depends[step])
        ):
            run.append(step)
    return run


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Layout:
    """The output folder's files."""

    def __init__(self, output_dir: Path, name: str, model: str) -> None:
        self.root = output_dir
        self.name = name
        self.heart = output_dir / "heart"
        self.inflow = output_dir / "inflow"
        self.aorta = output_dir / "aorta"
        self.flow = output_dir / f"flow_{model}"
        self.slicer = self.flow / "slicer"
        self.steps = output_dir / "steps.json"
        self.result = output_dir / "result.json"

    @property
    def heart_result(self) -> Path:
        return self.heart / "result.json"

    @property
    def heart_labelmap(self) -> Path:
        return self.heart / f"{self.name}_heart_labelmap.mha"

    @property
    def heart_mask(self) -> Path:
        return self.heart / f"{self.name}_heart_mask.mha"

    @property
    def segmentation(self) -> Path:
        return self.heart / f"{self.name}_segmentation.mha"

    @property
    def inflow_json(self) -> Path:
        return self.inflow / "inflow.json"

    @property
    def aorta_labelmap(self) -> Path:
        return self.aorta / "aorta_labelmap.mha"

    @property
    def aorta_json(self) -> Path:
        return self.aorta / "aorta.json"

    @property
    def views_json(self) -> Path:
        return self.flow / "views.json"

    @property
    def flow_usd(self) -> Path:
        return self.flow / "aorta_flow.usd"

    def outputs(self, step: str) -> list[Path]:
        return {
            "heart": [self.heart_result, self.heart_labelmap, self.heart_mask,
                      self.segmentation],
            "inflow": [self.inflow_json],
            "aorta": [self.aorta_labelmap, self.aorta_json],
            "flow": [self.views_json, self.flow / "summary.json", self.flow_usd],
        }[step]


# ─────────────────────────────── Steps ─────────────────────────────────────


def run_heart(args: argparse.Namespace, layout: Layout) -> None:
    """Segment the heart and predict one heartbeat with the cardiac worker."""
    import cardiac_simulation_worker as cardiac

    argv = [
        "--image", str(args.image), "--name", args.name,
        "--weights-dir", str(args.weights_dir), "--vtp-dir", str(layout.heart),
        "--frames", str(args.frames), "--cycles-per-minute", f"{args.heart_rate:g}",
        "--segmenter", args.heart_segmenter,
        "--progress-range", *(str(v) for v in PROGRESS["heart"]),
    ]
    if args.simpleware_exe:
        argv += ["--simpleware-exe", args.simpleware_exe]
    cardiac.main(argv)


def lv_inflow_series(volumes_ml: Any, heart_rate_bpm: float) -> dict[str, Any]:
    """Aortic inflow of a one-beat LV volume series (Tutorials 19-21)."""
    import numpy as np
    from monai_physio.aorta import AortaProcessFlow

    volumes = np.asarray(volumes_ml, dtype=np.float64)
    inflow, interval_s = AortaProcessFlow.lv_inflow(volumes, heart_rate_bpm)
    end_diastolic, end_systolic = float(volumes.max()), float(volumes.min())
    return {
        "lv_volume_ml": volumes.tolist(),
        "interval_s": interval_s,
        "inflow_m3_s": np.asarray(inflow).tolist(),
        "cardiac_output_l_min": float(np.mean(inflow)) * 6.0e4,
        "stroke_volume_ml": end_diastolic - end_systolic,
        "ejection_fraction": (end_diastolic - end_systolic) / end_diastolic
        if end_diastolic > 0 else 0.0,
        "peak_inflow_ml_s": float(np.max(inflow)) * 1e6,
    }


def inflow_start_s(inflow: dict[str, Any]) -> float:
    """Time (s) on the inflow's time axis, whose zero is heart stage 0, at
    which the flow workflows start their simulated time: the middle of the
    filling before the first ejection, so usually negative. Slicer adds it to
    the simulated time to show each flow frame with the heart at that moment
    of the heartbeat."""
    import numpy as np
    from monai_physio.aorta import AortaProcessFlow

    return float(AortaProcessFlow.beat_start_s(
        np.asarray(inflow["inflow_m3_s"]), float(inflow["interval_s"])
    ))


def run_inflow(args: argparse.Namespace, layout: Layout) -> None:
    """LV volume over the heartbeat, through the heart step's motion.

    The LV of the heart step's labelmap is warped through each stage's
    deformation, built as the cardiac worker builds the 4D-CT's (the same
    smoothing, restriction outside the heart and shared fade boundary), with
    nearest-neighbor interpolation, as Tutorial 13 warps its labelmap. Only
    the heart and its surroundings are warped, to keep the fields small.
    """
    import cardiac_simulation_worker as cardiac
    import itk
    import numpy as np
    from monai_physio import (
        MONAIPhysioBase,
        WorkflowInferMovement,
        WorkflowInferPhysicsNeMo,
    )
    from monai_physio.aorta import AortaProcessFlow
    from respiratory_simulation_worker import predict_stages

    heart_labels = itk.imread(str(layout.heart_labelmap))
    labels = itk.array_from_image(heart_labels)
    if not np.any(labels == LV_ID):
        raise RuntimeError(
            "The heart segmentation has no left ventricle, so the aortic inflow "
            "cannot be measured. NV-Segment-CTMR often returns the heart as one "
            "region on non-contrast CTs; choose another heart segmenter."
        )
    heart_mask = itk.imread(str(layout.heart_mask))
    lv = itk.image_from_array((labels == LV_ID).astype(np.uint8))
    lv.CopyInformation(heart_labels)
    lv_crop, mask_crop = crop_to_mask(
        [lv, heart_mask], itk.array_view_from_image(heart_mask) > 0, INFLOW_MARGIN_MM
    )

    layout.inflow.mkdir(parents=True, exist_ok=True)
    progress(1, f"Warping the left ventricle through {INFLOW_STAGES} heart stages")
    phases = PhaseProgress()
    MONAIPhysioBase.set_progress_callback(phases)
    movement = WorkflowInferMovement(
        WorkflowInferPhysicsNeMo(
            model_directory=args.weights_dir / cardiac.WEIGHTS_SUBFOLDER,
            epoch=None, log_level=logging.INFO,
        ),
        log_level=logging.INFO,
    )
    movement.set_warp_interpolation("nearest")
    movement.set_warp_background_value(0.0)
    movement.set_smoothing_sigma_mm(cardiac.SMOOTHING_SIGMA_MM)
    movement.set_normal_fade_ratio(cardiac.NORMAL_FADE_RATIO)
    warped = predict_stages(
        movement, phases, 2, 90,
        shape_parameters=layout.heart / f"{args.name}_heart.json",
        stages=cycle_stages(INFLOW_STAGES),
        output_directory=layout.inflow,
        fitted_reference_mesh=layout.heart / f"{args.name}_heart_ssm_surface.vtp",
        reference_image=lv_crop,
        exterior_mask=mask_crop,
    )
    MONAIPhysioBase.set_progress_callback(None)
    # The stage surfaces repeat the heart step's motion; only the LV is kept.
    for surface in warped["predicted_surfaces"]:
        Path(surface).unlink(missing_ok=True)
    volumes = AortaProcessFlow.lv_volumes_ml(
        (itk.imread(str(f)) for f in warped["warped_images"]), [LV_ID]
    )
    inflow = lv_inflow_series(volumes, args.heart_rate)
    inflow["stages"] = cycle_stages(INFLOW_STAGES)
    inflow["lv_files"] = [str(f) for f in warped["warped_images"]]
    layout.inflow_json.write_text(json.dumps(inflow, indent=2), encoding="utf-8")
    print(
        f"Left ventricle {min(volumes):.1f}-{max(volumes):.1f} mL over the beat: "
        f"stroke volume {inflow['stroke_volume_ml']:.1f} mL, ejection fraction "
        f"{100 * inflow['ejection_fraction']:.0f}%, peak inflow "
        f"{inflow['peak_inflow_ml_s']:.0f} mL/s, cardiac output "
        f"{inflow['cardiac_output_l_min']:.2f} L/min at "
        f"{args.heart_rate:g} beats per minute",
        flush=True,
    )
    progress(100, "Aortic inflow measured")


def aorta_segmenter(name: str, log_level: int) -> Any:
    """The segmenter whose labels hold the aorta and its arch branches."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "The aorta segmenter needs a CUDA GPU that the installed PyTorch "
            "supports. Pick a PyTorch build for this GPU in the setup menu."
        )
    if name == "totalsegmentator":
        from monai_physio import SegmentChestTotalSegmentator

        # Its open 'total' task labels the aorta and its branches; the
        # licensed tasks are not needed (has_academic_license stays False).
        return SegmentChestTotalSegmentator(log_level=log_level)
    from monai_physio import SegmentNVSegmentCTMRI

    return SegmentNVSegmentCTMRI(log_level=log_level)


def aorta_labelmap(segmentation: Any, taxonomy: Any, segmenter: str) -> tuple[Any, list[str]]:
    """The aorta (AORTA_ID) and arch branches (BRANCH_IDS) of a segmentation.

    Returns the labelmap and the names of the branches found.
    """
    import itk
    import numpy as np

    names = AORTA_NAMES[segmenter]
    source = itk.array_view_from_image(segmentation)
    result = np.zeros(source.shape, dtype=np.uint8)
    aorta_ids = [taxonomy.label_id(name) for name in names["aorta"]]
    result[np.isin(source, aorta_ids)] = AORTA_ID
    if not result.any():
        raise RuntimeError("The segmenter found no aorta in this CT.")
    found = []
    for branch, label in BRANCH_IDS.items():
        voxels = (source == taxonomy.label_id(names[branch])) & (result == 0)
        if voxels.any():
            result[voxels] = label
            found.append(branch)
    image = itk.image_from_array(result)
    image.CopyInformation(segmentation)
    return image, found


def run_aorta(args: argparse.Namespace, layout: Layout) -> None:
    """Segment the aorta and its arch branches, or take them from the heart step."""
    import itk

    layout.aorta.mkdir(parents=True, exist_ok=True)
    if reuses_heart_segmentation(args.heart_segmenter, args.aorta_segmenter):
        from monai_physio import SegmentChestTotalSegmentator

        progress(10, "Taking the aorta from the heart step's TotalSegmentator labels")
        segmentation = itk.imread(str(layout.segmentation))
        taxonomy = SegmentChestTotalSegmentator(log_level=logging.WARNING).taxonomy
    else:
        segmenter = aorta_segmenter(args.aorta_segmenter, logging.INFO)
        progress(5, f"Segmenting the aorta with {args.aorta_segmenter}")
        segmentation = segmenter.segment(read_ct(args.image))["labelmap"]
        taxonomy = segmenter.taxonomy
        del segmenter
        release_memory()
    labelmap, branches = aorta_labelmap(segmentation, taxonomy, args.aorta_segmenter)
    itk.imwrite(labelmap, str(layout.aorta_labelmap), compression=True)
    missing = [b for b in BRANCH_IDS if b not in branches]
    if missing:
        print(
            f"Warning: no {', '.join(missing)} found next to the aorta; the flow "
            "has no outlet there.",
            flush=True,
        )
    layout.aorta_json.write_text(
        json.dumps({"branches": branches, "segmenter": args.aorta_segmenter}),
        encoding="utf-8",
    )
    progress(100, f"Aorta segmented with branches {', '.join(branches) or 'none'}")


def flow_workflow(model: str, flow_parameters: Any, branches: list[str]) -> Any:
    """The configured MONAI-Physio flow workflow, as in Tutorials 19-21."""
    from monai_physio.aorta import (
        AortaWorkflowSimulateFlow1DNS,
        AortaWorkflowSimulateFlow3DNS,
        AortaWorkflowSimulateFlowFSINS,
    )

    workflow_class = {
        "1d": AortaWorkflowSimulateFlow1DNS,
        "3d": AortaWorkflowSimulateFlow3DNS,
        "fsi": AortaWorkflowSimulateFlowFSINS,
    }[model]
    workflow = workflow_class(flow_parameters, log_level=logging.INFO)
    workflow.set_aorta_label_ids((AORTA_ID,))
    workflow.set_branch_label_ids({b: BRANCH_IDS[b] for b in branches})
    workflow.set_beats(BEATS)
    if model != "1d":
        workflow.set_dt_s(DT_S[model])
        workflow.set_element_size_mm(ELEMENT_SIZE_MM)
        workflow.set_frame_interval_s(FRAME_INTERVAL_S)
    if model == "fsi":
        workflow.set_spacing_mm(FSI_SPACING_MM)
    return workflow


def run_flow(args: argparse.Namespace, layout: Layout) -> None:
    """Simulate the flow and write its USD file, series and Slicer's views."""
    import aorta_flow_views as views
    import itk
    import numpy as np
    from monai_physio import MONAIPhysioBase
    from monai_physio.aorta import AortaFlowParameters, AortaVisualizeFlowNS

    if args.model != "1d":
        from monai_physio import WarpCuDssFactor

        print(f"NVIDIA cuDSS: {WarpCuDssFactor.find_library()}", flush=True)
    inflow = json.loads(layout.inflow_json.read_text(encoding="utf-8"))
    branches = json.loads(layout.aorta_json.read_text(encoding="utf-8"))["branches"]
    flow_parameters = AortaFlowParameters(
        heart_rate_bpm=args.heart_rate,
        systolic_pressure_mmhg=args.systolic,
        diastolic_pressure_mmhg=args.diastolic,
    )
    workflow = flow_workflow(args.model, flow_parameters, branches)
    phases = PhaseProgress()
    phases.phase(1, 85)
    MONAIPhysioBase.set_progress_callback(phases)
    progress(1, f"Simulating {args.model.upper()} blood flow over {BEATS} beats")
    result = workflow.process(
        itk.imread(str(layout.aorta_labelmap)),
        inflow_m3_s=np.asarray(inflow["inflow_m3_s"]),
        inflow_interval_s=float(inflow["interval_s"]),
    )
    MONAIPhysioBase.set_progress_callback(None)

    progress(86, "Writing the results")
    visualize = AortaVisualizeFlowNS(log_level=logging.INFO)
    saved = visualize.save_series(result, str(layout.flow))
    if args.model == "1d":
        saved["usd"] = visualize.save_flow_usd_1d(
            result, str(layout.flow_usd), frame_interval_s=FRAME_INTERVAL_S
        )
    else:
        saved["usd"] = visualize.save_flow_usd(result, str(layout.flow_usd))
    saved["plot"] = visualize.save_plots(result, str(layout.flow))
    summary = result["summary"]
    print(
        "Input pressure {input_systolic_mmhg:.0f}/{input_diastolic_mmhg:.0f} mmHg; "
        "simulated root pressure {root_systolic_mmhg:.1f}/{root_diastolic_mmhg:.1f} "
        "mmHg (mean {root_mean_mmhg:.1f}); stroke volume {stroke_volume_ml:.1f} mL"
        .format(**summary),
        flush=True,
    )

    progress(90, "Writing the frames Slicer loads")
    beat_s = 60.0 / args.heart_rate
    if args.model == "1d":
        frames = views.write_views_1d(
            result["geometry"], result["series"], beat_s, layout.slicer,
            FRAME_INTERVAL_S,
        )
        surface = layout.slicer / "lumen_surface.vtp"
        result["geometry"]["surface"].save(str(surface))
        frames["lumen_surface"] = str(surface)
    else:
        frames = views.write_views_3d(
            result["mesh"], result["frames"], result["geometry"]["ports"],
            layout.slicer, FRAME_INTERVAL_S,
        )
    frames["inlet"] = views.inlet(result["geometry"]["ports"]["root"])
    frames["frame_interval_s"] = FRAME_INTERVAL_S
    frames["inflow_start_s"] = inflow_start_s(inflow)
    frames["files"] = {k: str(v) for k, v in saved.items()}
    layout.views_json.write_text(json.dumps(frames), encoding="utf-8")
    progress(100, "Flow simulated")


STEP_FUNCTIONS = {
    "heart": run_heart, "inflow": run_inflow, "aorta": run_aorta, "flow": run_flow,
}


# ───────────────────────────── Orchestration ───────────────────────────────


def wait_for_step(
    command: list[str], step: str, exit_grace_s: float = EXIT_GRACE_S,
) -> None:
    """Run a step's child process, passing its output on, until it exits or,
    once it has printed STEP_DONE, has not exited within exit_grace_s.

    The step's outputs are complete when STEP_DONE is printed, so a process
    that then does not exit is stopped if it can be and otherwise left
    behind, with a note: the run does not wait for it. Its output goes
    through a pipe of this process, not the module's, so a process left
    behind does not keep the module waiting for its output to close.

    Raises RuntimeError when the process exits with an error.
    """
    sys.stdout.flush()
    child = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    done = threading.Event()
    output = getattr(sys.stdout, "buffer", None)

    def relay() -> None:
        for line in child.stdout:  # type: ignore[union-attr]
            if line.strip() == STEP_DONE.encode():
                done.set()
            elif output is not None:
                output.write(line)
                output.flush()
            else:  # a text-only stdout, as when a test captures it
                sys.stdout.write(line.decode(errors="replace"))

    reader = threading.Thread(target=relay, daemon=True)
    reader.start()
    done_at = None
    while True:
        try:
            code = child.wait(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            pass
        if done.is_set() and done_at is None:
            done_at = time.monotonic()
        if done_at is not None and time.monotonic() - done_at > exit_grace_s:
            code = None
            break
    if code is None:
        try:
            child.kill()
            child.wait(timeout=5.0)
            stopped = True
        except (OSError, subprocess.TimeoutExpired):
            stopped = False
        print(
            f"Note: the {step} step finished, but its process ({child.pid}) had "
            f"not exited after {exit_grace_s:.0f} s"
            + ("; it was stopped." if stopped else
               " and could not be stopped. It may hold GPU memory until it "
               "exits or the computer restarts."),
            flush=True,
        )
        return
    reader.join(timeout=5.0)
    if code != 0:
        raise RuntimeError(
            f"The {step} step failed (exit code {code}); see the messages above."
        )


def run_step_in_child(step: str, argv: list[str]) -> None:
    """Run one step in a child process whose output reaches the module."""
    wait_for_step(
        [sys.executable, "-u", str(Path(__file__).resolve()), *argv,
         "--step", step, "--progress-range", *(str(v) for v in PROGRESS[step])],
        step,
    )


def convergence(layout: Layout, heart_rate_bpm: float) -> Optional[dict[str, Any]]:
    """Time steps of the saved 3D or FSI flow that did not converge, or None
    for the 1D model, which iterates nothing.

    ``flow`` counts the steps whose linear flow solve missed its tolerance and
    ``wall`` (FSI) those whose fluid-wall coupling did, each in the whole run
    (``steps``) and in the last beat, the one Slicer shows (``shown``);
    ``wall_mismatch_um`` is the largest RMS distance between the fluid's and
    the wall's position of the surface they share in those steps.
    """
    import numpy as np

    run_json = layout.flow / "run.json"
    if not run_json.exists():
        return None
    run = json.loads(run_json.read_text(encoding="utf-8"))
    with np.load(layout.flow / "steps.npz") as series:
        times = series["times_s"]
        missed = {"flow": ~(series["residual"] <= run["gmres_tolerance"])}
        if "converged" in series.files:
            missed["wall"] = ~series["converged"]
            mismatch_m = series["coupling_residual_m"][missed["wall"]]
    shown = np.zeros(len(times), dtype=bool)
    shown[-round(60.0 / heart_rate_bpm / float(times[1] - times[0])):] = True
    result: dict[str, Any] = {"steps": len(times)}
    for name, steps in missed.items():
        result[name] = {"steps": int(steps.sum()), "shown": int((steps & shown).sum())}
    if "wall" in missed:
        result["wall_mismatch_um"] = float(mismatch_m.max(initial=0.0)) * 1e6
    return result


def collect_result(layout: Layout, model: str) -> dict[str, Any]:
    """The listing of every output the module loads."""
    heart = json.loads(layout.heart_result.read_text(encoding="utf-8"))
    inflow = json.loads(layout.inflow_json.read_text(encoding="utf-8"))
    aorta = json.loads(layout.aorta_json.read_text(encoding="utf-8"))
    flow = json.loads(layout.views_json.read_text(encoding="utf-8"))
    summary = json.loads((layout.flow / "summary.json").read_text(encoding="utf-8"))
    return {
        "model": model,
        "heart": {
            "stages": heart["stages"],
            "frames_per_second": heart["frames_per_second"],
            "surfaces": heart["surfaces"],
        },
        "inflow": {
            k: inflow[k] for k in (
                "stroke_volume_ml", "ejection_fraction", "peak_inflow_ml_s",
                "cardiac_output_l_min",
            )
        },
        "aorta": {"labelmap": str(layout.aorta_labelmap), **aorta},
        "flow": flow,
        "usd": str(layout.flow_usd),
        "convergence": convergence(layout, float(summary["heart_rate_bpm"])),
        "summary": summary,
    }


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--name", default="CT")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES,
                        help="heart frames per beat shown in Slicer")
    parser.add_argument("--heart-rate", type=float, default=DEFAULT_HEART_RATE_BPM,
                        help="the patient's heart rate (beats per minute)")
    parser.add_argument("--systolic", type=float, default=DEFAULT_SYSTOLIC_MMHG,
                        help="the patient's systolic blood pressure (mmHg)")
    parser.add_argument("--diastolic", type=float, default=DEFAULT_DIASTOLIC_MMHG,
                        help="the patient's diastolic blood pressure (mmHg)")
    parser.add_argument("--heart-segmenter", choices=HEART_SEGMENTERS,
                        default=HEART_SEGMENTERS[0])
    parser.add_argument("--simpleware-exe",
                        help="path to ConsoleSimplewareMedical.exe")
    parser.add_argument("--aorta-segmenter", choices=AORTA_SEGMENTERS,
                        default=AORTA_SEGMENTERS[0])
    parser.add_argument("--reuse", action="store_true",
                        help="skip steps whose inputs and outputs are unchanged")
    # Internal: the step a child process runs (see run_step_in_child).
    parser.add_argument("--step", choices=STEPS, help=argparse.SUPPRESS)
    parser.add_argument("--progress-range", type=float, nargs=2,
                        metavar=("LOW", "HIGH"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.heart_rate <= 0:
        parser.error("--heart-rate must be positive")
    if not 0 < args.diastolic < args.systolic:
        parser.error("--diastolic must be positive and below --systolic")
    cycle_stages(args.frames)  # checks the frame count
    layout = Layout(args.output_dir, args.name, args.model)

    if args.step is not None:
        if args.progress_range:
            set_progress_range(*args.progress_range)
        exit_with_parent()
        STEP_FUNCTIONS[args.step](args, layout)
        print(STEP_DONE, flush=True)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    layout.result.unlink(missing_ok=True)
    inputs = step_inputs(args, sha256_of(args.image))
    try:
        recorded = json.loads(layout.steps.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        recorded = {}
    outputs_exist = {
        step: all(p.exists() for p in layout.outputs(step)) for step in STEPS
    }
    run = steps_to_run(inputs, recorded, outputs_exist, dependencies(args), args.reuse)
    child_argv = list(sys.argv[1:] if argv is None else argv)
    for step in STEPS:
        if step not in run:
            progress(PROGRESS[step][1], f"Reusing the {step} step's results")
            continue
        # A step that fails leaves no record, so the next run repeats it.
        recorded.pop(step, None)
        layout.steps.write_text(json.dumps(recorded, indent=2), encoding="utf-8")
        run_step_in_child(step, child_argv)
        recorded[step] = inputs[step]
        layout.steps.write_text(json.dumps(recorded, indent=2), encoding="utf-8")
    result = collect_result(layout, args.model)
    layout.result.write_text(json.dumps(result), encoding="utf-8")
    progress(100, "Done")


if __name__ == "__main__":
    from worker_main import run_worker

    run_worker(main)
