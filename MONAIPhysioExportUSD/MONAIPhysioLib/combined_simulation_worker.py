# SPDX-License-Identifier: Apache-2.0
"""Simulate respiratory and cardiac motion together for one chest CT, for Slicer.

Follows MONAI-Physio 2026.11's
``tutorials/tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py`` on a CT
the user selected in Slicer: the lungs and the heart are each fitted with their
shape model and given their pretrained MeshGraphNet's motion, and the two
motions are composed in one deformation. Nothing here needs a 4D acquisition.
Writes the fitted lung and heart surfaces animated over one breathing cycle,
optionally the CT warped through it (4D-CT) and an animated USD holding both
organs, and ``result.json`` in the VTP folder listing them. Run with
PythonSlicer::

    python combined_simulation_worker.py --image CT.nrrd --name NAME
        --weights-dir DIR --vtp-dir DIR [--ct-dir DIR]
        [--segmenter simpleware|nvsegment|totalsegmentator|totalsegmentator-academic]
        [--simpleware-exe PATH]
        [--usd-dir DIR [--usd-colors slicer|anatomy]
            [--slicer-color R G B] [--slicer-heart-color R G B]]
        [--frames N] [--cycles-per-minute BREATHS] [--cardiac-cycles-per-minute BEATS]

The segmentation and shape-model fit of each organ are the single-organ
workers' (``respiratory_simulation_worker.py`` and
``cardiac_simulation_worker.py``, which document the segmenters), run one after
the other in child processes. The motion is then composed as in tutorial 13:
the heart's deformation is applied at the reference frame, the lungs' on top,
and each rendered frame interpolates the grid of breath phases x heartbeat
stages, with the heart beating independently of the breath. The sequence covers
one breathing cycle and a whole number of heartbeats, so it loops seamlessly.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardiac_simulation_worker as cardiac  # noqa: E402
import respiratory_simulation_worker as respiratory  # noqa: E402
from respiratory_simulation_worker import (  # noqa: E402
    PhaseProgress,
    fit_in_child_process,
    frames_per_second,
    gpu_status,
    progress,
    read_ct,
    release_memory,
    set_progress_range,
)

DEFAULT_FRAMES = 40
DEFAULT_BREATHS_PER_MINUTE = respiratory.DEFAULT_CYCLES_PER_MINUTE
DEFAULT_BEATS_PER_MINUTE = cardiac.DEFAULT_CYCLES_PER_MINUTE
# Frames are named by index, not by the 0.01 steps of the single workers.
MAX_FRAMES = 200
USD_COLORS = respiratory.USD_COLORS
USD_NAME_SUFFIX = "simulation"
# Cell labels of the two organs in the USD, and the prim names they give.
LUNG_LABEL, HEART_LABEL = 1, 2
USD_LABEL_NAMES = {LUNG_LABEL: "lung", HEART_LABEL: "heart"}

# The stages each network was trained on and is inferred at (tutorial 13):
# the TCIA-4DLung g000..g090 phases and ten stages of one heartbeat.
RESPIRATORY_STAGES = respiratory.cycle_stages(10)
CARDIAC_STAGES = respiratory.cycle_stages(10)
# Values from tutorial 13. Each rhythm's surface displacements are spread by a
# Gaussian into a continuous field; the lungs drive the whole thorax so keep
# their full reach, the heart sits in tissue that barely moves with it. The
# sliding at the pleura and pericardium is softened over a transition band that
# starts just past the labels, as in cardiac_simulation_worker.
RESPIRATORY_SIGMA_MM = 15.0
RESPIRATORY_FALLOFF_MM = RESPIRATORY_SIGMA_MM
CARDIAC_SIGMA_MM = 10.0
CARDIAC_FALLOFF_MM = 0.25 * CARDIAC_SIGMA_MM
DIRECTION_OFFSET_MM = cardiac.EXTERIOR_DIRECTION_OFFSET_MM
DIRECTION_TRANSITION_MM = cardiac.EXTERIOR_DIRECTION_TRANSITION_MM
# The deformation fields are sampled on the CT grid scaled by this factor: they
# are Gaussian-smoothed, so carry no finer detail, and a full-resolution field
# of a 512x512x526 scan costs 1.6 GB.
DEFORMATION_FIELD_SCALE = 0.3
# Shares of the progress bar: the child processes' fits (each child reports its
# own 0-60 into the range given here), then the combined prediction.
HEART_FIT_RANGE = (0.0, 50.0)
LUNG_FIT_RANGE = (30.0, 80.0)
PREDICT_START = 60


def heartbeats_per_cycle(
    frames: int, breaths_per_minute: float, beats_per_minute: float
) -> int:
    """Whole heartbeats over one breathing cycle, for a seamless loop.

    The sequence covers one breath, so the heart rate is rounded to the nearest
    whole number of beats per breath (at least one), which is the rate the
    animation plays. Showing a beat takes at least two frames.
    """
    if not 2 <= frames <= MAX_FRAMES:
        raise ValueError(f"Frames per cycle must be 2 to {MAX_FRAMES}.")
    if breaths_per_minute <= 0 or beats_per_minute <= 0:
        raise ValueError("Breaths and beats per minute must be positive.")
    beats = max(1, round(beats_per_minute / breaths_per_minute))
    if frames < 2 * beats:
        raise ValueError(
            f"{frames} frames cannot show {beats} heartbeats per breath: use at "
            f"least {2 * beats} frames per cycle, or a lower heart rate."
        )
    return beats


def frame_position(
    frame: int, frames: int, phases: int, stages: int, beats: int
) -> tuple[int, int, float, int, int, float]:
    """Where a frame sits on the (breath phase, heartbeat stage) grid.

    Returns the phase and the next phase with the blend towards it, then the
    cardiac stage and the next stage with the blend towards it. Respiratory
    position advances through all phases over the frames; the cardiac position
    advances independently, through ``beats`` cycles of ``stages``. Both axes
    wrap, so the sequence loops. Integer arithmetic keeps a frame that lands
    exactly on a phase or stage exact.
    """
    phase_numerator = (frame * phases) % (frames * phases)
    phase, phase_rest = divmod(phase_numerator, frames)
    stage_numerator = (frame * beats * stages) % (frames * stages)
    stage, stage_rest = divmod(stage_numerator, frames)
    return (
        phase,
        (phase + 1) % phases,
        phase_rest / frames,
        stage,
        (stage + 1) % stages,
        stage_rest / frames,
    )


def binary_mask_on_grid(mask: Any, grid: Any, transform_tools: Any) -> Any:
    """Resample a mask onto the deformation grid as a 0/1 mask."""
    import itk
    import numpy as np

    binary = itk.image_from_array((itk.array_view_from_image(mask) > 0).astype(np.float32))
    binary.CopyInformation(mask)
    on_grid = transform_tools.transform_image(
        binary, itk.IdentityTransform[itk.D, 3].New(), grid
    )
    result = itk.image_from_array((itk.array_from_image(on_grid) > 0.5).astype(np.uint8))
    result.CopyInformation(on_grid)
    return result


def stage_transforms(
    model_dir: Path,
    coefficients_file: Path,
    fitted_reference_mesh_file: Path,
    stages: list[float],
    sigma_mm: float,
    falloff_distance_mm: float,
    interior_mask: Any,
    grid: Any,
    with_inverse: bool,
    label: str,
    phases: PhaseProgress,
    start: float,
    end: float,
    log_level: int,
) -> tuple[list[Any], list[Any]]:
    """Infer one rhythm across ``stages`` as smoothed, normal-restricted fields.

    Tutorial 13's ``stage_transforms``. Each stage's forward field moves mesh
    vertices from the reference frame to the stage; the inverse field, built
    only when the CT is warped, is what resampling an image into that stage's
    frame needs. Both are spread into continuous fields and restricted to the
    motion along the organ's surface normal outside ``interior_mask``, fading to
    zero by ``falloff_distance_mm``: the surrounding tissue is pushed and pulled
    by the organ without being dragged along it.
    """
    import numpy as np
    import pyvista as pv

    from monai_physio import (
        ProcessTransforms,
        WorkflowInferMovement,
        WorkflowInferPhysicsNeMo,
    )

    transform_tools = ProcessTransforms(log_level=log_level)
    infer = WorkflowInferMovement(
        WorkflowInferPhysicsNeMo(
            model_directory=model_dir, epoch=None, log_level=log_level
        ),
        log_level=log_level,
    )
    restrict = transform_tools.restrict_deformation_field_to_normal_falloff_outside_mask
    reference_points = np.asarray(
        pv.read(str(fitted_reference_mesh_file)).points, dtype=np.float64
    )
    smooth = transform_tools.smooth_deformation_field_transform
    forward_transforms: list[Any] = []
    inverse_transforms: list[Any] = []
    directions: tuple[Literal["forward", "inverse"], ...] = (
        ("forward", "inverse") if with_inverse else ("forward",)
    )
    share = (end - start) / len(stages)
    for index, stage in enumerate(stages):
        progress(start + index * share, f"Predicting {label} stage {index + 1}")
        phases.phase(start + index * share, start + (index + 1) * share)
        fields = {
            direction: infer.create_deformation_field(
                shape_parameters=coefficients_file,
                stage=float(stage),
                reference_image=grid,
                fitted_reference_mesh=fitted_reference_mesh_file,
                direction=direction,
            )
            for direction in directions
        }
        forward = fields["forward"]
        forward_transforms.append(
            restrict(
                smooth(
                    forward["deformation_field"], sigma_mm, forward["weight_image"]
                ).GetDisplacementField(),
                smooth(
                    forward["normal_image"], sigma_mm, forward["weight_image"]
                ).GetDisplacementField(),
                interior_mask,
                DIRECTION_OFFSET_MM,
                DIRECTION_TRANSITION_MM,
                falloff_distance_mm,
            )
        )
        if with_inverse:
            inverse = fields["inverse"]
            unrestricted = smooth(
                inverse["deformation_field"], sigma_mm, inverse["weight_image"]
            )
            # The inverse field is indexed in the stage's own frame, so the
            # reference-frame mask is resampled into it first.
            inverse_transforms.append(
                restrict(
                    unrestricted.GetDisplacementField(),
                    smooth(
                        inverse["normal_image"], sigma_mm, inverse["weight_image"]
                    ).GetDisplacementField(),
                    transform_tools.transform_image(interior_mask, unrestricted, grid),
                    DIRECTION_OFFSET_MM,
                    DIRECTION_TRANSITION_MM,
                    falloff_distance_mm,
                )
            )
        predicted = (
            np.asarray(forward["deformed_surface"].points, dtype=np.float64)
            - reference_points
        )
        print(
            f"{label} stage {stage:.2f}: max "
            f"{float(np.linalg.norm(predicted, axis=1).max()):.2f} mm predicted",
            flush=True,
        )
        del fields, forward
    return forward_transforms, inverse_transforms


def organ_frame(mesh: Any, points: Any, label: int) -> Any:
    """A copy of the organ surface at ``points``, its cells tagged with ``label``."""
    import numpy as np

    frame = mesh.copy(deep=True)
    frame.points = points
    frame.cell_data["SegmentationLabelIds"] = np.full(
        frame.n_cells, label, dtype=np.int32
    )
    return frame


def color_heart_prims(
    usd_file: str, color: tuple[float, float, float], frames: int
) -> None:
    """Give the heart prims of a solid-colored USD their own color."""
    from monai_physio import ProcessUSD
    from pxr import Usd

    tools = ProcessUSD()
    stage = Usd.Stage.Open(usd_file)
    for prim in stage.Traverse():
        if prim.GetTypeName() == "Mesh" and prim.GetName() == USD_LABEL_NAMES[HEART_LABEL]:
            tools.set_solid_display_color(
                stage, str(prim.GetPath()), color,
                time_codes=[float(i) for i in range(frames)],
            )
    tools.save_stage(stage)


def run(
    image_file: Path,
    name: str,
    weights_dir: Path,
    vtp_dir: Path,
    ct_dir: Optional[Path] = None,
    usd_dir: Optional[Path] = None,
    usd_colors: str = "slicer",
    lung_color: tuple[float, float, float] = respiratory.SLICER_LUNG_COLOR,
    heart_color: tuple[float, float, float] = cardiac.SLICER_HEART_COLOR,
    frames: int = DEFAULT_FRAMES,
    breaths_per_minute: float = DEFAULT_BREATHS_PER_MINUTE,
    beats_per_minute: float = DEFAULT_BEATS_PER_MINUTE,
    usd_name: Optional[str] = None,
) -> dict[str, Any]:
    """Compose the fitted rhythms into one animation and return the result listing.

    Needs the single workers' fit outputs in the VTP folder (``main`` runs
    them first). Writes ``result.json`` listing the lung and heart surfaces and
    the CT of each frame.
    """
    import itk
    import numpy as np
    import pyvista as pv

    from monai_physio import (
        MONAIPhysioBase,
        ProcessImages,
        ProcessTransforms,
        WorkflowConvertVTKToUSD,
    )

    beats = heartbeats_per_cycle(frames, breaths_per_minute, beats_per_minute)
    fps = frames_per_second(frames, breaths_per_minute)
    log_level = logging.INFO
    logging.basicConfig(level=log_level, stream=sys.stdout)
    for directory in (vtp_dir, ct_dir, usd_dir):
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
    lung_model_dir = weights_dir / respiratory.WEIGHTS_SUBFOLDER
    heart_model_dir = weights_dir / cardiac.WEIGHTS_SUBFOLDER
    # The files the single workers' fits wrote.
    lung_coefficients_file = vtp_dir / f"{name}_surface.json"
    lung_mesh_file = vtp_dir / f"{name}_ssm_surface.vtp"
    lung_mask_file = vtp_dir / f"{name}_lung_mask.mha"
    heart_coefficients_file = vtp_dir / f"{name}_heart.json"
    heart_mesh_file = vtp_dir / f"{name}_heart_ssm_surface.vtp"
    heart_mask_file = vtp_dir / f"{name}_heart_mask.mha"
    for required in (
        lung_coefficients_file, lung_mesh_file, lung_mask_file,
        heart_coefficients_file, heart_mesh_file, heart_mask_file,
    ):
        if not required.exists():
            raise FileNotFoundError(f"Missing shape-model fit output: {required}")

    transform_tools = ProcessTransforms(log_level=log_level)
    patient_image = read_ct(image_file, quiet=True)
    grid = ProcessImages(log_level=log_level).resample_image_by_scale(
        patient_image, DEFORMATION_FIELD_SCALE
    )
    lung_interior = binary_mask_on_grid(
        itk.imread(str(lung_mask_file)), grid, transform_tools
    )
    heart_interior = binary_mask_on_grid(
        itk.imread(str(heart_mask_file)), grid, transform_tools
    )
    if beats * breaths_per_minute != beats_per_minute:
        print(
            f"The sequence covers one breath, so the heart plays {beats} beats per "
            f"breath ({beats * breaths_per_minute:g} per minute, not "
            f"{beats_per_minute:g}).",
            flush=True,
        )

    phases = PhaseProgress()
    MONAIPhysioBase.set_progress_callback(phases)
    with_ct = ct_dir is not None
    respiratory_forward, respiratory_inverse = stage_transforms(
        lung_model_dir, lung_coefficients_file, lung_mesh_file, RESPIRATORY_STAGES,
        RESPIRATORY_SIGMA_MM, RESPIRATORY_FALLOFF_MM, lung_interior, grid, with_ct,
        "respiratory", phases, PREDICT_START, 68, log_level,
    )
    cardiac_forward, cardiac_inverse = stage_transforms(
        heart_model_dir, heart_coefficients_file, heart_mesh_file, CARDIAC_STAGES,
        CARDIAC_SIGMA_MM, CARDIAC_FALLOFF_MM, heart_interior, grid, with_ct,
        "cardiac", phases, 68, 76, log_level,
    )
    n_phases, n_stages = len(respiratory_forward), len(cardiac_forward)

    # The heart's motion first, at the reference frame where its fields are
    # defined, then each breath phase's on top: one set of vertex positions per
    # (phase, stage), lungs then heart.
    progress(76, "Combining the two motions")
    lung_mesh = pv.read(str(lung_mesh_file))
    heart_mesh = pv.read(str(heart_mesh_file))
    n_lung_points = lung_mesh.n_points
    cardiac_surfaces = [
        (
            transform_tools.transform_pvcontour(lung_mesh, transform),
            transform_tools.transform_pvcontour(heart_mesh, transform),
        )
        for transform in cardiac_forward
    ]
    warped_points = [
        [
            np.concatenate(
                [
                    np.asarray(
                        transform_tools.transform_pvcontour(surface, transform).points,
                        dtype=np.float32,
                    )
                    for surface in organs
                ]
            )
            for organs in cardiac_surfaces
        ]
        for transform in respiratory_forward
    ]
    del cardiac_surfaces, cardiac_forward, respiratory_forward

    # The image counterpart, one inverse field per (phase, stage): resampling
    # maps each output point back through the transform, so the CT is carried
    # through cardiac^-1(respiratory^-1(x)), and ITK applies the last-added
    # transform first. Blending the fields per frame is affine, as the vertex
    # blend is, so the warped CT tracks the surfaces. Built lazily, and only the
    # two phases bracketing the current frame are kept.
    field_cache: dict[tuple[int, int], Any] = {}

    def combined_field(phase: int, stage: int) -> Any:
        if (phase, stage) not in field_cache:
            composite = itk.CompositeTransform[itk.D, 3].New()
            composite.AddTransform(cardiac_inverse[stage])
            composite.AddTransform(respiratory_inverse[phase])
            field_cache[(phase, stage)] = itk.array_from_image(
                transform_tools.convert_transform_to_displacement_field(
                    composite, grid, np_component_type=np.float32
                )
            )
        return field_cache[(phase, stage)]

    image_tools = ProcessImages(log_level=log_level)
    lung_files: list[str] = []
    heart_files: list[str] = []
    ct_files: list[str] = []
    usd_frames = []
    for frame in range(frames):
        progress(
            76 + 18 * frame / frames,
            f"Frame {frame + 1} of {frames}" + (" and its CT" if with_ct else ""),
        )
        phase, next_phase, resp_blend, stage, next_stage, card_blend = frame_position(
            frame, frames, n_phases, n_stages, beats
        )

        def blend(source: Any) -> Any:
            """Bilinear blend of the four (phase, stage) corners of this frame."""
            within_phase = [
                (1.0 - card_blend) * source(p, stage) + card_blend * source(p, next_stage)
                for p in (phase, next_phase)
            ]
            return (1.0 - resp_blend) * within_phase[0] + resp_blend * within_phase[1]

        points = blend(lambda p, s: warped_points[p][s])
        lung_frame = organ_frame(lung_mesh, points[:n_lung_points], LUNG_LABEL)
        heart_frame = organ_frame(heart_mesh, points[n_lung_points:], HEART_LABEL)
        for organ, mesh, files in (
            ("lung", lung_frame, lung_files), ("heart", heart_frame, heart_files),
        ):
            file = vtp_dir / f"{name}_{organ}_f{frame:03d}.vtp"
            mesh.save(str(file))
            files.append(str(file))
        if usd_dir is not None:
            usd_frames.append(pv.merge([lung_frame, heart_frame], merge_points=False))

        if with_ct:
            assert ct_dir is not None
            field_image = image_tools.convert_array_to_image_of_vectors(
                blend(combined_field), ptype=itk.D, reference_image=grid
            )
            field_transform = itk.DisplacementFieldTransform[itk.D, 3].New()
            field_transform.SetDisplacementField(field_image)
            warped = transform_tools.transform_image(
                patient_image, field_transform, patient_image, "linear", -1000.0
            )
            file = ct_dir / f"{name}_f{frame:03d}_ct.mha"
            itk.imwrite(warped, str(file), compression=True)
            ct_files.append(str(file))
            for key in [k for k in field_cache if k[0] not in (phase, next_phase)]:
                del field_cache[key]
    del warped_points
    release_memory()

    usd_file = None
    if usd_dir is not None:
        progress(94, f"Writing the USD with {usd_colors} colors")
        phases.phase(94, 99)
        usd_file = str(
            WorkflowConvertVTKToUSD(
                input_meshes=usd_frames,
                usd_project_name=usd_name or f"{name}_{USD_NAME_SUFFIX}.usd",
                output_directory=usd_dir,
                appearance="anatomy" if usd_colors == "anatomy" else "solid",
                solid_color=tuple(lung_color),
                label_names=USD_LABEL_NAMES,
                separate_by_connectivity=False,
                frames_per_second=fps,
                log_level=log_level,
            ).process()["usd_file"]
        )
        if usd_colors != "anatomy":
            color_heart_prims(usd_file, tuple(heart_color), frames)

    MONAIPhysioBase.set_progress_callback(None)
    result = {
        "stages": [round(frame / frames, 6) for frame in range(frames)],
        "frames_per_second": fps,
        "beats_per_cycle": beats,
        "surfaces": lung_files,
        "heart_surfaces": heart_files,
        "images": ct_files,
        "usd": usd_file,
    }
    (vtp_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    progress(100, "Done")
    return result


def fit_organs(args: argparse.Namespace) -> None:
    """Segment and fit the heart, then the lungs, each in its own child process.

    The heart goes first: it is the one that can be unavailable (no Simpleware
    install, no TotalSegmentator license) and its worker checks that before
    downloading or segmenting anything, so a run that cannot work fails in
    seconds instead of after the lung fit.
    """
    shared = [
        "--image", str(args.image), "--name", args.name,
        "--weights-dir", str(args.weights_dir), "--vtp-dir", str(args.vtp_dir),
    ]
    heart = [*shared, "--segmenter", args.segmenter]
    if args.simpleware_exe:
        heart.extend(["--simpleware-exe", args.simpleware_exe])
    for module, extra, (low, high) in (
        (cardiac, heart, HEART_FIT_RANGE),
        (respiratory, shared, LUNG_FIT_RANGE),
    ):
        fit_in_child_process(
            Path(module.__file__).resolve(),
            [*extra, "--progress-range", f"{low:g}", f"{high:g}"],
        )


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--name", default="CT")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--vtp-dir", type=Path, required=True)
    parser.add_argument("--ct-dir", type=Path)
    parser.add_argument("--usd-dir", type=Path)
    parser.add_argument("--usd-colors", choices=USD_COLORS, default="slicer")
    parser.add_argument("--usd-name",
                        help=f"USD file name (default <name>_{USD_NAME_SUFFIX}.usd)")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES,
                        help=f"frames over one breathing cycle (2 to {MAX_FRAMES})")
    parser.add_argument("--cycles-per-minute", type=float,
                        default=DEFAULT_BREATHS_PER_MINUTE,
                        help="breathing rate, sets the playback frames per second")
    parser.add_argument("--cardiac-cycles-per-minute", type=float,
                        default=DEFAULT_BEATS_PER_MINUTE,
                        help="heart rate, rounded to whole beats per breath")
    parser.add_argument("--segmenter", choices=cardiac.SEGMENTERS, default="simpleware",
                        help="heart segmenter")
    parser.add_argument("--simpleware-exe",
                        help="path to ConsoleSimplewareMedical.exe")
    parser.add_argument(
        "--slicer-color", type=float, nargs=3, default=respiratory.SLICER_LUNG_COLOR,
        metavar=("R", "G", "B"), help="USD lung color in [0, 1] (slicer colors)",
    )
    parser.add_argument(
        "--slicer-heart-color", type=float, nargs=3, default=cardiac.SLICER_HEART_COLOR,
        metavar=("R", "G", "B"), help="USD heart color in [0, 1] (slicer colors)",
    )
    args = parser.parse_args(argv)
    # Fail on unusable rates before the slow steps.
    heartbeats_per_cycle(args.frames, args.cycles_per_minute,
                         args.cardiac_cycles_per_minute)
    # The lungs are always segmented with NV-Segment-CTMR, on the GPU.
    gpu = gpu_status()
    print(f"PyTorch device: {gpu}", flush=True)
    if gpu.startswith("unsupported"):
        # Must be set before torch initializes CUDA in this process.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        print(
            "The installed PyTorch has no kernels for this GPU. Pick a "
            "matching PyTorch build in the setup menu.",
            flush=True,
        )
    result_file = args.vtp_dir / "result.json"
    if result_file.exists():
        result_file.unlink()
    set_progress_range(0.0, 100.0)
    fit_organs(args)
    run(
        args.image, args.name, args.weights_dir, args.vtp_dir, args.ct_dir,
        args.usd_dir, args.usd_colors, tuple(args.slicer_color),
        tuple(args.slicer_heart_color), args.frames, args.cycles_per_minute,
        args.cardiac_cycles_per_minute, args.usd_name,
    )


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    # Skip interpreter teardown, where background threads from heavy
    # dependencies can keep the process (and the Slicer GUI) waiting.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
