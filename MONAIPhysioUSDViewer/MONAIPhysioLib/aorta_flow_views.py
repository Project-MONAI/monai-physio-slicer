# SPDX-License-Identifier: Apache-2.0
"""Per-frame files that show an aortic flow result in Slicer.

Written by aorta_flow_worker from the results of MONAI-Physio's aorta flow
workflows (AortaWorkflowSimulateFlow1DNS, 3DNS and FSINS), for the last
simulated beat, one file of each kind per frame:

- 3D and FSI: ``lumen_fNNN.vtu``, the lumen tetrahedra with point data
  ``velocity_m_s``, ``speed_m_s`` and ``pressure_mmhg`` (for FSI also
  ``displacement_m``, by which the points have moved with the wall);
  ``streamlines_fNNN.vtp``, the instantaneous streamlines of that frame's
  velocity, seeded on the root inlet.
- 1D: ``centerline_fNNN.vtp``, a tube of the lumen's equivalent radius along
  the centerline with the section-mean ``velocity_m_s`` and ``pressure_mmhg``.
- All: the root inlet's center, outward normal and equivalent radius
  (``inlet``), where Slicer places the default streamline seed region.
- All: the frame times from the first frame (``times_s``) and the first
  frame's simulated time (``start_s``). The workflows start their simulated
  time in the middle of the heart's filling, at ``inflow_start_s`` on the
  inflow's time axis, whose zero is heart stage 0 (the worker adds it to
  views.json). So Slicer shows each frame with the heart stage of phase
  ((inflow_start_s + start_s + t) / beat) mod 1.
- All: ``velocity_fNNN.mha``, an ITK displacement field on a regular grid over
  the lumen: the distance (mm) blood moves in one frame interval, velocity x
  interval, zero outside the lumen. For 1D it is the section-mean velocity
  along the centerline tangent, in the trunk only.

Every file stays in MONAI-Physio's physical (LPS) space, in millimeters, as
the workflows' meshes do. Velocity and the field are LPS vectors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Pascals per mmHg (MONAI-Physio's ProcessFlowBoundaries.MMHG_PA).
MMHG_PA = 133.322387415
# Spacing of the velocity field grid: the lumen element size of Tutorials 20
# and 21 (parameters_chest_3d_ct.element_size_mm).
FIELD_SPACING_MM = 2.0
# Root inlet faces seeding the streamlines, at most, and how far inside the
# inlet they start.
MAX_SEEDS = 200
SEED_INSET_MM = 1.0
# A 1D trunk voxel takes its nearest centerline section's velocity when it lies
# within this multiple of that section's equivalent radius (the lumen is not
# round, so a little more than one; the arch branches lie farther out).
TRUNK_RADIUS_FACTOR = 1.5


def frame_name(kind: str, index: int, suffix: str) -> str:
    return f"{kind}_f{index:03d}{suffix}"


def inlet(root_port: Any) -> dict[str, Any]:
    """The root inlet's center (mm), outward unit normal and equivalent
    radius (mm, sqrt(area / pi)) from AortaProcessGeometry's root port."""
    import numpy as np

    return {
        "center_mm": [float(v) for v in root_port["center_mm"]],
        "normal": [float(v) for v in root_port["normal"]],
        "radius_mm": float(np.sqrt(float(root_port["area_mm2"]) / np.pi)),
    }


def field_grid(points_mm: Any, spacing_mm: float = FIELD_SPACING_MM) -> Any:
    """Axis-aligned pyvista ImageData covering points_mm plus one voxel."""
    import numpy as np
    import pyvista as pv

    low = np.asarray(points_mm).min(axis=0) - spacing_mm
    high = np.asarray(points_mm).max(axis=0) + spacing_mm
    dims = np.ceil((high - low) / spacing_mm).astype(int) + 1
    return pv.ImageData(
        dimensions=tuple(int(d) for d in dims),
        spacing=(spacing_mm,) * 3,
        origin=tuple(float(v) for v in low),
    )


def write_displacement_field(grid: Any, displacement_mm: Any, path: Path) -> None:
    """Write per-grid-point displacements (x fastest) as an ITK vector image.

    The grid is axis aligned, so the image has an identity direction; ITK
    reads it as a displacement field in physical (LPS) space.
    """
    import itk
    import numpy as np

    nx, ny, nz = grid.dimensions
    array = np.ascontiguousarray(
        np.asarray(displacement_mm, dtype=np.float32).reshape(nz, ny, nx, 3)
    )
    image = itk.image_from_array(array, is_vector=True)
    image.SetSpacing([float(s) for s in grid.spacing])
    image.SetOrigin([float(o) for o in grid.origin])
    itk.imwrite(image, str(path), compression=True)


def sample_velocity(mesh: Any, grid: Any) -> Any:
    """Velocity (m/s) of mesh at the grid points; zero outside the mesh."""
    import numpy as np

    sampled = grid.sample(mesh)
    velocity = np.asarray(sampled.point_data["velocity_m_s"], dtype=np.float64)
    valid = np.asarray(sampled.point_data["vtkValidPointMask"]).astype(bool)
    velocity[~valid] = 0.0
    return velocity


def root_seeds(
    points_mm: Any, faces: Any, regions: Any, root_label: int, normal: Any
) -> Any:
    """Seed points on the root inlet: face centroids moved inside the lumen.

    normal is the root port's unit normal, pointing out of the lumen.
    """
    import numpy as np

    root = np.asarray(faces)[np.asarray(regions) == root_label]
    centroids = np.asarray(points_mm)[root].mean(axis=1)
    if len(centroids) > MAX_SEEDS:
        centroids = centroids[np.linspace(0, len(centroids) - 1, MAX_SEEDS).astype(int)]
    return centroids - SEED_INSET_MM * np.asarray(normal, dtype=np.float64)


def streamlines(mesh: Any, seeds: Any) -> Any:
    """Forward streamlines of the mesh's velocity_m_s from the seed points."""
    import pyvista as pv

    lines = mesh.streamlines_from_source(
        pv.PolyData(seeds),
        vectors="velocity_m_s",
        integration_direction="forward",
        integrator_type=45,
        max_length=float(sum(abs(b - a) for a, b in zip(
            mesh.bounds[0::2], mesh.bounds[1::2]
        ))),
    )
    if lines.n_points:
        lines.set_active_scalars("speed_m_s")
    return lines


def last_beat_frames(times_s: Any, beat_s: float, frame_interval_s: float) -> Any:
    """Indices of times_s sampled every frame_interval_s over the last beat."""
    import numpy as np

    times = np.asarray(times_s, dtype=np.float64)
    start = times[-1] - beat_s
    wanted = start + np.arange(round(beat_s / frame_interval_s)) * frame_interval_s
    return np.searchsorted(times, wanted - 1e-9).clip(0, len(times) - 1)


def write_views_3d(
    mesh: Any,
    frames: Any,
    ports: Any,
    output_dir: Path,
    frame_interval_s: float,
) -> dict[str, Any]:
    """Write the lumen, streamlines and velocity field of each saved frame.

    mesh and frames are the 3D or FSI workflow result's ``"mesh"`` and
    ``"frames"``: velocity at the P2 nodes, the mesh's vertices first, and
    pressure (and for FSI the wall displacement, m) at the vertices.
    """
    import numpy as np
    import pyvista as pv

    output_dir.mkdir(parents=True, exist_ok=True)
    points = np.asarray(mesh["points_mm"], dtype=np.float64)
    tetrahedra = np.asarray(mesh["tetrahedra"], dtype=np.int64)
    root = ports["root"]
    displacement = frames.get("displacement_m")
    times = np.asarray(frames["times_s"], dtype=np.float64)
    files: dict[str, list[str]] = {"lumen": [], "streamlines": [], "velocity": []}
    grid = None
    for index in range(len(times)):
        moved = points
        if displacement is not None:
            moved = points + np.asarray(displacement[index], dtype=np.float64) * 1e3
        lumen = pv.UnstructuredGrid({pv.CellType.TETRA: tetrahedra}, moved)
        velocity = np.asarray(frames["velocity_m_s"][index])[: len(points)]
        lumen.point_data["velocity_m_s"] = velocity
        lumen.point_data["speed_m_s"] = np.linalg.norm(velocity, axis=1)
        lumen.point_data["pressure_mmhg"] = (
            np.asarray(frames["pressure_pa"][index]) / MMHG_PA
        )
        if displacement is not None:
            lumen.point_data["displacement_m"] = np.asarray(displacement[index])
        lumen.set_active_scalars("speed_m_s")
        path = output_dir / frame_name("lumen", index, ".vtu")
        lumen.save(str(path))
        files["lumen"].append(str(path))

        seeds = root_seeds(
            moved, mesh["boundary_faces"], mesh["boundary_regions"],
            int(root["label_id"]), root["normal"],
        )
        path = output_dir / frame_name("streamlines", index, ".vtp")
        streamlines(lumen, seeds).save(str(path))
        files["streamlines"].append(str(path))

        if grid is None:
            # One grid for every frame, over the lumen at rest and moved.
            grid = field_grid(np.vstack([points, moved]))
        path = output_dir / frame_name("velocity", index, ".mha")
        write_displacement_field(
            grid, sample_velocity(lumen, grid) * frame_interval_s * 1e3, path
        )
        files["velocity"].append(str(path))
    return {"times_s": (times - times[0]).tolist(), "start_s": float(times[0]), **files}


def trunk_sections(grid: Any, surface: Any, centerline: Any) -> tuple[Any, Any]:
    """The grid points in the aortic trunk and the section each one takes.

    A grid point inside the lumen surface belongs to its nearest centerline
    section when it lies within TRUNK_RADIUS_FACTOR of that section's
    equivalent radius; other points, such as those in the arch branches, do
    not. Returns the mask over the grid points and each point's section index.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    grid_points = np.asarray(grid.points, dtype=np.float64)
    inside = np.asarray(
        grid.select_enclosed_points(surface, check_surface=False).point_data[
            "SelectedPoints"
        ]
    ).astype(bool)
    distance, nearest = cKDTree(np.asarray(centerline.points)).query(grid_points)
    radius = np.asarray(centerline.point_data["radius_mm"])[nearest]
    return inside & (distance <= TRUNK_RADIUS_FACTOR * radius), nearest


def section_velocity_field(
    trunk: Any, nearest: Any, tangent: Any, velocity_m_s: Any
) -> Any:
    """Velocity vectors (m/s) at the grid points: in the trunk, the section's
    mean velocity along its unit tangent; zero elsewhere."""
    import numpy as np

    result = np.zeros((len(trunk), 3))
    sections = nearest[trunk]
    result[trunk] = np.asarray(velocity_m_s)[sections, None] * tangent[sections]
    return result


def write_views_1d(
    geometry: Any,
    series: Any,
    beat_s: float,
    output_dir: Path,
    frame_interval_s: float,
) -> dict[str, Any]:
    """Write the centerline tube and the section-mean velocity field per frame.

    geometry and series are the 1D workflow result's ``"geometry"`` and
    ``"series"``; frames are taken every frame_interval_s over the last beat.
    """
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    centerline = geometry["centerline"]
    surface = geometry["surface"]
    times = np.asarray(series["times_s"], dtype=np.float64)
    picked = last_beat_frames(times, beat_s, frame_interval_s)
    velocity = np.asarray(series["velocity_m_s"], dtype=np.float64)
    pressure = np.asarray(series["pressure_pa"], dtype=np.float64) / MMHG_PA
    tangent = np.asarray(centerline.point_data["tangent"], dtype=np.float64)
    tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
    grid = field_grid(np.asarray(surface.points))
    trunk, nearest = trunk_sections(grid, surface, centerline)
    files: dict[str, list[str]] = {"centerline": [], "velocity": []}
    for index, step in enumerate(picked):
        line = centerline.copy()
        line.point_data["velocity_m_s"] = velocity[step]
        line.point_data["pressure_mmhg"] = pressure[step]
        line.point_data["velocity_vector_m_s"] = velocity[step][:, None] * tangent
        tube = line.tube(scalars="radius_mm", absolute=True, n_sides=24)
        tube.set_active_scalars("velocity_m_s")
        path = output_dir / frame_name("centerline", index, ".vtp")
        tube.save(str(path))
        files["centerline"].append(str(path))
        path = output_dir / frame_name("velocity", index, ".mha")
        field = section_velocity_field(trunk, nearest, tangent, velocity[step])
        write_displacement_field(grid, field * frame_interval_s * 1e3, path)
        files["velocity"].append(str(path))
    return {
        "times_s": (times[picked] - times[picked[0]]).tolist(),
        "start_s": float(times[picked[0]]),
        **files,
    }
