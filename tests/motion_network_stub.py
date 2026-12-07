# SPDX-License-Identifier: Apache-2.0
"""A synthetic chest and a stand-in motion network for the simulation workers.

The workers' predict steps run MONAI-Physio's own WorkflowInferMovement and
WorkflowConvertVTKToUSD; only the pretrained network is replaced, by one that
moves every vertex of a sphere away from its centre (and, optionally, around
its z axis), or by one that evaluates any given displacement at its vertices.
The tests thereby check that the workers drive the installed MONAI-Physio as
its API expects, not the accuracy of its restriction, which MONAI-Physio tests
itself.

The CT and the masks have a non-zero origin and a direction that flips x and y
(as between RAS and LPS), and the sphere sits in physical space, so the warps,
the mask resampling and the shared fade boundary all see non-identity
geometry.
"""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

HAS_RUNTIME = all(
    importlib.util.find_spec(name) for name in ("monai_physio", "pxr", "pyvista")
)

SIZE = 24
SPACING = 5.0
ORIGIN = (180.0, 140.0, -310.0)
# Rows are the physical x, y and z of the index axes i, j and k.
DIRECTION = ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))


def physical_point(offset_mm: tuple[float, float, float]) -> tuple[float, ...]:
    """The physical point offset_mm (along the i, j, k axes) from the origin."""
    return tuple(
        ORIGIN[row] + sum(DIRECTION[row][axis] * offset_mm[axis] for axis in range(3))
        for row in range(3)
    )


# The sphere's centre: voxel (12, 12, 12), in physical space.
CENTRE = physical_point((SIZE * SPACING / 2,) * 3)
RADIUS = 30.0
# Per-voxel intensity along the i axis, so a motion of the CT is visible.
HU_PER_VOXEL = 10


class RadialMotionNetwork:
    """Stand-in for WorkflowInferPhysicsNeMo: the surface grows with the stage.

    Every vertex moves away from the sphere's centre by mm_per_stage x stage
    and, with swirl_mm_per_stage, around the z axis through the centre by up
    to swirl_mm_per_stage x stage (at the equator): a tangential slide.
    """

    n_target = 3

    def __init__(
        self,
        mesh: Any,
        mm_per_stage: float,
        model_directory: Path,
        swirl_mm_per_stage: float = 0.0,
    ) -> None:
        import numpy as np

        self.template_mesh = mesh
        self.model_directory = model_directory
        offsets = np.asarray(mesh.points, dtype=np.float64) - np.asarray(CENTRE)
        self.directions = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
        self.swirl = np.cross([0.0, 0.0, 1.0], self.directions)
        self.mm_per_stage = mm_per_stage
        self.swirl_mm_per_stage = swirl_mm_per_stage

    def predict(self, pca_coeffs: Any, stage: float) -> Any:
        import numpy as np

        motion = self.mm_per_stage * self.directions
        motion += self.swirl_mm_per_stage * self.swirl
        return (stage * motion).astype(np.float32)


class AnalyticMotionNetwork:
    """Stand-in for WorkflowInferPhysicsNeMo: a given motion at the template vertices.

    ``displacement(points, stage)`` returns the displacement of each of
    ``points`` (physical, in mm) at ``stage``; predict evaluates it at the
    vertices of ``mesh``, as the real network predicts only at its own.
    """

    n_target = 3

    def __init__(
        self,
        mesh: Any,
        displacement: Callable[[Any, float], Any],
        model_directory: Path,
    ) -> None:
        import numpy as np

        self.template_mesh = mesh
        self.model_directory = model_directory
        self.points = np.asarray(mesh.points, dtype=np.float64)
        self.displacement = displacement

    def predict(self, pca_coeffs: Any, stage: float) -> Any:
        import numpy as np

        return np.asarray(self.displacement(self.points, stage), dtype=np.float32)


@contextlib.contextmanager
def analytic_networks(
    networks: dict[str, tuple[Any, Callable[[Any, float], Any]]],
) -> Iterator[None]:
    """Replace WorkflowInferPhysicsNeMo by AnalyticMotionNetworks.

    ``networks`` maps a weights folder's name to the template mesh and the
    displacement of the network loaded from it.
    """
    import monai_physio

    def network(model_directory: Path, epoch: Any = None, log_level: Any = None) -> Any:
        mesh, displacement = networks[Path(model_directory).name]
        return AnalyticMotionNetwork(mesh, displacement, Path(model_directory))

    with patch.object(monai_physio, "WorkflowInferPhysicsNeMo", network):
        yield


@contextlib.contextmanager
def radial_network(
    mesh: Any, mm_per_stage: float = 5.0, swirl_mm_per_stage: float = 0.0
) -> Iterator[None]:
    """Replace MONAI-Physio's WorkflowInferPhysicsNeMo by RadialMotionNetwork."""
    import monai_physio

    def network(model_directory: Path, epoch: Any = None, log_level: Any = None) -> Any:
        return RadialMotionNetwork(
            mesh, mm_per_stage, Path(model_directory), swirl_mm_per_stage
        )

    with patch.object(monai_physio, "WorkflowInferPhysicsNeMo", network):
        yield


def on_grid(
    array: Any,
    spacing: float = SPACING,
    origin: tuple[float, float, float] = ORIGIN,
) -> Any:
    """array as an image on the CT's grid (spacing, origin and direction).

    Another spacing and origin give a grid of the same direction.
    """
    import itk
    import numpy as np

    image = itk.image_from_array(array)
    image.SetSpacing([spacing] * 3)
    image.SetOrigin(origin)
    image.SetDirection(np.array(DIRECTION))
    return image


def ct_image(hu_per_voxel: int = HU_PER_VOXEL) -> Any:
    """A signed 16-bit CT ramp along i on a SIZE^3 grid of SPACING mm."""
    import numpy as np

    ramp = (np.arange(SIZE) * hu_per_voxel).astype(np.int16)
    return on_grid(np.broadcast_to(ramp, (SIZE,) * 3).copy())


def image_points(image: Any) -> Any:
    """Physical x, y, z of every voxel centre of image, as a (k, j, i, 3) array."""
    import itk
    import numpy as np

    k, j, i = np.indices(itk.array_view_from_image(image).shape[:3])
    index = np.stack([i, j, k], axis=-1) * np.asarray(image.GetSpacing())
    direction = itk.array_from_matrix(image.GetDirection())
    return np.asarray(image.GetOrigin()) + index @ direction.T


def voxel_centres() -> Any:
    """Physical x, y, z of every voxel centre, each a (k, j, i) array."""
    import numpy as np

    k, j, i = np.indices((SIZE,) * 3) * SPACING
    offsets = np.stack([i, j, k])
    return np.asarray(ORIGIN)[:, None, None, None] + np.einsum(
        "ab,b...->a...", np.asarray(DIRECTION), offsets
    )


def sphere_mask(
    radius: float = RADIUS, centre: tuple[float, float, float] = CENTRE
) -> Any:
    """The voxels whose centres lie inside the sphere, on the CT grid."""
    import numpy as np

    offsets = voxel_centres() - np.asarray(centre)[:, None, None, None]
    return on_grid((np.linalg.norm(offsets, axis=0) <= radius).astype(np.uint8))


def write_fit(
    vtp_dir: Path, image_file: Path, coefficients: str, mesh: str, mask: str
) -> Any:
    """Write the CT and the outputs a worker's fit phase leaves; return the mesh."""
    import itk
    import pyvista as pv

    vtp_dir.mkdir(parents=True, exist_ok=True)
    itk.imwrite(ct_image(), str(image_file))
    sphere = pv.Sphere(radius=RADIUS, center=CENTRE)
    sphere.save(str(vtp_dir / mesh))
    itk.imwrite(sphere_mask(), str(vtp_dir / mask))
    (vtp_dir / coefficients).write_text("[0.0]", encoding="utf-8")
    return sphere


def write_shape_model(model_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Write the network files a fit phase reads; return the mean surface and PCA model.

    The network file is empty and is never loaded: its presence only keeps
    the worker from downloading the real one.
    """
    import json

    import pyvista as pv

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "mgn_stage_model.pt").write_bytes(b"")
    mean_surface = pv.Sphere(radius=RADIUS, center=CENTRE)
    mean_surface.save(str(model_dir / "pca_mean_surface.vtp"))
    pca_model = {"components": [[0.0] * (3 * mean_surface.n_points)]}
    (model_dir / "pca_model.json").write_text(json.dumps(pca_model), encoding="utf-8")
    return mean_surface, pca_model


def assert_same_grid(test: Any, image: Any, reference: Any) -> None:
    """Fail unless image has exactly reference's size, spacing, origin and direction."""
    import itk
    import numpy as np

    test.assertEqual(tuple(itk.size(image)), tuple(itk.size(reference)))
    test.assertEqual(tuple(image.GetSpacing()), tuple(reference.GetSpacing()))
    test.assertEqual(tuple(image.GetOrigin()), tuple(reference.GetOrigin()))
    np.testing.assert_array_equal(
        itk.array_from_matrix(image.GetDirection()),
        itk.array_from_matrix(reference.GetDirection()),
    )
