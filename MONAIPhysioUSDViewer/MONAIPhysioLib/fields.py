# SPDX-License-Identifier: Apache-2.0
"""Velocity and displacement fields in Slicer; no MONAI, PyVista or USD needed.

Slicer holds a field as a nonlinear transform, whose vectors say how far it moves
each point, or as vectors at the points of a tetrahedral model. This module reads
such transforms from the files of the simulations, and captures both kinds for the
export worker: as fields, or as the arrows, grids and contours that Slicer draws.

A transform alone does not say what its vectors mean, so what loads the results of
a simulation marks its nodes:

- the attributes QUANTITY ("velocity") and FRAME_INTERVAL (seconds) of a transform
  that moves each point as far as the blood flows in that time. They belong on
  every item of a sequence, whose shown node takes over the attributes of the item.
  A transform without them is a displacement.
- the node reference SAMPLED_FROM from a transform to the tetrahedral model that it
  was resampled from, and DRAWN_FROM from a model that shows a field, such as
  streamlines, to the node with that field. What draws such a model anew when the
  field changes must do so at once when the model gets the event REDRAW.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import vtk

from MONAIPhysioLib.snapshot import (
    NothingDrawnError,
    appearance,
    is_mirrored,
    save_surface,
    set_rgba,
)

QUANTITY = "MONAIPhysio.Quantity"
FRAME_INTERVAL = "MONAIPhysio.FrameIntervalS"
SAMPLED_FROM = "MONAIPhysio.SampledFrom"
DRAWN_FROM = "MONAIPhysio.DrawnFrom"
REDRAW = vtk.vtkCommand.UpdateDataEvent

# A B-spline is sampled at this many points per control point and axis, or at fewer
# so that no more than MAX_SAMPLES points result: linear interpolation between the
# samples then follows its curves.
SPLINE_SAMPLES = 4
MAX_SAMPLES = 2_000_000


def displacement_transform(path: str) -> Any:
    """A vtkOrientedGridTransform in RAS from an ITK displacement field (LPS, mm).

    The transform maps each point to where the field moves it. VTK holds the edge
    value beyond the grid.
    """
    import numpy as np
    import SimpleITK as sitk
    from vtk.util import numpy_support

    image = sitk.ReadImage(path)
    flip = np.diag([-1.0, -1.0, 1.0])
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
    import slicer

    transform = slicer.vtkOrientedGridTransform()
    transform.SetDisplacementGridData(grid)
    transform.SetGridDirectionMatrix(matrix)
    transform.SetInterpolationModeToLinear()
    return transform


def has_field(model: Any) -> bool:
    """Whether a model is a tetrahedral mesh with a velocity or displacement."""
    mesh = model.GetMesh()
    if (
        mesh is None
        or not mesh.IsA("vtkUnstructuredGrid")
        or not mesh.GetNumberOfCells()
        or not mesh.IsHomogeneous()
        or mesh.GetCellType(0) != vtk.VTK_TETRA
    ):
        return False
    arrays = mesh.GetPointData()
    return any(
        (arrays.GetArrayName(index) or "").lower().startswith(
            ("velocity", "displacement")
        )
        and arrays.GetArray(index) is not None
        and arrays.GetArray(index).GetNumberOfComponents() == 3
        for index in range(arrays.GetNumberOfArrays())
    )


def _quantity(transform: Any) -> tuple[str, float]:
    """What a transform's vectors [mm] are, and the factor to its SI unit."""
    if transform.GetAttribute(QUANTITY) == "velocity":
        return "velocity", 1e-3 / float(transform.GetAttribute(FRAME_INTERVAL))
    return "displacement", 1e-3


def _parent_to_world(node: Any) -> Any:
    """The matrix from the space of a node's parent to the world."""
    import slicer

    parent = node.GetParentTransformNode()
    matrix = vtk.vtkMatrix4x4()
    if parent is not None:
        if not parent.IsTransformToWorldLinear():
            raise ValueError("A nonlinear transform above it moves it.")
        parent.GetMatrixTransformToWorld(matrix)
    return slicer.util.arrayFromVTKMatrix(matrix)


def _write_field(directory: Path, name: str, node: Any, metadata: dict[str, Any]) -> Path:
    path = directory / "snapshot.json"
    path.write_text(json.dumps({
        "version": 1, "field": name, "name": node.GetName() or "Field", **metadata,
    }), encoding="utf-8")
    return path


def capture_field(transform: Any, directory: Path) -> Path:
    """Capture a nonlinear transform as a grid of the vectors by which it moves
    points, without changing it.

    The vectors of a displacement grid are kept as they are. The inverse of a grid,
    and a B-spline, are sampled where their own points lie. A linear transform above
    it moves the grid and turns the vectors. A transform that has no grid of its own,
    such as a thin-plate spline or several transforms in one, is refused. One that
    moves nothing, such as the reference frame of a motion, raises NothingDrawnError.
    """
    import numpy as np
    import SimpleITK as sitk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    world = _parent_to_world(transform)
    if transform.IsLinear():
        matrix = vtk.vtkMatrix4x4()
        transform.GetMatrixTransformToParent(matrix)
        if matrix.IsIdentity():
            raise NothingDrawnError("It moves nothing.")
    grid = transform.GetTransformToParentAs("vtkOrientedGridTransform", False, False)
    spline = transform.GetTransformToParentAs(
        "vtkOrientedBSplineTransform", False, False
    )
    source = grid or spline
    if source is None:
        raise ValueError(
            "It has no grid of its own. Convert it to a grid transform with the "
            "Transforms module first."
        )
    source.Update()  # An inverse knows that it is one only afterwards.
    image = source.GetDisplacementGrid() if grid else source.GetCoefficientData()
    size = np.array(image.GetDimensions())
    if size.min() < 2:  # One point, if no grid was ever set.
        raise ValueError("Its grid needs two points or more along each axis.")
    direction = source.GetGridDirectionMatrix() or vtk.vtkMatrix4x4()
    axes = np.array([
        [direction.GetElement(row, column) for column in range(3)] for row in range(3)
    ]) * np.array(image.GetSpacing())
    origin = np.array(image.GetOrigin()) + axes @ np.array(image.GetExtent()[::2])
    if grid and not grid.GetInverseFlag():
        vectors = np.asarray(
            vtk_to_numpy(image.GetPointData().GetScalars()), dtype=np.float64
        )
        vectors = vectors * grid.GetDisplacementScale() + grid.GetDisplacementShift()
    else:
        if spline:
            finer = SPLINE_SAMPLES
            while finer > 1 and np.prod((size - 1) * finer + 1) > MAX_SAMPLES:
                finer -= 1
            size, axes = (size - 1) * finer + 1, axes / finer
        j, i = (index.ravel() for index in np.indices((size[1], size[0])))
        vectors = np.empty((size[2], len(i), 3), dtype=np.float32)
        for k in range(size[2]):  # Layer by layer, since a grid can be large.
            places = np.stack([i, j, np.full(len(i), k)], axis=1) @ axes.T + origin
            points, moved = vtk.vtkPoints(), vtk.vtkPoints()
            moved.SetDataTypeToDouble()
            points.SetData(numpy_to_vtk(places, deep=True))
            source.TransformPoints(points, moved)
            vectors[k] = vtk_to_numpy(moved.GetData()) - places
    flip = np.diag([-1.0, -1.0, 1.0])
    to_lps = flip @ world[:3, :3]
    axes = to_lps @ axes
    spacing = np.linalg.norm(axes, axis=0)
    field = sitk.GetImageFromArray(
        (vectors @ to_lps.T).astype(np.float32).reshape(*size[::-1], 3), isVector=True
    )
    field.SetSpacing(spacing.tolist())
    field.SetDirection((axes / spacing).ravel().tolist())
    field.SetOrigin((to_lps @ origin + flip @ world[:3, 3]).tolist())
    directory.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(field, str(directory / "field.mha"))
    quantity, factor = _quantity(transform)
    return _write_field(directory, "field.mha", transform, {
        "quantity": quantity, "factor": factor,
        "shown": bool(shown_displays(transform)),
    })


def capture_tetrahedra(model: Any, directory: Path) -> Path:
    """Capture a tetrahedral model with its fields, placed in the world, in LPS.

    A linear transform above it moves the points and turns the vectors.
    """
    import numpy as np
    from vtk.util.numpy_support import vtk_to_numpy

    if not has_field(model):
        raise ValueError("It is no tetrahedral mesh with a field in some frames.")
    matrix = np.diag([-1.0, -1.0, 1.0, 1.0]) @ _parent_to_world(model)
    transform = vtk.vtkTransform()
    transform.SetMatrix(matrix.ravel().tolist())
    place = vtk.vtkTransformFilter()
    place.SetInputData(model.GetMesh())
    place.SetTransform(transform)
    place.TransformAllInputVectorsOn()
    place.Update()
    mesh = vtk.vtkUnstructuredGrid()
    mesh.DeepCopy(place.GetOutput())
    if is_mirrored(transform, mesh.GetCenter()):
        # Mirrored tetrahedra are inside out: swap two corners of each.
        corners = vtk_to_numpy(mesh.GetCells().GetConnectivityArray()).reshape(-1, 4)
        corners[:, [0, 1]] = corners[:, [1, 0]]
    directory.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(directory / "field.vtu"))
    writer.SetInputData(mesh)
    if writer.Write() != 1:
        raise OSError("Could not write the field snapshot.")
    return _write_field(directory, "field.vtu", model, {"shown": True})


def shown_displays(transform: Any) -> list[Any]:
    """The display nodes with which Slicer draws a transform in the 3D views.

    Unlike other nodes, a transform is not hidden by the folder that it is in.
    """
    displays = [
        transform.GetNthDisplayNode(index)
        for index in range(transform.GetNumberOfDisplayNodes())
    ]
    return [
        display for display in displays
        if display is not None
        and display.GetVisibility()
        and display.GetVisibility3D()
        and display.GetRegionNode() is not None
    ]


def drawing_name(transform: Any, display: Any) -> str:
    """Name of what a display node draws, such as "Motion arrows"."""
    kind = {
        display.VIS_MODE_GLYPH: "arrows",
        display.VIS_MODE_GRID: "grid",
        display.VIS_MODE_CONTOUR: "contours",
    }[display.GetVisualizationMode()]
    return f"{transform.GetName() or 'Field'} {kind}"


def capture_transform_display(transform: Any, display: Any, directory: Path) -> Path:
    """Capture the surface that Slicer draws of a transform with a display node:
    arrows, the warped grid or contours, with its colors.

    The values that it is colored by become a speed [m/s] or a displacement [mm].
    """
    import slicer

    drawn = vtk.vtkPolyData()
    if not slicer.vtkSlicerTransformLogic.GetVisualization3d(
        drawn, display, display.GetRegionNode(), display.GetGlyphPointsNode()
    ):
        raise ValueError("Slicer cannot draw it in its region.")
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(drawn)
    triangles.PassLinesOff()
    triangles.PassVertsOff()
    triangles.Update()
    poly = triangles.GetOutput()
    if not poly.GetNumberOfPolys():
        raise NothingDrawnError("Slicer draws nothing of it.")
    velocity = _quantity(transform)[0] == "velocity"
    colors = partial(
        _capture_magnitude,
        display=display,
        name="speed_m_s" if velocity else "displacement_mm",
        factor=_quantity(transform)[1] if velocity else 1.0,
    )
    # Without normals, as arrows are, Slicer shades each face by itself.
    flat = poly.GetPointData().GetNormals() is None or not display.GetInterpolation()
    metadata = {
        "version": 1,
        "mesh": "model.vtp",
        "name": drawing_name(transform, display),
        "node_id": display.GetID(),
        "attributes": {},
        "drawing": True,
        "display": appearance(display, display.GetOpacity(), True),
    }
    return save_surface(poly, metadata, directory, flat, colors)


def _capture_magnitude(
    poly: Any, metadata: dict[str, Any], display: Any, name: str, factor: float
) -> None:
    """Bake the colors of a transform's drawing, and keep only the values [mm] that
    they show, multiplied by factor and with a name of their own."""
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    data = poly.GetPointData()
    values, table = data.GetScalars(), display.GetColorMap()
    if values is None or table is None or not table.GetSize():
        return
    set_rgba(metadata, table.MapScalars(values, vtk.VTK_COLOR_MODE_MAP_SCALARS, -1))
    scaled = numpy_to_vtk(vtk_to_numpy(values) * factor, deep=True)
    scaled.SetName(name)
    normals = data.GetNormals().GetName()
    for index in reversed(range(data.GetNumberOfArrays())):
        if data.GetArrayName(index) != normals:
            data.RemoveArray(index)
    data.SetScalars(scaled)
    metadata["color_by"] = name
    metadata["color_range"] = [factor * value for value in table.GetRange()]
