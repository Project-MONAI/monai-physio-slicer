# SPDX-License-Identifier: Apache-2.0
"""Slicer-only snapshot capture; no MONAI, PyVista or USD dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import vtk


def capture_model(model: Any, directory: Path) -> Path:
    """Capture one surface model without mutating its mesh or MRML nodes.

    World RAS coordinates are serialized for the external MONAI-Physio worker.
    Unsupported display modes fail explicitly instead of silently changing
    appearance. Phong lighting parameters are retained for approximate mapping.
    """
    import slicer

    if model is None or not model.IsA("vtkMRMLModelNode"):
        raise ValueError("Select a Slicer model node.")
    source = model.GetPolyData()
    own = model.GetDisplayNode()
    if source is None or not source.GetNumberOfPoints() or own is None:
        raise ValueError("The model needs a polygonal surface and display node.")
    display, folder_opacity = _display_in_effect(model, own)
    if source.GetNumberOfLines() or source.GetNumberOfVerts():
        raise ValueError(
            "Only surface models are supported, not lines or point clouds."
        )
    if display.GetRepresentation() != 2:
        raise ValueError("Switch the model's display representation to Surface.")
    if display.GetTextureImageDataConnection() is not None:
        raise ValueError("Texture images are not supported by this exporter yet.")
    if display.GetClipping():
        raise ValueError("Disable model clipping before export.")
    if display.GetFrontfaceCulling():
        raise ValueError("Front-face culling is not supported; disable it for export.")
    if model.GetNumberOfDisplayNodes() != 1 or own.GetNumberOfViewNodeIDs():
        raise ValueError("Use one display node visible in all 3D views for export.")

    transform = vtk.vtkGeneralTransform()
    slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(
        model.GetParentTransformNode(), None, transform
    )
    world = vtk.vtkTransformPolyDataFilter()
    world.SetInputData(source)
    world.SetTransform(transform)
    world.Update()
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(world.GetOutputPort())
    triangles.Update()
    poly = vtk.vtkPolyData()
    poly.DeepCopy(triangles.GetOutput())
    _keep_outward(poly, transform, source.GetCenter())
    if not poly.GetNumberOfPolys():
        raise ValueError("The model contains no surface faces.")
    names = vtk.vtkStringArray()
    model.GetAttributeNames(names)
    attributes = {names.GetValue(i): model.GetAttribute(names.GetValue(i))
                  for i in range(names.GetNumberOfValues())}
    metadata: dict[str, Any] = {
        "version": 1,
        "mesh": "model.vtp",
        "name": model.GetName() or "Model",
        "node_id": model.GetID(),
        "attributes": attributes,
        "parent_transform_id": model.GetTransformNodeID(),
        "display": {
            "color": list(display.GetColor()),
            "opacity": folder_opacity * display.GetOpacity(),
            "visible": bool(own.GetVisibility() and own.GetVisibility3D()),
            "backface_culling": bool(display.GetBackfaceCulling()),
            "ambient": display.GetAmbient(),
            "diffuse": display.GetDiffuse(),
            "specular": display.GetSpecular(),
            "specular_power": display.GetPower(),
            "lighting": bool(display.GetLighting()),
            "interpolation": display.GetInterpolation(),
            "scalar_visibility": bool(display.GetScalarVisibility()),
            "scalar_range": list(display.GetScalarRange()),
            "scalar_range_flag": display.GetScalarRangeFlag(),
            "active_scalar": display.GetActiveScalarName(),
        },
        "warnings": [
            "Lighting, ambient/diffuse coefficients and Phong specularity are "
            "renderer-dependent; Preview Surface is an approximation."
        ],
    }
    return _save_surface(poly, metadata, directory, display)


def _display_in_effect(node: Any, display: Any) -> tuple[Any, float]:
    """The display node whose properties Slicer uses, and the folders' opacity.

    A folder can apply its color and other properties to what it contains.
    """
    import slicer

    if not display.GetFolderDisplayOverrideAllowed():
        return display, 1.0
    folders = slicer.vtkMRMLFolderDisplayNode
    return (
        folders.GetOverridingHierarchyDisplayNode(node) or display,
        folders.GetHierarchyOpacity(node),
    )


def capture_segment(segmentation: Any, segment_id: str, directory: Path) -> Path:
    """Capture the closed surface of one segment as a snapshot like a model's.

    The surface is computed if the segmentation does not hold it; the
    segmentation itself is not changed.
    """
    import slicer

    segment = segmentation.GetSegmentation().GetSegment(segment_id)
    display = segmentation.GetDisplayNode()
    if segment is None or display is None:
        raise ValueError("The segment or the segmentation's display is missing.")
    if display.GetClipping():
        raise ValueError("Disable the segmentation's clipping before export.")
    poly = vtk.vtkPolyData()
    logic = slicer.vtkSlicerSegmentationsModuleLogic
    if (
        not logic.GetSegmentClosedSurfaceRepresentation(segmentation, segment_id, poly)
        or not poly.GetNumberOfPolys()
    ):
        raise ValueError("The segment has no surface.")
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(poly)
    triangles.Update()
    surface = triangles.GetOutput()
    # The surface is in the world already: its points have been transformed.
    transform = vtk.vtkGeneralTransform()
    slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(
        segmentation.GetParentTransformNode(), None, transform
    )
    _keep_outward(surface, transform, surface.GetCenter())
    shown, folder_opacity = _display_in_effect(segmentation, display)
    # The segment's color, or the one that the display has in its place.
    color = (
        display.GetSegmentColor(segment_id) if shown is display else shown.GetColor()
    )
    metadata: dict[str, Any] = {
        "version": 1,
        "mesh": "model.vtp",
        "name": segment.GetName() or "Segment",
        "node_id": segmentation.GetID(),
        "attributes": {},
        "display": {
            "color": [float(c) for c in color],
            "opacity": (
                folder_opacity
                * display.GetSegmentOpacity3D(segment_id)
                * display.GetOpacity3D()
                * shown.GetOpacity()
            ),
            "visible": bool(
                display.GetVisibility()
                and display.GetVisibility3D()
                and display.GetSegmentVisibility(segment_id)
                and display.GetSegmentVisibility3D(segment_id)
            ),
            "backface_culling": False,
            "specular": 0.0,
            "specular_power": 1.0,
        },
    }
    return _save_surface(surface, metadata, directory)


def capture_volume(volume: Any, directory: Path) -> Path:
    """Capture one scalar volume, placed in the world, without changing it.

    A linear parent transform moves the image grid; the voxels are not
    resampled, so a transform that shears or bends the grid is refused.
    """
    import vtkITK

    image = volume.GetImageData()
    if image is None or not image.GetNumberOfPoints():
        raise ValueError("The volume has no image.")
    if image.GetNumberOfScalarComponents() != 1:
        raise ValueError("Only volumes with one value per voxel are supported.")
    grid = vtk.vtkMatrix4x4()
    volume.GetIJKToRASMatrix(grid)
    parent = volume.GetParentTransformNode()
    if parent is not None:
        if not parent.IsTransformToWorldLinear():
            raise ValueError("Harden the volume's nonlinear transform first.")
        to_world = vtk.vtkMatrix4x4()
        parent.GetMatrixTransformToWorld(to_world)
        vtk.vtkMatrix4x4.Multiply4x4(to_world, grid, grid)
    axes = [[grid.GetElement(row, column) for row in range(3)] for column in range(3)]
    for axis in axes:
        vtk.vtkMath.Normalize(axis)
    if any(abs(vtk.vtkMath.Dot(axes[i], axes[i - 1])) > 1e-4 for i in range(3)):
        raise ValueError("The axes of the volume are sheared; resample it first.")
    directory.mkdir(parents=True, exist_ok=True)
    grid.Invert()
    writer = vtkITK.vtkITKImageWriter()
    writer.SetFileName(str(directory / "volume.mha"))
    writer.SetInputData(_supported_voxels(image))
    writer.SetRasToIJKMatrix(grid)
    writer.SetUseCompression(False)
    writer.Write()
    if writer.GetErrorCode():
        raise OSError("Could not write the volume snapshot.")
    labelmap = bool(volume.IsA("vtkMRMLLabelMapVolumeNode"))
    display = volume.GetDisplayNode()
    window = None
    if not labelmap and display is not None and display.GetWindow() > 0:
        window = [display.GetLevel(), display.GetWindow()]
    path = directory / "snapshot.json"
    path.write_text(json.dumps({
        "version": 1, "volume": "volume.mha", "name": volume.GetName() or "Volume",
        "labelmap": labelmap, "window": window,
    }), encoding="utf-8")
    return path


def _supported_voxels(image: Any) -> Any:
    """The image, with voxels cast if ITK's Python cannot read their type.

    Such whole numbers become 16-bit if they fit, else floating point, with 64
    bits if 32 would round them.
    """
    if image.GetScalarType() in (
        vtk.VTK_UNSIGNED_CHAR, vtk.VTK_SHORT, vtk.VTK_UNSIGNED_SHORT,
        vtk.VTK_FLOAT, vtk.VTK_DOUBLE,
    ):
        return image
    low, high = image.GetScalarRange()
    if max(-low, high) >= 2**53:
        raise ValueError("Whole numbers of 2^53 or more are too large.")
    cast = vtk.vtkImageCast()
    cast.SetInputData(image)
    if -32768 <= low and high <= 32767:
        cast.SetOutputScalarTypeToShort()
    elif max(-low, high) <= 2**24:
        cast.SetOutputScalarTypeToFloat()
    else:
        cast.SetOutputScalarTypeToDouble()
    cast.Update()
    return cast.GetOutput()


def join_frames(snapshots: list[Path], times_s: list[float]) -> Path:
    """Make the snapshots of one object over time into one, the first."""
    first = snapshots[0]
    metadata = json.loads(first.read_text(encoding="utf-8"))
    metadata["frames"] = [
        {"time_s": time_s, "snapshot": str(snapshot)}
        for time_s, snapshot in zip(times_s, snapshots)
    ]
    first.write_text(json.dumps(metadata, ensure_ascii=True), encoding="utf-8")
    return first


def _save_surface(
    poly: Any, metadata: dict[str, Any], directory: Path, display: Any = None
) -> Path:
    """Write a triangulated surface and its metadata as a snapshot.

    display is the model's display node, for its shading and scalar colors;
    without one the surface is smooth and has its solid color.
    """
    flat = display is not None and display.GetInterpolation() == 0
    # Explicit normals preserve Slicer's flat/smooth interpolation choice.
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.SetSplitting(flat)
    normals.SetFeatureAngle(0 if flat else 180)
    normals.ComputePointNormalsOn()
    normals.ConsistencyOff()
    normals.Update()
    # Splitting flat faces changes vertex count; capture scalar colors afterward.
    poly.DeepCopy(normals.GetOutput())
    if display is not None and display.GetScalarVisibility():
        _capture_colors(poly, display, metadata)
    directory.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(directory / "model.vtp"))
    writer.SetInputData(poly)
    if writer.Write() != 1:
        raise OSError("Could not write model snapshot.")
    path = directory / "snapshot.json"
    path.write_text(json.dumps(metadata, ensure_ascii=True), encoding="utf-8")
    return path


def _keep_outward(poly: Any, transform: Any, point: Any) -> None:
    """Turn the faces of a transformed surface outward again if it was mirrored.

    Mirroring points leaves the polygons' vertex order as it was, which then
    winds clockwise from outside: USD would take the faces as inward.
    """
    if not _is_mirrored(transform, point):
        return
    reverse = vtk.vtkReverseSense()
    reverse.SetInputData(poly)
    reverse.ReverseCellsOn()
    reverse.ReverseNormalsOff()  # the transform already mirrored these
    reverse.Update()
    poly.DeepCopy(reverse.GetOutput())


def _is_mirrored(transform: Any, point: Any) -> bool:
    """Whether the transform swaps handedness, e.g. a reflection.

    The sign of its Jacobian determinant is the same everywhere for an
    invertible transform, so one point decides for non-linear ones too.
    """
    transform.Update()
    derivative = [[0.0] * 3 for _ in range(3)]
    transform.InternalTransformDerivative(point, [0.0] * 3, derivative)
    return vtk.vtkMath.Determinant3x3(derivative) < 0


def _capture_colors(poly: Any, display: Any, metadata: dict[str, Any]) -> None:
    """Bake Slicer's selected point/cell lookup-table colors into the snapshot."""
    name = display.GetActiveScalarName()
    location = display.GetActiveAttributeLocation()
    if location not in (vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                        vtk.vtkDataObject.FIELD_ASSOCIATION_CELLS):
        raise ValueError("Only point or cell scalar coloring is supported.")
    point_colors = location == vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS
    arrays = poly.GetPointData() if point_colors else poly.GetCellData()
    values = arrays.GetArray(name) if name else arrays.GetScalars()
    if values is None:
        raise ValueError("The selected display scalar array is missing.")
    flag = display.GetScalarRangeFlag()
    color_node = display.GetColorNode()
    lut = color_node.GetScalarsToColors() if color_node else None
    if lut is None and flag != display.UseDirectMapping:
        raise ValueError("The scalar display requires a color lookup table.")
    lookup = lut.NewInstance() if lut else vtk.vtkLookupTable()
    if lut:
        lookup.DeepCopy(lut)
    if flag == display.UseDataScalarRange:
        lookup.SetRange(values.GetRange())
    elif flag == display.UseManualScalarRange:
        lookup.SetRange(display.GetScalarRange())
    elif flag == display.UseDataTypeScalarRange:
        lookup.SetRange(values.GetDataTypeMin(), values.GetDataTypeMax())
    mode = (
        vtk.VTK_COLOR_MODE_DIRECT_SCALARS
        if flag == display.UseDirectMapping
        else vtk.VTK_COLOR_MODE_MAP_SCALARS
    )
    colors = lookup.MapScalars(values, mode, -1)
    metadata["rgba"] = [[v / 255.0 for v in colors.GetTuple4(i)]
                        for i in range(colors.GetNumberOfTuples())]
    metadata["color_interpolation"] = "vertex" if point_colors else "uniform"
    if mode == vtk.VTK_COLOR_MODE_MAP_SCALARS and values.GetNumberOfComponents() == 1:
        # The values shown, for viewers that color by a value themselves.
        metadata["color_by"] = values.GetName()
        metadata["color_range"] = list(lookup.GetRange())
