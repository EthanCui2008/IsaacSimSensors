# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Population of the Warp scene cache from a USD stage.

The stage is parsed once (on simulation start or on an explicit rebuild). Geometry under a rigid body, or flagged
with the ``isaac:multiphysics:dynamic`` attribute, becomes a dynamic mesh that follows the pose of the tracked
prim; everything else is merged into the static BVH. Only ``pxr`` is required (no Kit), and it is imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .bands import NUM_BANDS
from .material_registry import _log_warn, resolve_prim_material
from .warp_scene_cache import LIGHT_MODEL_NAMES, WarpSceneCache, rotate_vectors

__all__ = ["DYNAMIC_ATTRIBUTE", "LIGHT_ATTRIBUTE_NAMES", "SceneBinding", "populate_cache_from_stage"]

LIGHT_ATTRIBUTE_NAMES: dict[str, str] = {
    "band_power": "isaac:spectral:bandPower",
    "light_model": "isaac:spectral:lightModel",
    "modulation_hz": "isaac:spectral:modulationHz",
    "beacon_id": "isaac:spectral:beaconId",
}
"""USD attributes that turn a ``UsdLux`` light into a multi-band light."""

DYNAMIC_ATTRIBUTE = "isaac:multiphysics:dynamic"
"""Boolean USD attribute that forces the geometry under a prim to be tracked as dynamic (or static if false)."""

_REVOLVE_SEGMENTS = 24
_SPHERE_RINGS = 12


@dataclass
class SceneBinding:
    """Mapping between the scene cache entries and the USD prims whose poses drive them."""

    meters_per_unit: float = 1.0
    """Stage linear unit in meters."""
    dynamic_paths: list[str] = field(default_factory=list)
    """Path of the tracked prim of each dynamic mesh, ordered like ``WarpSceneCache.dynamic_object_ids``."""
    light_paths: list[str] = field(default_factory=list)
    """Path of the light prim of each light, indexed by light id."""


def _triangulate(face_vertex_counts: np.ndarray, face_vertex_indices: np.ndarray) -> np.ndarray:
    """Triangulate polygons with a fan around the first vertex of each face.

    Args:
        face_vertex_counts: Number of vertices of each face.
        face_vertex_indices: Vertex indices of all faces.

    Returns:
        Triangle indices (shape ``(T, 3)``).
    """
    counts = np.asarray(face_vertex_counts, dtype=np.int64)
    indices = np.asarray(face_vertex_indices, dtype=np.int64)
    if counts.size == 0:
        return np.zeros((0, 3), dtype=np.int32)
    starts = np.cumsum(counts) - counts
    triangles = []
    for k in range(1, int(counts.max()) - 1):
        selected = starts[counts > k + 1]
        triangles.append(np.stack([indices[selected], indices[selected + k], indices[selected + k + 1]], axis=-1))
    if not triangles:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(triangles, axis=0).astype(np.int32)


def _create_revolved(profile: list[tuple[float, float]], axis: str) -> tuple[np.ndarray, np.ndarray]:
    """Create a surface of revolution.

    Args:
        profile: (radius, height) pairs from the top to the bottom of the shape.
        axis: Revolution axis (``"X"``, ``"Y"``, or ``"Z"``).

    Returns:
        Vertices (shape ``(V, 3)``) and triangle indices (shape ``(T, 3)``).
    """
    angles = np.linspace(0.0, 2.0 * np.pi, _REVOLVE_SEGMENTS, endpoint=False)
    rings = [np.stack([r * np.cos(angles), r * np.sin(angles), np.full_like(angles, h)], axis=-1) for r, h in profile]
    vertices = np.concatenate(rings, axis=0)
    triangles = []
    segment = np.arange(_REVOLVE_SEGMENTS)
    following = (segment + 1) % _REVOLVE_SEGMENTS
    for ring in range(len(profile) - 1):
        a = ring * _REVOLVE_SEGMENTS + segment
        b = ring * _REVOLVE_SEGMENTS + following
        c = a + _REVOLVE_SEGMENTS
        d = b + _REVOLVE_SEGMENTS
        if profile[ring][0] > 0.0:
            triangles.append(np.stack([a, c, b], axis=-1))
        if profile[ring + 1][0] > 0.0:
            triangles.append(np.stack([b, c, d], axis=-1))
    indices = np.concatenate(triangles, axis=0).astype(np.int32)
    if axis == "X":
        vertices = vertices[:, [2, 0, 1]]
    elif axis == "Y":
        vertices = vertices[:, [1, 2, 0]]
    return vertices.astype(np.float32), indices


def _create_gprim_mesh(prim: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Create the triangle mesh of a geometric prim in its local frame.

    Args:
        prim: USD prim (``Usd.Prim``).

    Returns:
        Vertices and triangle indices, or ``None`` if the prim type is not supported.
    """
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts or not indices:
            return None
        triangles = _triangulate(np.asarray(counts), np.asarray(indices))
        return (np.asarray(points, dtype=np.float32), triangles) if len(triangles) else None
    if prim.IsA(UsdGeom.Cube):
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) * 0.5
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float32) * half
        indices = np.array(
            [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
             [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
            dtype=np.int32,
        )  # fmt: skip
        return corners, indices
    if prim.IsA(UsdGeom.Sphere):
        radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
        polar = np.linspace(0.0, np.pi, _SPHERE_RINGS + 1)
        profile = [(max(radius * np.sin(angle), 0.0) if 0 < i < _SPHERE_RINGS else 0.0, radius * np.cos(angle))
                   for i, angle in enumerate(polar)]  # fmt: skip
        return _create_revolved(profile, "Z")
    if prim.IsA(UsdGeom.Capsule):
        capsule = UsdGeom.Capsule(prim)
        radius = float(capsule.GetRadiusAttr().Get() or 0.5)
        half = float(capsule.GetHeightAttr().Get() or 1.0) * 0.5
        quarter = np.linspace(0.0, np.pi * 0.5, _SPHERE_RINGS // 2 + 1)
        top = [(radius * np.sin(angle) if i > 0 else 0.0, half + radius * np.cos(angle))
               for i, angle in enumerate(quarter)]  # fmt: skip
        bottom = [(radius, -height) for radius, height in reversed(top)]
        return _create_revolved(top + bottom, capsule.GetAxisAttr().Get() or "Z")
    if prim.IsA(UsdGeom.Cylinder):
        cylinder = UsdGeom.Cylinder(prim)
        radius = float(cylinder.GetRadiusAttr().Get() or 1.0)
        half = float(cylinder.GetHeightAttr().Get() or 2.0) * 0.5
        profile = [(0.0, half), (radius, half), (radius, -half), (0.0, -half)]
        return _create_revolved(profile, cylinder.GetAxisAttr().Get() or "Z")
    if prim.IsA(UsdGeom.Cone):
        cone = UsdGeom.Cone(prim)
        radius = float(cone.GetRadiusAttr().Get() or 1.0)
        half = float(cone.GetHeightAttr().Get() or 2.0) * 0.5
        return _create_revolved([(0.0, half), (radius, -half), (0.0, -half)], cone.GetAxisAttr().Get() or "Z")
    if prim.IsA(UsdGeom.Plane):
        plane = UsdGeom.Plane(prim)
        half_width = float(plane.GetWidthAttr().Get() or 2.0) * 0.5
        half_length = float(plane.GetLengthAttr().Get() or 2.0) * 0.5
        axis = plane.GetAxisAttr().Get() or "Z"
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float32) * [half_width, half_length]
        vertices = np.zeros((4, 3), dtype=np.float32)
        vertices[:, {"X": [1, 2], "Y": [2, 0], "Z": [0, 1]}[axis]] = corners
        return vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return None


def _find_tracked_prim(prim: Any, cache: dict[str, Any]) -> Any:
    """Find the prim whose pose drives a geometry prim, if the geometry is dynamic.

    Args:
        prim: Geometry prim (``Usd.Prim``).
        cache: Results keyed by prim path, shared across calls.

    Returns:
        The closest ancestor (or the prim itself) that is an enabled rigid body or is flagged as dynamic,
        or ``None`` if the geometry is static.
    """
    from pxr import UsdPhysics

    visited = []
    current = prim
    result = None
    while current and current.IsValid() and not current.IsPseudoRoot():
        path = str(current.GetPath())
        if path in cache:
            result = cache[path]
            break
        visited.append(path)
        flag = current.GetAttribute(DYNAMIC_ATTRIBUTE)
        if flag and flag.HasAuthoredValue():
            result = current if flag.Get() else None
            break
        if current.HasAPI(UsdPhysics.RigidBodyAPI):
            enabled = UsdPhysics.RigidBodyAPI(current).GetRigidBodyEnabledAttr().Get()
            if enabled is None or enabled:
                result = current
                break
        current = current.GetParent()
    for path in visited:
        cache[path] = result
    return result


def _decompose_rigid_pose(matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract the rigid part (translation and rotation) of a local-to-world matrix.

    Args:
        matrix: Local-to-world matrix (``Gf.Matrix4d``).

    Returns:
        Position (shape ``(3,)``) and orientation (shape ``(4,)``, quaternion ``wxyz``).
    """
    rigid = matrix.RemoveScaleShear()
    quaternion = rigid.ExtractRotationQuat()
    position = np.array(rigid.ExtractTranslation(), dtype=np.float64)
    return position, np.array([quaternion.GetReal(), *quaternion.GetImaginary()], dtype=np.float64)


def _infer_light_model(prim: Any, cone_angle_deg: float) -> str:
    """Infer the emission model of a light from its USD type and shaping cone.

    Args:
        prim: Light prim (``Usd.Prim``).
        cone_angle_deg: Half-angle of the shaping cone in degrees.

    Returns:
        Emission model name.
    """
    type_name = prim.GetTypeName()
    if type_name == "DistantLight":
        return "distant"
    if type_name == "DomeLight":
        return "dome"
    if cone_angle_deg < 90.0:
        return "spot"
    return "area" if type_name in ("RectLight", "DiskLight") else "point"


def populate_cache_from_stage(cache: WarpSceneCache, stage: Any) -> SceneBinding:
    """Add the visible meshes and the multi-band lights of a USD stage to a scene cache.

    - ``UsdGeom`` meshes and analytic shapes (cube, sphere, capsule, cylinder, cone, plane) are triangulated.
    - The material of each geometry prim is resolved from its SimReady non-visual base token and ``isaac:*``
      overrides (see :py:func:`resolve_prim_material`); geometry subsets are not split.
    - ``UsdLux`` lights with an ``isaac:spectral:bandPower`` attribute become multi-band lights. Lights emit
      along their local ``-Z`` axis, as in USD.

    .. warning::

        This function reads USD attributes. Call it when the scene is (re)built, never during a physics step.

    Args:
        cache: Scene cache to populate. It is not cleared first.
        stage: USD stage (``Usd.Stage``).

    Returns:
        Mapping between the cache entries and the USD prims whose poses drive them.
    """
    from pxr import Usd, UsdGeom, UsdLux

    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    binding = SceneBinding(meters_per_unit=meters_per_unit)
    xform_cache = UsdGeom.XformCache()
    tracked_cache: dict[str, Any] = {}
    first_light_id = cache.num_lights

    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.IsPseudoRoot():
            continue
        if prim.HasAPI(UsdLux.LightAPI):
            power_attribute = prim.GetAttribute(LIGHT_ATTRIBUTE_NAMES["band_power"])
            if not power_attribute or not power_attribute.HasAuthoredValue():
                continue
            power = np.asarray(power_attribute.Get(), dtype=np.float32)
            if power.shape != (NUM_BANDS,):
                _log_warn(f"Ignoring multi-band light {prim.GetPath()}: expected {NUM_BANDS} band power values")
                continue
            cone_attribute = prim.GetAttribute("inputs:shaping:cone:angle")
            cone_angle = float(cone_attribute.Get()) if cone_attribute and cone_attribute.Get() is not None else 90.0
            softness_attribute = prim.GetAttribute("inputs:shaping:cone:softness")
            softness = (
                float(softness_attribute.Get()) if softness_attribute and softness_attribute.Get() is not None else 0.0
            )
            model_attribute = prim.GetAttribute(LIGHT_ATTRIBUTE_NAMES["light_model"])
            model = model_attribute.Get() if model_attribute and model_attribute.HasAuthoredValue() else None
            if model not in LIGHT_MODEL_NAMES:
                model = _infer_light_model(prim, cone_angle)
            modulation_attribute = prim.GetAttribute(LIGHT_ATTRIBUTE_NAMES["modulation_hz"])
            beacon_attribute = prim.GetAttribute(LIGHT_ATTRIBUTE_NAMES["beacon_id"])
            position, orientation = _decompose_rigid_pose(xform_cache.GetLocalToWorldTransform(prim))
            light_id = cache.add_light_raw(
                power,
                model=model,
                position=position * meters_per_unit,
                direction=rotate_vectors(orientation, np.array([0.0, 0.0, -1.0])),
                cone_angle_deg=cone_angle,
                cone_softness=softness,
                modulation_hz=float(modulation_attribute.Get() or 0.0) if modulation_attribute else 0.0,
                beacon_id=int(beacon_attribute.Get() or 0) if beacon_attribute else 0,
                name=str(prim.GetPath()),
            )
            if light_id >= 0:
                binding.light_paths.append(str(prim.GetPath()))
            continue

        if not prim.IsA(UsdGeom.Gprim):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        mesh = _create_gprim_mesh(prim)
        if mesh is None:
            continue
        vertices, indices = mesh
        matrix = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        # USD uses the row-vector convention: world = local * matrix.
        world_vertices = vertices.astype(np.float64) @ matrix[:3, :3] + matrix[3, :3]
        material_id = resolve_prim_material(prim, cache.registry)
        tracked = _find_tracked_prim(prim, tracked_cache)
        if tracked is None:
            cache.add_mesh_raw(world_vertices * meters_per_unit, indices, material_id, name=str(prim.GetPath()))
        else:
            position, orientation = _decompose_rigid_pose(xform_cache.GetLocalToWorldTransform(tracked))
            conjugate = orientation * np.array([1.0, -1.0, -1.0, -1.0])
            local_vertices = rotate_vectors(conjugate, world_vertices - position)
            cache.add_mesh_raw(
                local_vertices * meters_per_unit,
                indices,
                material_id,
                dynamic=True,
                position=position * meters_per_unit,
                orientation=orientation,
                name=str(prim.GetPath()),
            )
            binding.dynamic_paths.append(str(tracked.GetPath()))

    if cache.num_lights - first_light_id != len(binding.light_paths):
        _log_warn("The number of multi-band lights does not match the number of tracked light prims")
    return binding
