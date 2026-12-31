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

"""Shared Warp scene cache: geometry BVHs, material tables, and multi-band light tables.

The cache holds everything the sensor kernels need in contiguous Warp arrays so that no USD attribute is read
during a physics step:

- all static geometry merged into one ``wp.Mesh`` (built once, never refit),
- each dynamic (moving) mesh as its own ``wp.Mesh`` in its local frame plus a per-step rigid transform,
- per-object material ids and temperatures,
- per-material spectral tables,
- the multi-band light table.

Geometry and lights can be injected directly (:py:meth:`WarpSceneCache.add_mesh_raw`,
:py:meth:`WarpSceneCache.add_light_raw`) so that the cache and the kernels that consume it run without Kit.
All lengths are in meters and all orientations are ``wxyz`` quaternions.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any

import numpy as np
import warp as wp

from .bands import AMBIENT_TEMPERATURE_K, NUM_BANDS, PLANCK_LUT_T_STEP_K, compute_planck_lut
from .material_registry import MaterialRegistry

__all__ = ["LightModel", "SceneData", "WarpSceneCache", "vec10"]

vec10 = wp.types.vector(length=NUM_BANDS, dtype=wp.float32)
"""Warp vector type holding one value per spectral band."""


class LightModel(IntEnum):
    """Emission model of a multi-band light."""

    POINT = 0
    """Isotropic point emitter. Band power is the total radiant power in Watts."""
    SPOT = 1
    """Cone emitter. Band power is the total radiant power in Watts, spread over the cone."""
    AREA = 2
    """One-sided Lambertian emitter (cosine lobe around the emission axis). Band power is in Watts."""
    DISTANT = 3
    """Directional emitter at infinity. Band power is the irradiance on a surface facing the light in W / m^2."""
    DOME = 4
    """Uniform environment. Band power is the irradiance on an unoccluded surface in W / m^2."""


LIGHT_MODEL_NAMES = {"point": LightModel.POINT, "spot": LightModel.SPOT, "area": LightModel.AREA,
                     "distant": LightModel.DISTANT, "dome": LightModel.DOME}  # fmt: skip


@wp.struct
class SceneData:
    """Scene buffers passed to the sensor kernels."""

    has_static_mesh: wp.int32
    static_mesh: wp.uint64
    static_face_object: wp.array(dtype=wp.int32)
    num_dynamic: wp.int32
    dynamic_mesh: wp.array(dtype=wp.uint64)
    dynamic_xform: wp.array(dtype=wp.transform)
    dynamic_inv_xform: wp.array(dtype=wp.transform)
    dynamic_object: wp.array(dtype=wp.int32)
    object_material: wp.array(dtype=wp.int32)
    object_temperature: wp.array(dtype=wp.float32)
    mat_reflectance: wp.array(dtype=vec10)
    mat_transmittance: wp.array(dtype=vec10)
    mat_emissivity: wp.array(dtype=vec10)
    mat_roughness: wp.array(dtype=wp.float32)
    mat_fluorescence_yield: wp.array(dtype=wp.float32)
    mat_fluorescence_src: wp.array(dtype=wp.int32)
    mat_fluorescence_dst: wp.array(dtype=wp.int32)
    num_lights: wp.int32
    light_model: wp.array(dtype=wp.int32)
    light_position: wp.array(dtype=wp.vec3)
    light_direction: wp.array(dtype=wp.vec3)
    light_power: wp.array(dtype=vec10)
    light_cos_cone: wp.array(dtype=wp.float32)
    light_softness: wp.array(dtype=wp.float32)
    planck_lut: wp.array(dtype=vec10)
    planck_lut_size: wp.int32
    planck_inv_step: wp.float32
    ambient_radiance: vec10


def _normalize(vector: Any) -> np.ndarray:
    """Normalize a 3D vector.

    Args:
        vector: Vector to normalize.

    Returns:
        Unit vector (``float32``). A zero vector is returned unchanged.
    """
    array = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(array)
    return (array / norm if norm > 0.0 else array).astype(np.float32)


def rotate_vectors(orientations: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate vectors by ``wxyz`` quaternions.

    Args:
        orientations: Quaternions ``wxyz`` (shape ``(..., 4)``).
        vectors: Vectors (shape ``(..., 3)``).

    Returns:
        Rotated vectors (shape ``(..., 3)``).
    """
    orientations = np.asarray(orientations, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    w = orientations[..., :1]
    xyz = orientations[..., 1:]
    t = 2.0 * np.cross(xyz, vectors)
    return vectors + w * t + np.cross(xyz, t)


def _pack_transforms(positions: np.ndarray, orientations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack poses into Warp transforms (``px, py, pz, qx, qy, qz, qw``) and their inverses.

    Args:
        positions: Positions (shape ``(N, 3)``).
        orientations: Quaternions ``wxyz`` (shape ``(N, 4)``).

    Returns:
        Transforms and inverse transforms (shape ``(N, 7)``, ``float32``).
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    orientations = np.asarray(orientations, dtype=np.float64).reshape(-1, 4)
    orientations = orientations / np.linalg.norm(orientations, axis=-1, keepdims=True)
    conjugates = orientations * np.array([1.0, -1.0, -1.0, -1.0])
    inverse_positions = -rotate_vectors(conjugates, positions)
    forward = np.concatenate([positions, orientations[:, 1:], orientations[:, :1]], axis=-1)
    inverse = np.concatenate([inverse_positions, conjugates[:, 1:], conjugates[:, :1]], axis=-1)
    return forward.astype(np.float32), inverse.astype(np.float32)


class WarpSceneCache:
    """GPU scene cache shared by all Warp-based sensors.

    Args:
        device: Warp device on which the buffers live. Defaults to the preferred Warp device.
        registry: Material registry. A new registry with the default materials is created if not given.
    """

    def __init__(self, device: str | wp.context.Device | None = None, registry: MaterialRegistry | None = None) -> None:
        self._device = wp.get_device(device) if device is not None else wp.get_preferred_device()
        self._registry = registry if registry is not None else MaterialRegistry()
        self._planck_lut = wp.array(compute_planck_lut(), dtype=vec10, device=self._device)
        self._ambient_temperature_k = AMBIENT_TEMPERATURE_K
        self._ambient_band_radiance = np.zeros(NUM_BANDS, dtype=np.float32)
        self._data = SceneData()
        self.clear()

    """
    Properties.
    """

    @property
    def device(self) -> wp.context.Device:
        """Warp device on which the scene buffers live."""
        return self._device

    @property
    def registry(self) -> MaterialRegistry:
        """Material registry used to resolve material ids."""
        return self._registry

    @property
    def data(self) -> SceneData:
        """Scene buffers to pass to the sensor kernels. Call :py:meth:`sync` first."""
        return self._data

    @property
    def num_objects(self) -> int:
        """Number of mesh objects (static and dynamic)."""
        return len(self._object_materials)

    @property
    def num_lights(self) -> int:
        """Number of lights in the light table (dome lights are folded into the ambient radiance)."""
        return len(self._light_models)

    @property
    def num_triangles(self) -> int:
        """Total number of triangles (static and dynamic)."""
        return sum(len(indices) for indices in self._static_indices) + sum(
            len(indices) for indices in self._dynamic_indices
        )

    @property
    def object_names(self) -> list[str]:
        """Names (USD prim paths when populated from a stage) of the mesh objects, indexed by object id."""
        return self._object_names

    @property
    def light_names(self) -> list[str]:
        """Names (USD prim paths when populated from a stage) of the lights, indexed by light id."""
        return self._light_names

    @property
    def dynamic_object_ids(self) -> list[int]:
        """Object ids of the dynamic meshes, in the order expected by :py:meth:`set_dynamic_poses`."""
        return self._dynamic_object_ids

    @property
    def object_material_ids(self) -> np.ndarray:
        """Copy of the per-object material ids (shape ``(num_objects,)``)."""
        return np.array(self._object_materials, dtype=np.int32)

    @property
    def object_temperatures(self) -> np.ndarray:
        """Copy of the per-object temperatures in Kelvin (shape ``(num_objects,)``)."""
        return np.array(self._object_temperatures, dtype=np.float32)

    @property
    def light_modulations_hz(self) -> np.ndarray:
        """Modulation (carrier) frequency of each light in Hz (shape ``(num_lights,)``)."""
        return np.array(self._light_modulations, dtype=np.float32)

    @property
    def light_beacon_ids(self) -> np.ndarray:
        """Digital beacon code of each light (shape ``(num_lights,)``)."""
        return np.array(self._light_beacon_ids, dtype=np.int64)

    """
    Methods.
    """

    def clear(self) -> None:
        """Remove all geometry, lights, and ambient (dome) contributions from the cache."""
        self._object_names: list[str] = []
        self._object_materials: list[int] = []
        self._object_temperatures: list[float] = []
        self._static_vertices: list[np.ndarray] = []
        self._static_indices: list[np.ndarray] = []
        self._static_object_ids: list[int] = []
        self._dynamic_vertices: list[np.ndarray] = []
        self._dynamic_indices: list[np.ndarray] = []
        self._dynamic_object_ids: list[int] = []
        self._dynamic_positions: list[np.ndarray] = []
        self._dynamic_orientations: list[np.ndarray] = []
        self._light_names: list[str] = []
        self._light_models: list[int] = []
        self._light_positions: list[np.ndarray] = []
        self._light_directions: list[np.ndarray] = []
        self._light_powers: list[np.ndarray] = []
        self._light_cos_cones: list[float] = []
        self._light_softnesses: list[float] = []
        self._light_modulations: list[float] = []
        self._light_beacon_ids: list[int] = []
        self._dome_band_irradiance = np.zeros(NUM_BANDS, dtype=np.float32)
        # Warp-side objects (kept alive here because `SceneData` only stores mesh ids).
        self._static_mesh: wp.Mesh | None = None
        self._dynamic_meshes: list[wp.Mesh] = []
        self._geometry_dirty = True
        self._lights_dirty = True
        self._poses_dirty = True
        self._temperatures_dirty = True
        self._ambient_dirty = True
        self._material_version = -1

    def add_mesh_raw(
        self,
        vertices: np.ndarray,
        indices: np.ndarray,
        mat_id: int | str = 0,
        *,
        dynamic: bool = False,
        temperature_k: float | None = None,
        position: list | np.ndarray | None = None,
        orientation: list | np.ndarray | None = None,
        name: str | None = None,
    ) -> int:
        """Add a triangle mesh to the cache.

        Static meshes are merged into a single BVH. Dynamic meshes keep their own BVH in their local frame and
        are moved with :py:meth:`set_dynamic_poses` or :py:meth:`set_object_pose` without any refit.

        Args:
            vertices: Vertex positions in meters (shape ``(V, 3)``), in the world frame for static meshes without a
                pose, otherwise in the local frame of the mesh.
            indices: Triangle vertex indices (shape ``(T, 3)`` or ``(3 * T,)``).
            mat_id: Material id or material name from the registry.
            dynamic: Whether the mesh moves during the simulation.
            temperature_k: Surface temperature in Kelvin. Defaults to the default temperature of the material.
            position: Position of the mesh frame in the world frame (shape ``(3,)``).
            orientation: Orientation of the mesh frame in the world frame (shape ``(4,)``, quaternion ``wxyz``).
            name: Object name (for example the USD prim path).

        Returns:
            Object id of the mesh.

        Raises:
            ValueError: If the vertex or index arrays have an invalid shape or the indices are out of range.
        """
        vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        indices = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        if vertices.shape[0] == 0 or indices.shape[0] == 0:
            raise ValueError("A mesh needs at least one vertex and one triangle")
        if indices.min() < 0 or indices.max() >= vertices.shape[0]:
            raise ValueError("Triangle indices are out of range")
        material_id = self._registry.get_id(mat_id) if isinstance(mat_id, str) else int(mat_id)
        if not 0 <= material_id < len(self._registry):
            raise ValueError(f"Material id {material_id} is not registered")
        position = np.zeros(3) if position is None else np.asarray(position, dtype=np.float64).reshape(3)
        orientation = (
            np.array([1.0, 0.0, 0.0, 0.0]) if orientation is None else np.asarray(orientation, dtype=np.float64)
        ).reshape(4)

        object_id = len(self._object_materials)
        self._object_names.append(name if name is not None else f"object_{object_id}")
        self._object_materials.append(material_id)
        self._object_temperatures.append(
            float(temperature_k) if temperature_k is not None else self._registry.get(material_id).temperature_k
        )
        if dynamic:
            self._dynamic_vertices.append(vertices)
            self._dynamic_indices.append(indices)
            self._dynamic_object_ids.append(object_id)
            self._dynamic_positions.append(position)
            self._dynamic_orientations.append(orientation)
        else:
            world_vertices = rotate_vectors(orientation, vertices) + position
            self._static_vertices.append(world_vertices.astype(np.float32))
            self._static_indices.append(indices)
            self._static_object_ids.append(object_id)
        self._geometry_dirty = True
        self._temperatures_dirty = True
        return object_id

    def add_light_raw(
        self,
        band_power: list | np.ndarray,
        *,
        model: LightModel | int | str = LightModel.POINT,
        position: list | np.ndarray | None = None,
        direction: list | np.ndarray | None = None,
        cone_angle_deg: float = 90.0,
        cone_softness: float = 0.0,
        modulation_hz: float = 0.0,
        beacon_id: int = 0,
        name: str | None = None,
    ) -> int:
        """Add a multi-band light to the cache.

        Args:
            band_power: Power per band (shape ``(NUM_BANDS,)``). Watts for point, spot, and area lights;
                irradiance in W / m^2 for distant and dome lights (see :class:`LightModel`).
            model: Emission model (enum member, integer value, or lowercase name).
            position: Position of the light in the world frame (shape ``(3,)``).
            direction: Emission axis in the world frame (shape ``(3,)``). For distant lights it is the direction
                in which the light travels. Defaults to ``-Z``.
            cone_angle_deg: Half-angle of the emission cone of spot lights in degrees.
            cone_softness: Fraction of the cone (from the edge inwards) over which the intensity falls off.
            modulation_hz: Carrier frequency of the light in Hz (``0`` for an unmodulated light).
            beacon_id: Digital beacon code transmitted by the light.
            name: Light name (for example the USD prim path).

        Returns:
            Light id, or ``-1`` for dome lights (which are folded into the ambient radiance).

        Raises:
            ValueError: If the band power does not have ``NUM_BANDS`` values.
        """
        power = np.asarray(band_power, dtype=np.float32)
        if power.shape != (NUM_BANDS,):
            raise ValueError(f"'band_power' must have {NUM_BANDS} values, got shape {power.shape}")
        model = LIGHT_MODEL_NAMES[model] if isinstance(model, str) else LightModel(int(model))
        if model == LightModel.DOME:
            self._dome_band_irradiance = self._dome_band_irradiance + power
            self._ambient_dirty = True
            return -1
        light_id = len(self._light_models)
        self._light_names.append(name if name is not None else f"light_{light_id}")
        self._light_models.append(int(model))
        self._light_positions.append(np.zeros(3, dtype=np.float32) if position is None else np.float32(position))
        self._light_directions.append(_normalize([0.0, 0.0, -1.0] if direction is None else direction))
        self._light_powers.append(power.copy())
        self._light_cos_cones.append(float(np.cos(np.radians(np.clip(cone_angle_deg, 0.1, 180.0)))))
        self._light_softnesses.append(float(np.clip(cone_softness, 0.0, 1.0)))
        self._light_modulations.append(float(modulation_hz))
        self._light_beacon_ids.append(int(beacon_id))
        self._lights_dirty = True
        return light_id

    def set_dynamic_poses(self, positions: np.ndarray, orientations: np.ndarray) -> None:
        """Set the world poses of all dynamic meshes in one batched call.

        Args:
            positions: Positions in meters (shape ``(D, 3)``), ordered like :py:attr:`dynamic_object_ids`.
            orientations: Orientations (shape ``(D, 4)``, quaternion ``wxyz``).

        Raises:
            ValueError: If the number of poses does not match the number of dynamic meshes.
        """
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        orientations = np.asarray(orientations, dtype=np.float64).reshape(-1, 4)
        count = len(self._dynamic_object_ids)
        if positions.shape[0] != count or orientations.shape[0] != count:
            raise ValueError(f"Expected {count} dynamic poses, got {positions.shape[0]}")
        self._dynamic_positions = list(positions)
        self._dynamic_orientations = list(orientations)
        self._poses_dirty = True

    def set_object_pose(self, object_id: int, position: list | np.ndarray, orientation: list | np.ndarray) -> None:
        """Set the world pose of one dynamic mesh.

        Args:
            object_id: Object id of a dynamic mesh.
            position: Position in meters (shape ``(3,)``).
            orientation: Orientation (shape ``(4,)``, quaternion ``wxyz``).

        Raises:
            ValueError: If the object is not a dynamic mesh.
        """
        if object_id not in self._dynamic_object_ids:
            raise ValueError(f"Object {object_id} is not a dynamic mesh")
        index = self._dynamic_object_ids.index(object_id)
        self._dynamic_positions[index] = np.asarray(position, dtype=np.float64).reshape(3)
        self._dynamic_orientations[index] = np.asarray(orientation, dtype=np.float64).reshape(4)
        self._poses_dirty = True

    def set_object_temperature(self, object_id: int, temperature_k: float) -> None:
        """Set the surface temperature of one object.

        Args:
            object_id: Object id.
            temperature_k: Surface temperature in Kelvin.
        """
        self._object_temperatures[object_id] = float(temperature_k)
        self._temperatures_dirty = True

    def set_object_temperatures(self, temperatures_k: np.ndarray) -> None:
        """Set the surface temperatures of all objects in one batched call.

        Args:
            temperatures_k: Surface temperatures in Kelvin (shape ``(num_objects,)``).

        Raises:
            ValueError: If the number of temperatures does not match the number of objects.
        """
        temperatures = np.asarray(temperatures_k, dtype=np.float32).reshape(-1)
        if temperatures.shape[0] != self.num_objects:
            raise ValueError(f"Expected {self.num_objects} temperatures, got {temperatures.shape[0]}")
        self._object_temperatures = temperatures.tolist()
        self._temperatures_dirty = True

    def set_light_pose(self, light_id: int, position: list | np.ndarray, direction: list | np.ndarray) -> None:
        """Set the position and emission axis of one light.

        Args:
            light_id: Light id.
            position: Position in meters (shape ``(3,)``).
            direction: Emission axis (shape ``(3,)``).
        """
        self._light_positions[light_id] = np.float32(position)
        self._light_directions[light_id] = _normalize(direction)
        self._lights_dirty = True

    def set_light_power(self, light_id: int, band_power: list | np.ndarray) -> None:
        """Set the band power of one light.

        Args:
            light_id: Light id.
            band_power: Power per band (shape ``(NUM_BANDS,)``).
        """
        self._light_powers[light_id] = np.asarray(band_power, dtype=np.float32).reshape(NUM_BANDS)
        self._lights_dirty = True

    def set_ambient(self, temperature_k: float | None = None, band_radiance: list | np.ndarray | None = None) -> None:
        """Set the ambient environment seen by rays that leave the scene and reflected diffusely by surfaces.

        Args:
            temperature_k: Temperature in Kelvin of the (blackbody) surroundings.
            band_radiance: Additional ambient radiance per band in W / m^2 / sr (shape ``(NUM_BANDS,)``).
        """
        if temperature_k is not None:
            self._ambient_temperature_k = float(temperature_k)
        if band_radiance is not None:
            self._ambient_band_radiance = np.asarray(band_radiance, dtype=np.float32).reshape(NUM_BANDS)
        self._ambient_dirty = True

    def compute_light_mask(self, sensor_mask: np.ndarray) -> np.ndarray:
        """Compute the bands in which lights must be evaluated for a sensor observing the given bands.

        The result is the sensor mask extended with the excitation bands of the fluorescent materials that emit
        into an observed band. Lights without power in these bands are culled by the kernels.

        Args:
            sensor_mask: 0/1 mask of the bands observed by the sensor (shape ``(NUM_BANDS,)``).

        Returns:
            0/1 mask of the bands in which lights are evaluated (shape ``(NUM_BANDS,)``).
        """
        light_mask = (np.asarray(sensor_mask, dtype=np.float32) > 0.0).astype(np.float32)
        observed = light_mask > 0.0
        for material_id in set(self._object_materials):
            material = self._registry.get(material_id)
            if material.fluorescence_yield > 0.0 and observed[material.fluorescence_dst_band]:
                light_mask[material.fluorescence_src_band] = 1.0
        return light_mask

    def populate_from_stage(self, stage: Any) -> None:
        """Add the meshes and multi-band lights of a USD stage to the cache.

        See :py:func:`~isaacsim.sensors.experimental.multiphysics_core.populate_cache_from_stage`.

        Args:
            stage: USD stage (``Usd.Stage``).
        """
        from .usd_scene import populate_cache_from_stage

        populate_cache_from_stage(self, stage)

    def sync(self) -> SceneData:
        """Upload all pending changes to the device. Call once per step before launching sensor kernels.

        Returns:
            Scene buffers to pass to the sensor kernels.
        """
        if self._geometry_dirty:
            self._build_geometry()
            self._poses_dirty = True
            self._temperatures_dirty = True
        if self._material_version != self._registry.version:
            self._upload_materials()
        if self._poses_dirty:
            self._upload_dynamic_poses()
        if self._temperatures_dirty:
            temperatures = np.asarray(self._object_temperatures or [AMBIENT_TEMPERATURE_K], dtype=np.float32)
            self._data.object_temperature = self._upload(self._data.object_temperature, temperatures, wp.float32)
            self._temperatures_dirty = False
        if self._lights_dirty:
            self._upload_lights()
        if self._ambient_dirty:
            lut = self._planck_lut.numpy()
            index = int(np.clip(round(self._ambient_temperature_k / PLANCK_LUT_T_STEP_K), 0, lut.shape[0] - 1))
            ambient = lut[index] + self._ambient_band_radiance + self._dome_band_irradiance / np.pi
            self._data.ambient_radiance = vec10(*[float(value) for value in ambient])
            self._ambient_dirty = False
        return self._data

    """
    Internal methods.
    """

    def _upload(self, current: wp.array | None, values: np.ndarray, dtype: Any) -> wp.array:
        """Upload values to the device, reusing the existing array when the size is unchanged.

        Args:
            current: Existing device array (or ``None``).
            values: Host values.
            dtype: Warp data type of the device array.

        Returns:
            Device array holding the values.
        """
        if current is not None and current.shape[0] == values.shape[0] and current.device == self._device:
            current.assign(wp.array(values, dtype=dtype, device="cpu"))
            return current
        return wp.array(values, dtype=dtype, device=self._device)

    def _build_geometry(self) -> None:
        """Build the merged static BVH and the per-object dynamic BVHs."""
        data = self._data
        if self._static_vertices:
            offsets = np.cumsum([0] + [len(vertices) for vertices in self._static_vertices[:-1]])
            points = np.concatenate(self._static_vertices, axis=0)
            indices = np.concatenate(
                [indices + offset for indices, offset in zip(self._static_indices, offsets)], axis=0
            )
            face_objects = np.concatenate(
                [
                    np.full(len(indices), object_id, dtype=np.int32)
                    for indices, object_id in zip(self._static_indices, self._static_object_ids)
                ]
            )
            self._static_mesh = wp.Mesh(
                points=wp.array(points, dtype=wp.vec3, device=self._device),
                indices=wp.array(indices.reshape(-1), dtype=wp.int32, device=self._device),
            )
            data.has_static_mesh = 1
            data.static_mesh = self._static_mesh.id
        else:
            self._static_mesh = None
            face_objects = np.zeros(1, dtype=np.int32)
            data.has_static_mesh = 0
            data.static_mesh = 0
        data.static_face_object = wp.array(face_objects, dtype=wp.int32, device=self._device)

        self._dynamic_meshes = [
            wp.Mesh(
                points=wp.array(vertices, dtype=wp.vec3, device=self._device),
                indices=wp.array(indices.reshape(-1), dtype=wp.int32, device=self._device),
            )
            for vertices, indices in zip(self._dynamic_vertices, self._dynamic_indices)
        ]
        mesh_ids = np.array([mesh.id for mesh in self._dynamic_meshes] or [0], dtype=np.uint64)
        data.num_dynamic = len(self._dynamic_meshes)
        data.dynamic_mesh = wp.array(mesh_ids, dtype=wp.uint64, device=self._device)
        data.dynamic_object = wp.array(
            np.array(self._dynamic_object_ids or [0], dtype=np.int32), dtype=wp.int32, device=self._device
        )
        data.object_material = wp.array(
            np.array(self._object_materials or [0], dtype=np.int32), dtype=wp.int32, device=self._device
        )
        data.planck_lut = self._planck_lut
        data.planck_lut_size = self._planck_lut.shape[0]
        data.planck_inv_step = 1.0 / PLANCK_LUT_T_STEP_K
        self._geometry_dirty = False

    def _upload_materials(self) -> None:
        """Upload the material tables."""
        arrays = self._registry.to_arrays()
        data = self._data
        data.mat_reflectance = wp.array(arrays["reflectance"], dtype=vec10, device=self._device)
        data.mat_transmittance = wp.array(arrays["transmittance"], dtype=vec10, device=self._device)
        data.mat_emissivity = wp.array(arrays["emissivity"], dtype=vec10, device=self._device)
        data.mat_roughness = wp.array(arrays["roughness"], dtype=wp.float32, device=self._device)
        data.mat_fluorescence_yield = wp.array(arrays["fluorescence_yield"], dtype=wp.float32, device=self._device)
        data.mat_fluorescence_src = wp.array(arrays["fluorescence_src_band"], dtype=wp.int32, device=self._device)
        data.mat_fluorescence_dst = wp.array(arrays["fluorescence_dst_band"], dtype=wp.int32, device=self._device)
        self._material_version = self._registry.version

    def _upload_dynamic_poses(self) -> None:
        """Upload the transforms of the dynamic meshes."""
        if self._dynamic_object_ids:
            forward, inverse = _pack_transforms(
                np.stack(self._dynamic_positions), np.stack(self._dynamic_orientations)
            )
        else:
            forward = inverse = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        self._data.dynamic_xform = self._upload(self._data.dynamic_xform, forward, wp.transform)
        self._data.dynamic_inv_xform = self._upload(self._data.dynamic_inv_xform, inverse, wp.transform)
        self._poses_dirty = False

    def _upload_lights(self) -> None:
        """Upload the light table."""
        data = self._data
        count = len(self._light_models)
        data.num_lights = count
        models = np.array(self._light_models or [0], dtype=np.int32)
        positions = np.array(self._light_positions or [[0.0, 0.0, 0.0]], dtype=np.float32)
        directions = np.array(self._light_directions or [[0.0, 0.0, -1.0]], dtype=np.float32)
        powers = np.array(self._light_powers or [np.zeros(NUM_BANDS)], dtype=np.float32)
        cos_cones = np.array(self._light_cos_cones or [0.0], dtype=np.float32)
        softnesses = np.array(self._light_softnesses or [0.0], dtype=np.float32)
        data.light_model = self._upload(data.light_model, models, wp.int32)
        data.light_position = self._upload(data.light_position, positions, wp.vec3)
        data.light_direction = self._upload(data.light_direction, directions, wp.vec3)
        data.light_power = self._upload(data.light_power, powers, vec10)
        data.light_cos_cone = self._upload(data.light_cos_cone, cos_cones, wp.float32)
        data.light_softness = self._upload(data.light_softness, softnesses, wp.float32)
        self._lights_dirty = False
