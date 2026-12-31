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

"""Authoring (USD prim) and runtime (simulation) classes that bind the Warp sensor models to a stage.

Mirrors the authoring/runtime split of ``isaacsim.sensors.experimental.physics``:

- :class:`SensorPrim` is an ``XformPrim`` subclass that owns the USD prim and transform of a sensor.
- :class:`SensorRuntime` binds a sensor model to a :class:`SensorPrim`. The multi-sensor step manager feeds it
  the world pose of the prim and steps the model once per physics step.
- :class:`ThermalDynamicsRuntime` drives the lumped thermal network of prims before the sensors are evaluated.
"""

from __future__ import annotations

from typing import Any, Self

import carb
import isaacsim.core.experimental.utils.prim as prim_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import warp as wp
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.sensors.experimental.multiphysics_core import AMBIENT_TEMPERATURE_K, MultiSensorRuntime, WarpSceneCache
from pxr import Sdf

from .sensor_model import SensorModel
from .thermal_dynamics import LumpedThermalSolver

__all__ = ["SensorPrim", "SensorRuntime", "ThermalDynamicsRuntime"]

_MODEL_ATTRIBUTE = "isaac:multisensor:model"


class SensorPrim(XformPrim):
    """Authoring class of a multi-sensor prim: an ``Xform`` that carries the pose of a sensor.

    The sensor frame has ``+X`` forward, ``+Y`` left, and ``+Z`` up.

    Args:
        path: Full USD path of the sensor prim. The prim is created if it does not exist.
        model_name: Name of the sensor model, authored on the prim for inspection.
        positions: World-frame positions forwarded to ``XformPrim``.
        translations: Local-frame translations forwarded to ``XformPrim``.
        orientations: Orientations as ``wxyz`` quaternions forwarded to ``XformPrim``.
        reset_xform_op_properties: Whether to reset existing xform op properties.

    Raises:
        ValueError: If both positions and translations are given or if the path refers to several prims.
    """

    def __init__(
        self,
        path: str,
        *,
        model_name: str | None = None,
        positions: list | np.ndarray | wp.array | None = None,
        translations: list | np.ndarray | wp.array | None = None,
        orientations: list | np.ndarray | wp.array | None = None,
        reset_xform_op_properties: bool = True,
    ) -> None:
        if positions is not None and translations is not None:
            raise ValueError("'positions' and 'translations' can't be both specified")
        existent_paths, nonexistent_paths = XformPrim.resolve_paths(path)
        if len(existent_paths) + len(nonexistent_paths) != 1:
            raise ValueError(f"Only one sensor prim is supported, got: {existent_paths + nonexistent_paths}")
        prim = prim_utils.get_prim_at_path(path)
        if not prim.IsValid():
            carb.log_info(f"Creating a new multi-sensor prim at path {path}")
            prim = stage_utils.define_prim(path, "Xform")
        if model_name is not None:
            prim.CreateAttribute(_MODEL_ATTRIBUTE, Sdf.ValueTypeNames.Token).Set(model_name)
        super().__init__(
            path,
            positions=positions,
            translations=translations,
            orientations=orientations,
            reset_xform_op_properties=reset_xform_op_properties,
        )

    @classmethod
    def create(cls, path: str, **kwargs: Any) -> Self:
        """Create a new sensor prim, auto-numbering the path if it already exists.

        Args:
            path: Full USD path for the sensor (for example ``/World/Robot/body/thermal_camera``).
            **kwargs: Keyword arguments forwarded to the constructor.

        Returns:
            New authoring instance wrapping the created prim.
        """
        unique_path = stage_utils.generate_next_free_path(path.rstrip("/"), prepend_default_prim=False)
        return cls(unique_path, **kwargs)


class SensorRuntime(MultiSensorRuntime):
    """Runtime that steps a Warp sensor model attached to a USD prim.

    Args:
        prim: Authoring instance, or path of the sensor prim (created if it does not exist).
        model: Sensor model to step.

    Example:

    .. code-block:: python

        >>> from isaacsim.sensors.experimental.spectral_thermal import SensorPrim, SensorRuntime, ThermalCamera
        >>>
        >>> # given a USD stage with the /World/robot prim, attach a FLIR Lepton style camera to it
        >>> sensor = SensorRuntime(
        ...     SensorPrim.create("/World/robot/thermal_camera", translations=[0.1, 0.0, 0.2]),
        ...     ThermalCamera.flir_lepton(),
        ... )  # doctest: +NO_CHECK
        >>> # after stepping the simulation
        >>> image = sensor.model.get_temperature()  # doctest: +NO_CHECK
    """

    def __init__(self, prim: SensorPrim | str, model: SensorModel) -> None:
        if isinstance(prim, str):
            prim = SensorPrim(prim, model_name=type(model).__name__, reset_xform_op_properties=False)
        self._authoring = prim
        self._model = model
        super().__init__(tracked_prim_path=prim.paths[0])

    @property
    def model(self) -> SensorModel:
        """Sensor model. Read the sensor outputs through its getters."""
        return self._model

    @property
    def prim(self) -> SensorPrim:
        """Authoring instance that owns the sensor prim."""
        return self._authoring

    def on_pose_updated(self, position: np.ndarray, orientation: np.ndarray) -> None:
        """Forward the world pose of the sensor prim to the model.

        Args:
            position: World position in meters (shape ``(3,)``).
            orientation: World orientation (shape ``(4,)``, quaternion ``wxyz``).
        """
        self._model.set_pose(position, orientation)

    def on_physics_step(self, step_dt: float, cache: WarpSceneCache) -> None:
        """Step the sensor model.

        Args:
            step_dt: Physics step duration in seconds.
            cache: Shared scene cache.
        """
        self._model.step(cache, step_dt)

    def on_timeline_stop(self) -> None:
        """Reset the sensor model when the simulation stops."""
        self._model.reset()


class ThermalDynamicsRuntime(MultiSensorRuntime):
    """Runtime that drives the surface temperature of prims with a lumped-capacitance thermal network.

    Nodes are declared by prim path and are bound to the scene cache objects (meshes) under that prim every time
    the scene cache is rebuilt.

    Args:
        ambient_temperature_k: Temperature of the ambient air and surroundings in Kelvin.
    """

    def __init__(self, ambient_temperature_k: float = AMBIENT_TEMPERATURE_K) -> None:
        self._solver = LumpedThermalSolver(ambient_temperature_k)
        self._node_paths: list[str] = []
        self._node_objects: list[list[int]] = []
        super().__init__(is_solver=True)

    @property
    def solver(self) -> LumpedThermalSolver:
        """Underlying lumped thermal network."""
        return self._solver

    def add_node(self, prim_path: str, **kwargs: Any) -> int:
        """Add a thermal node that drives the temperature of all meshes at or under a prim.

        Args:
            prim_path: Path of the prim.
            **kwargs: Node properties forwarded to :py:meth:`LumpedThermalSolver.add_node`
                (``heat_capacity_j_per_k``, ``convection_w_per_k``, ``heat_generation_w``, ...).

        Returns:
            Node index.
        """
        node = self._solver.add_node(-1, **kwargs)
        self._node_paths.append(prim_path)
        self._node_objects.append([])
        return node

    def on_scene_rebuilt(self, cache: WarpSceneCache) -> None:
        """Bind the nodes to the scene cache objects at or under their prims.

        Args:
            cache: Rebuilt scene cache.
        """
        names = cache.object_names
        for node, path in enumerate(self._node_paths):
            prefix = path.rstrip("/") + "/"
            self._node_objects[node] = [i for i, name in enumerate(names) if name == path or name.startswith(prefix)]
            if not self._node_objects[node]:
                carb.log_warn(f"Thermal node {path} does not match any mesh in the scene cache")

    def on_physics_step(self, step_dt: float, cache: WarpSceneCache) -> None:
        """Advance the thermal network and write the node temperatures to the scene cache.

        Args:
            step_dt: Physics step duration in seconds.
            cache: Shared scene cache.
        """
        temperatures = self._solver.step(None, step_dt)
        for node, object_ids in enumerate(self._node_objects):
            for object_id in object_ids:
                cache.set_object_temperature(object_id, float(temperatures[node]))
