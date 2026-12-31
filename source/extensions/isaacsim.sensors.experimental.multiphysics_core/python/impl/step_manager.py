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

"""Singleton step manager that drives the shared scene cache and all multi-sensor runtimes.

Mirrors ``_SensorStepManager`` of ``isaacsim.sensors.experimental.physics``. Once per physics step it:

1. reads the world poses of the tracked dynamic prims, lights, and sensors in batched calls,
2. steps the registered field solvers (for example the lumped thermal solver),
3. uploads the scene cache changes to the device (:py:meth:`WarpSceneCache.sync`), and
4. dispatches every registered sensor runtime.

USD attributes are only parsed when the scene cache is (re)built: on simulation start or after
:py:meth:`_MultiSensorStepManager.request_rebuild`.
"""

from __future__ import annotations

import weakref
from typing import Any

import carb
import carb.profiler
import isaacsim.core.experimental.utils.backend as backend_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager

from .usd_scene import SceneBinding, populate_cache_from_stage
from .warp_scene_cache import WarpSceneCache, rotate_vectors

__all__ = ["MultiSensorRuntime", "_MultiSensorStepManager", "get_scene_cache"]

_SETTING_POSE_BACKEND = "/exts/isaacsim.sensors.experimental.multiphysics_core/pose_backend"
_SETTING_DEVICE = "/exts/isaacsim.sensors.experimental.multiphysics_core/device"
_LIGHT_AXIS = np.array([0.0, 0.0, -1.0])


class MultiSensorRuntime:
    """Base class of the sensor runtimes and field solvers driven by the step manager.

    Subclasses own their device buffers and override the hooks they need. A runtime that follows a USD prim
    sets :py:attr:`tracked_prim_path`; the step manager then provides its world pose (in meters) through
    :py:meth:`on_pose_updated` before each step, using one batched read for all runtimes.

    Args:
        tracked_prim_path: Path of the USD prim that the runtime follows, if any.
        is_solver: Whether the runtime is a field solver, stepped before the scene cache is synchronized
            (it may change object temperatures), instead of a sensor, stepped after.
    """

    def __init__(self, tracked_prim_path: str | None = None, *, is_solver: bool = False) -> None:
        self.tracked_prim_path = tracked_prim_path
        self.is_solver = is_solver
        _MultiSensorStepManager.instance().register(self)

    def on_scene_rebuilt(self, cache: WarpSceneCache) -> None:
        """Called after the scene cache has been rebuilt from the stage.

        Args:
            cache: Rebuilt scene cache.
        """

    def on_pose_updated(self, position: np.ndarray, orientation: np.ndarray) -> None:
        """Called before each step with the world pose of the tracked prim.

        Args:
            position: World position in meters (shape ``(3,)``).
            orientation: World orientation (shape ``(4,)``, quaternion ``wxyz``).
        """

    def on_physics_step(self, step_dt: float, cache: WarpSceneCache) -> None:
        """Called once per physics step.

        Args:
            step_dt: Physics step duration in seconds.
            cache: Shared scene cache.
        """

    def on_timeline_stop(self) -> None:
        """Called when the simulation stops."""


class _MultiSensorStepManager:
    """Singleton manager of the shared scene cache and of the multi-sensor runtime lifecycle."""

    _instance: _MultiSensorStepManager | None = None

    def __init__(self) -> None:
        settings = carb.settings.get_settings()
        self._runtimes: weakref.WeakSet[MultiSensorRuntime] = weakref.WeakSet()
        self._cache = WarpSceneCache(device=settings.get(_SETTING_DEVICE) or None)
        self._binding: SceneBinding | None = None
        self._pose_backend: str = settings.get(_SETTING_POSE_BACKEND) or ""
        self._dynamic_prims: XformPrim | None = None
        self._dynamic_indices: np.ndarray | None = None
        self._light_prims: XformPrim | None = None
        self._sensor_prims: XformPrim | None = None
        self._sensor_runtimes: list[weakref.ReferenceType[MultiSensorRuntime]] = []
        self._rebuild_requested = True
        self._sensors_dirty = True

        self._post_step_callback = SimulationManager.register_callback(
            self._on_physics_step, event=SimulationEvent.PHYSICS_POST_STEP
        )
        self._stop_callback = SimulationManager.register_callback(
            self._on_timeline_stop, event=SimulationEvent.SIMULATION_STOPPED
        )
        self._start_callback = SimulationManager.register_callback(
            self._on_simulation_start, event=SimulationEvent.SIMULATION_STARTED
        )

    @classmethod
    def instance(cls) -> _MultiSensorStepManager:
        """Get the singleton instance, creating it if necessary.

        Returns:
            Singleton instance of the manager.
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def destroy(cls) -> None:
        """Deregister the simulation callbacks and release the singleton instance."""
        instance = cls._instance
        if instance is None:
            return
        for uid in (instance._post_step_callback, instance._stop_callback, instance._start_callback):
            SimulationManager.deregister_callback(uid)
        cls._instance = None

    @property
    def cache(self) -> WarpSceneCache:
        """Shared scene cache."""
        return self._cache

    def register(self, runtime: MultiSensorRuntime) -> None:
        """Register a runtime to receive step updates.

        Args:
            runtime: Sensor runtime or field solver.
        """
        self._runtimes.add(runtime)
        self._sensors_dirty = True

    def request_rebuild(self) -> None:
        """Request the scene cache to be rebuilt from the stage before the next step.

        Call it after changing the stage topology, materials, or multi-band light attributes while simulating.
        """
        self._rebuild_requested = True

    def rebuild(self) -> None:
        """Rebuild the scene cache from the current stage (parses USD)."""
        stage = stage_utils.get_current_stage(backend="usd")
        self._cache.clear()
        self._binding = populate_cache_from_stage(self._cache, stage)
        unique_paths = list(dict.fromkeys(self._binding.dynamic_paths))
        self._dynamic_prims = XformPrim(unique_paths, resolve_paths=False) if unique_paths else None
        self._dynamic_indices = np.array([unique_paths.index(path) for path in self._binding.dynamic_paths], dtype=int)
        light_paths = self._binding.light_paths
        self._light_prims = XformPrim(light_paths, resolve_paths=False) if light_paths else None
        self._rebuild_requested = False
        self._sensors_dirty = True
        carb.log_info(
            f"Multi-sensor scene cache rebuilt: {self._cache.num_objects} objects "
            f"({len(unique_paths)} tracked), {self._cache.num_triangles} triangles, {self._cache.num_lights} lights"
        )
        for runtime in list(self._runtimes):
            runtime.on_scene_rebuilt(self._cache)

    def _read_world_poses(self, prims: XformPrim) -> tuple[np.ndarray, np.ndarray]:
        """Read the world poses of a batch of prims with the configured backend.

        Args:
            prims: Prims wrapper.

        Returns:
            Positions in meters (shape ``(N, 3)``) and orientations (shape ``(N, 4)``, quaternion ``wxyz``).
        """
        if self._pose_backend:
            with backend_utils.use_backend(self._pose_backend):
                positions, orientations = prims.get_world_poses()
        else:
            positions, orientations = prims.get_world_poses()
        return positions.numpy() * self._binding.meters_per_unit, orientations.numpy()

    def _update_sensor_prims(self) -> None:
        """Rebuild the batched wrapper over the prims tracked by the runtimes."""
        runtimes = [runtime for runtime in self._runtimes if runtime.tracked_prim_path]
        self._sensor_runtimes = [weakref.ref(runtime) for runtime in runtimes]
        paths = [runtime.tracked_prim_path for runtime in runtimes]
        self._sensor_prims = XformPrim(paths, resolve_paths=False) if paths else None
        self._sensors_dirty = False

    def _on_simulation_start(self, event: Any) -> None:
        """Handle simulation start events.

        Args:
            event: Simulation start event data.
        """
        self._rebuild_requested = True

    @carb.profiler.profile
    def _on_physics_step(self, step_dt: float, context: Any = None) -> None:
        """Handle physics step events.

        Args:
            step_dt: Physics step duration in seconds.
            context: Physics step context data.
        """
        if not self._runtimes:
            return
        if self._rebuild_requested:
            self.rebuild()
        if self._sensors_dirty:
            self._update_sensor_prims()

        if self._dynamic_prims is not None:
            positions, orientations = self._read_world_poses(self._dynamic_prims)
            self._cache.set_dynamic_poses(positions[self._dynamic_indices], orientations[self._dynamic_indices])
        if self._light_prims is not None:
            positions, orientations = self._read_world_poses(self._light_prims)
            directions = rotate_vectors(orientations, _LIGHT_AXIS)
            for light_id in range(positions.shape[0]):
                self._cache.set_light_pose(light_id, positions[light_id], directions[light_id])
        if self._sensor_prims is not None:
            positions, orientations = self._read_world_poses(self._sensor_prims)
            for index, reference in enumerate(self._sensor_runtimes):
                runtime = reference()
                if runtime is not None:
                    runtime.on_pose_updated(positions[index], orientations[index])

        runtimes = list(self._runtimes)
        for runtime in runtimes:
            if runtime.is_solver:
                runtime.on_physics_step(step_dt, self._cache)
        self._cache.sync()
        for runtime in runtimes:
            if not runtime.is_solver:
                runtime.on_physics_step(step_dt, self._cache)

    def _on_timeline_stop(self, event: Any) -> None:
        """Handle timeline stop events.

        Args:
            event: Timeline stop event data.
        """
        for runtime in list(self._runtimes):
            runtime.on_timeline_stop()
        self._rebuild_requested = True


def get_scene_cache() -> WarpSceneCache:
    """Get the scene cache shared by all multi-sensor runtimes.

    Returns:
        Shared scene cache.
    """
    return _MultiSensorStepManager.instance().cache
