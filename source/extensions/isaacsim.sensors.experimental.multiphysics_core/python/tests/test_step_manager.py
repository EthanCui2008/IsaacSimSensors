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

"""Kit integration tests of the multi-sensor step manager and of the USD scene cache population."""

from __future__ import annotations

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.kit.app
import omni.kit.test
import omni.timeline
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.multiphysics_core import (
    MultiSensorRuntime,
    WarpSceneCache,
    get_scene_cache,
    write_material_overrides,
)
from pxr import Sdf, UsdGeom, UsdLux, UsdPhysics


class _RecordingRuntime(MultiSensorRuntime):
    """Runtime that records the callbacks it receives."""

    def __init__(self, tracked_prim_path: str | None = None, *, is_solver: bool = False) -> None:
        self.rebuilds = 0
        self.steps = 0
        self.stops = 0
        self.step_dt = 0.0
        self.position = None
        self.num_objects = 0
        super().__init__(tracked_prim_path, is_solver=is_solver)

    def on_scene_rebuilt(self, cache: WarpSceneCache) -> None:
        self.rebuilds += 1
        self.num_objects = cache.num_objects

    def on_pose_updated(self, position: np.ndarray, orientation: np.ndarray) -> None:
        self.position = np.array(position)

    def on_physics_step(self, step_dt: float, cache: WarpSceneCache) -> None:
        self.steps += 1
        self.step_dt = step_dt

    def on_timeline_stop(self) -> None:
        self.stops += 1


class TestMultiSensorStepManager(omni.kit.test.AsyncTestCase):
    """Test the step manager lifecycle inside Kit."""

    async def setUp(self) -> None:
        """Create a stage with a static floor, a falling rigid cube, and a multi-band light."""
        await stage_utils.create_new_stage_async()
        stage = stage_utils.get_current_stage(backend="usd")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        Cube("/World/floor", sizes=1.0, scales=[10.0, 10.0, 0.1], positions=[0.0, 0.0, -0.05])
        Cube("/World/body", sizes=0.5, positions=[2.0, 0.0, 3.0])
        body = stage.GetPrimAtPath("/World/body")
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.CollisionAPI.Apply(body)
        write_material_overrides(body, base="steel", temperature_k=350.0)
        light = UsdLux.SphereLight.Define(stage, "/World/light")
        light.GetPrim().CreateAttribute("isaac:spectral:bandPower", Sdf.ValueTypeNames.FloatArray).Set(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0]
        )
        stage_utils.define_prim("/World/body/sensor", "Xform")
        self._timeline = omni.timeline.get_timeline_interface()
        SimulationManager.setup_simulation(dt=1.0 / 60.0)

    async def tearDown(self) -> None:
        """Stop the timeline."""
        self._timeline.stop()
        await omni.kit.app.get_app().next_update_async()

    async def _step(self, count: int) -> None:
        for _ in range(count):
            await omni.kit.app.get_app().next_update_async()

    async def test_lifecycle_and_scene_population(self) -> None:
        """Verify that runtimes receive rebuild, step, pose, and stop callbacks and that the cache mirrors the stage."""
        runtime = _RecordingRuntime("/World/body/sensor")
        solver = _RecordingRuntime(is_solver=True)
        self._timeline.play()
        await self._step(10)
        self.assertGreaterEqual(runtime.rebuilds, 1)
        self.assertGreater(runtime.steps, 0)
        self.assertEqual(runtime.steps, solver.steps)
        self.assertAlmostEqual(runtime.step_dt, 1.0 / 60.0, places=5)

        cache = get_scene_cache()
        self.assertEqual(cache.num_objects, 2)
        self.assertEqual(cache.num_lights, 1)
        self.assertEqual(cache.num_triangles, 24)
        self.assertEqual(len(cache.dynamic_object_ids), 1)
        body_id = cache.object_names.index("/World/body")
        self.assertEqual(cache.object_material_ids[body_id], cache.registry.get_id("steel"))
        self.assertAlmostEqual(float(cache.object_temperatures[body_id]), 350.0, places=3)

        # The sensor prim follows the falling body.
        self.assertIsNotNone(runtime.position)
        first_height = float(runtime.position[2])
        self.assertLess(first_height, 3.0)
        await self._step(20)
        self.assertLess(float(runtime.position[2]), first_height)

        self._timeline.stop()
        await self._step(2)
        self.assertEqual(runtime.stops, 1)

    async def test_released_runtime_is_not_stepped(self) -> None:
        """Verify that the manager only holds weak references to the runtimes."""
        import gc
        import weakref

        runtime = _RecordingRuntime()
        reference = weakref.ref(runtime)
        self._timeline.play()
        await self._step(5)
        self.assertGreater(runtime.steps, 0)
        del runtime
        gc.collect()
        self.assertIsNone(reference())
        await self._step(5)
