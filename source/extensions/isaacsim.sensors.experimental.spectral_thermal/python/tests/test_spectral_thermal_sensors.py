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

"""Kit integration tests of the multi-band lights and of the spectral and thermal sensor runtimes."""

from __future__ import annotations

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.kit.app
import omni.kit.test
import omni.timeline
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.multiphysics_core import Band, get_scene_cache, write_material_overrides
from isaacsim.sensors.experimental.spectral_thermal import (
    IRBeaconEmitter,
    IRBeaconReceiver,
    MultiBandLight,
    NIRIlluminatorLight,
    SensorPrim,
    SensorRuntime,
    SolarSpectralLight,
    SpectralPhotodiode,
    ThermalCamera,
    ThermalDynamicsRuntime,
    UVCLampLight,
    UVSensor,
)
from pxr import UsdGeom, UsdLux, UsdPhysics


class TestSpectralThermalSensors(omni.kit.test.AsyncTestCase):
    """Test the spectral and thermal sensors on a USD stage inside Kit."""

    async def setUp(self) -> None:
        """Create a stage with a floor, a hot cube, and a glass pane in front of it."""
        await stage_utils.create_new_stage_async()
        stage = stage_utils.get_current_stage(backend="usd")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        Cube("/World/floor", sizes=1.0, scales=[10.0, 10.0, 0.1], positions=[0.0, 0.0, -0.05])
        Cube("/World/hot_cube", sizes=1.0, positions=[3.0, 0.0, 0.5])
        write_material_overrides(stage.GetPrimAtPath("/World/floor"), base="concrete")
        write_material_overrides(stage.GetPrimAtPath("/World/hot_cube"), base="wood", temperature_k=400.0)
        self._stage = stage
        self._timeline = omni.timeline.get_timeline_interface()
        SimulationManager.setup_simulation(dt=1.0 / 60.0)

    async def tearDown(self) -> None:
        """Stop the timeline."""
        self._timeline.stop()
        await omni.kit.app.get_app().next_update_async()

    async def _step(self, count: int = 5) -> None:
        for _ in range(count):
            await omni.kit.app.get_app().next_update_async()

    def _add_glass(self) -> None:
        """Add a thin glass pane between the sensors and the hot cube."""
        Cube("/World/glass", sizes=1.0, scales=[0.005, 4.0, 4.0], positions=[1.5, 0.0, 0.5])
        write_material_overrides(self._stage.GetPrimAtPath("/World/glass"), base="clear_glass")

    async def test_multi_band_light_authoring(self) -> None:
        """Verify the USD attributes authored by the multi-band lights and their presets."""
        lamp = UVCLampLight("/World/uvc", power_w=8.0, positions=[2.2, 0.0, 1.2])
        np.testing.assert_allclose(lamp.get_band_powers()[0], np.eye(10)[int(Band.UV_C)] * 8.0)
        prim = self._stage.GetPrimAtPath("/World/uvc")
        self.assertTrue(prim.HasAPI(UsdLux.LightAPI))
        self.assertEqual(UsdLux.LightAPI(prim).GetIntensityAttr().Get(), 0.0)
        lamp.set_band_powers(np.eye(10)[int(Band.UV_C)] * 2.0)
        self.assertAlmostEqual(float(prim.GetAttribute("isaac:spectral:bandPower").Get()[0]), 2.0)

        sun = SolarSpectralLight("/World/sun")
        self.assertEqual(self._stage.GetPrimAtPath("/World/sun").GetTypeName(), "DistantLight")
        self.assertGreater(float(sun.get_band_powers()[0][int(Band.VIS_G)]), 100.0)
        beacon = IRBeaconEmitter("/World/beacon", beacon_id=42)
        self.assertEqual(self._stage.GetPrimAtPath("/World/beacon").GetAttribute("isaac:spectral:beaconId").Get(), 42)
        self.assertEqual(len(beacon.paths), 1)
        # Wrapping an existing light without a specification keeps its attributes.
        wrapped = MultiBandLight("/World/uvc")
        self.assertAlmostEqual(float(wrapped.get_band_powers()[0][int(Band.UV_C)]), 2.0)

    async def test_thermal_camera_reads_hot_cube(self) -> None:
        """Verify that a thermal camera attached to a prim reads the temperature authored on the cube."""
        camera = SensorRuntime(
            SensorPrim.create("/World/thermal_camera", positions=[0.0, 0.0, 0.5]),
            ThermalCamera(width=16, height=12, horizontal_fov_deg=30.0, netd_k=0.0),
        )
        self._timeline.play()
        await self._step()
        temperature = camera.model.get_temperature()
        self.assertEqual(temperature.shape, (12, 16))
        self.assertGreater(float(temperature[6, 8]), 385.0)
        self.assertLess(float(temperature[6, 8]), 400.0)
        self.assertEqual(get_scene_cache().num_objects, 2)

    async def test_glass_blocks_lwir_and_uvc(self) -> None:
        """Verify the glass acceptance behavior on a USD stage: LWIR and UV-C blocked, NIR transmitted."""
        self._add_glass()
        UVCLampLight("/World/uvc", power_w=10.0, positions=[2.2, 0.0, 1.2])
        # Lights emit along their local -Z axis: pitch the illuminator so that it points along -X, at the sensors.
        NIRIlluminatorLight("/World/nir", wavelength_nm=940, power_w=5.0, positions=[2.0, 0.2, 0.5],
                            orientations=[0.7071068, 0.0, 0.7071068, 0.0])  # fmt: skip
        sensors = {
            "thermal": ThermalCamera(width=16, height=12, horizontal_fov_deg=30.0, netd_k=0.0),
            "uv": UVSensor.uvtron(),
            "nir": SpectralPhotodiode(bands=Band.NIR_940),
        }
        runtimes = [
            SensorRuntime(SensorPrim.create(f"/World/{name}_sensor", positions=[0.0, 0.0, 0.5]), model)
            for name, model in sensors.items()
        ]
        self._timeline.play()
        await self._step()
        self.assertEqual(len(runtimes), 3)
        self.assertLess(float(sensors["thermal"].get_temperature()[6, 8]), 300.0)
        self.assertLess(float(sensors["uv"].get_irradiance()[int(Band.UV_C)]), 1e-9)
        self.assertFalse(sensors["uv"].is_flame_detected())
        self.assertGreater(float(sensors["nir"].get_irradiance()[int(Band.NIR_940)]), 1e-3)

    async def test_sensor_follows_moving_prim_and_beacon(self) -> None:
        """Verify that sensor and light poses are refreshed every step without rebuilding the cache."""
        IRBeaconEmitter("/World/beacon", beacon_id=7, positions=[0.0, 3.0, 0.5],
                        orientations=[0.7071068, -0.7071068, 0.0, 0.0])  # fmt: skip
        prim = SensorPrim.create("/World/receiver", positions=[0.0, 0.0, 0.5])
        receiver = SensorRuntime(prim, IRBeaconReceiver())
        self._timeline.play()
        await self._step()
        # The receiver looks along +X: the beacon on its left (+Y) is outside its field of view.
        self.assertFalse(receiver.model.is_detected())
        # Yaw the receiver by +90 degrees so that it faces the beacon.
        prim.set_world_poses(orientations=[0.7071068, 0.0, 0.0, 0.7071068])
        await self._step()
        self.assertTrue(receiver.model.is_detected())
        self.assertEqual(receiver.model.get_beacon_id(), 7)

    async def test_thermal_dynamics_runtime_heats_prim(self) -> None:
        """Verify that a thermal network raises the temperature seen by a thermal camera."""
        dynamics = ThermalDynamicsRuntime()
        node = dynamics.add_node("/World/floor", heat_capacity_j_per_k=10.0, convection_w_per_k=1.0,
                                 heat_generation_w=50.0)  # fmt: skip
        camera = SensorRuntime(
            SensorPrim.create(
                "/World/down_camera", positions=[-3.0, 0.0, 2.0], orientations=[0.7071068, 0.0, 0.7071068, 0.0]
            ),
            ThermalCamera(width=8, height=8, horizontal_fov_deg=20.0, netd_k=0.0),
        )
        self._timeline.play()
        await self._step(2)
        initial = float(camera.model.get_temperature().mean())
        await self._step(120)
        self.assertGreater(float(dynamics.solver.temperatures[node]), 295.0)
        self.assertGreater(float(camera.model.get_temperature().mean()), initial + 1.0)

    async def test_sensor_resets_on_timeline_stop(self) -> None:
        """Verify that sensor models are reset when the simulation stops and resume on the next play."""
        camera = SensorRuntime("/World/camera", ThermalCamera(width=4, height=4, netd_k=0.0))
        self._timeline.play()
        await self._step()
        self.assertGreater(camera.model.frame, 0)
        self._timeline.stop()
        await self._step(2)
        self.assertEqual(camera.model.frame, 0)
        self._timeline.play()
        await self._step()
        self.assertGreater(camera.model.frame, 0)
