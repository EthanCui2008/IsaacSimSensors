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

"""Phase 1 acceptance test: per-band behavior of a glass pane (standalone, no Kit).

A ``clear_glass`` pane stands between the sensors and a 400 K cube lit by a UV-C lamp, a 940 nm lamp, and a visible
lamp. Visible and near-infrared cameras see through the glass, the LWIR thermal camera is blocked by the glass and
sees the reflection of what is behind it, and a UV-C photodiode behind the glass reads zero.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

try:
    from .common import TestBase, bootstrap_extensions, create_box, create_quad, create_terrain
except ImportError:
    from common import TestBase, bootstrap_extensions, create_box, create_quad, create_terrain

bootstrap_extensions("multiphysics_core", "spectral_thermal")

import isaacsim.sensors.experimental.multiphysics_core as core  # noqa: E402
import isaacsim.sensors.experimental.spectral_thermal as st  # noqa: E402
from isaacsim.sensors.experimental.multiphysics_core import Band  # noqa: E402

wp.config.quiet = True

SENSOR_POSITION = [0.0, 0.0, 0.5]


def build_scene(with_glass: bool, heater_temperature_k: float | None = None) -> core.WarpSceneCache:
    """Build the acceptance scene."""
    cache = core.WarpSceneCache()
    cache.add_mesh_raw(*create_quad((0, 0, 0), (6, 0, 0), (0, 6, 0)), "concrete", name="floor")
    cache.add_mesh_raw(*create_box((0.5, 0.5, 0.5), (3.0, 0.0, 0.5)), "wood", temperature_k=400.0, name="cube")
    if with_glass:
        # The pane spans the whole field of view of the sensors so that no light can travel around its edges.
        cache.add_mesh_raw(*create_quad((1.5, 0, 0.5), (0, 4, 0), (0, 0, 4)), "clear_glass", name="glass")
    if heater_temperature_k is not None:
        # A warm panel behind the sensors, where the glass mirrors it towards the thermal camera.
        cache.add_mesh_raw(*create_quad((-1.0, 0, 0.5), (0, 2, 0), (0, 0, 2)), "concrete",
                           temperature_k=heater_temperature_k, name="heater")  # fmt: skip
    st.add_light_to_cache(cache, st.create_uvc_lamp_spec(power_w=10.0), position=[2.2, 0.0, 1.2], name="uvc_lamp")
    nir = st.MultiBandLightSpec(band_power=np.eye(10, dtype=np.float32)[int(Band.NIR_940)] * 5.0)
    st.add_light_to_cache(cache, nir, position=[2.0, 0.6, 0.5], name="nir_lamp")
    white = np.zeros(10, dtype=np.float32)
    white[[int(Band.VIS_B), int(Band.VIS_G), int(Band.VIS_R)]] = 5.0
    st.add_light_to_cache(cache, st.MultiBandLightSpec(band_power=white), position=[2.0, -0.6, 0.5], name="white_lamp")
    cache.sync()
    return cache


def step(sensor: st.SensorModel, cache: core.WarpSceneCache) -> st.SensorModel:
    """Place a sensor at the sensor position looking along +X and evaluate it once."""
    sensor.set_pose(SENSOR_POSITION, [1.0, 0.0, 0.0, 0.0])
    sensor.step(cache, 1.0 / 60.0)
    return sensor


class TestWarpGlassPhysics(TestBase):
    """Acceptance test of the per-band glass behavior."""

    async def test_visible_and_nir_cameras_see_through_glass(self) -> None:
        images = {}
        for with_glass in (False, True):
            cache = build_scene(with_glass)
            night_vision = step(st.NIRCamera(width=16, height=12, horizontal_fov_deg=30.0, ir_cut_enabled=False), cache)
            daylight = step(st.NIRCamera(width=16, height=12, horizontal_fov_deg=30.0, ir_cut_enabled=True), cache)
            images[with_glass] = (night_vision.get_image()[6, 8], daylight.get_image()[6, 8],
                                  night_vision.get_object_ids()[6, 8])  # fmt: skip
        # The first surface along the central ray is the cube without the glass and the glass with it.
        self.assertEqual(images[False][2], 1)
        self.assertEqual(images[True][2], 2)
        for channel, name in ((0, "night vision"), (1, "daylight")):
            open_air, behind_glass = images[False][channel], images[True][channel]
            self.assertGreater(open_air, 1e-3, name)
            self.assertGreater(behind_glass / open_air, 0.85, name)
            self.assertLess(behind_glass / open_air, 0.95, name)
        # With the IR-cut filter removed the camera also collects the 940 nm light.
        self.assertGreater(images[True][0], images[True][1] * 1.05)

    async def test_thermal_camera_is_blocked_by_glass_and_sees_reflection(self) -> None:
        def read_center(with_glass: bool, heater: float | None = None) -> float:
            camera = step(st.ThermalCamera(width=16, height=12, horizontal_fov_deg=30.0, netd_k=0.0),
                          build_scene(with_glass, heater))  # fmt: skip
            return float(camera.get_temperature()[6, 8])

        open_air = read_center(False)
        behind_glass = read_center(True)
        behind_glass_with_heater = read_center(True, heater=350.0)
        # Without glass the camera reads close to the true 400 K of the (emissivity 0.9) cube.
        self.assertGreater(open_air, 385.0)
        self.assertLess(open_air, 400.0)
        # With glass the camera reads the room-temperature glass instead of the hot cube behind it.
        self.assertAlmostEqual(behind_glass, core.AMBIENT_TEMPERATURE_K, delta=1.0)
        # The glass mirrors the warm panel behind the camera: the reading rises, but stays far below 350 K.
        self.assertGreater(behind_glass_with_heater, behind_glass + 2.0)
        self.assertLess(behind_glass_with_heater, 320.0)

    async def test_uvc_photodiode_behind_glass_reads_zero(self) -> None:
        readings = {}
        for with_glass in (False, True):
            cache = build_scene(with_glass)
            uvc = step(st.UVSensor.uvtron(), cache)
            nir = step(st.SpectralPhotodiode(bands=Band.NIR_940), cache)
            readings[with_glass] = (uvc.get_irradiance()[int(Band.UV_C)], nir.get_irradiance()[int(Band.NIR_940)],
                                    uvc.is_flame_detected())  # fmt: skip
        self.assertGreater(readings[False][0], 0.05)
        self.assertTrue(readings[False][2])
        self.assertLess(readings[True][0], 1e-9)
        self.assertFalse(readings[True][2])
        # The same pane passes the 940 nm light of the infrared lamp.
        self.assertGreater(readings[True][1] / readings[False][1], 0.85)


if __name__ == "__main__":
    unittest.main()
