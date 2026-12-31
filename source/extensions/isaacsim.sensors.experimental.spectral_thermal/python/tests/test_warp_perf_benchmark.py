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

"""Phase 1 performance benchmark of a multi-sensor rig (standalone, no Kit).

A 160 x 120 thermal camera, a 32 x 24 thermopile array, 4 photodiodes, and 4 multi-band lights run on a static
scene of about 50,000 triangles plus two moving bodies. The budget of 1.0 ms per step is enforced on CUDA devices.
On the CPU device the test only checks that the rig runs and reports the timing.
"""

from __future__ import annotations

import os
import time
import unittest

import numpy as np
import warp as wp

try:
    from .common import TestBase, bootstrap_extensions, create_box, create_terrain
except ImportError:
    from common import TestBase, bootstrap_extensions, create_box, create_terrain

bootstrap_extensions("multiphysics_core", "spectral_thermal")

import isaacsim.sensors.experimental.multiphysics_core as core  # noqa: E402
import isaacsim.sensors.experimental.spectral_thermal as st  # noqa: E402
from isaacsim.sensors.experimental.multiphysics_core import Band  # noqa: E402

wp.config.quiet = True

BUDGET_MS = float(os.environ.get("ISAACSIM_MULTISENSOR_BUDGET_MS", "1.0"))
WARMUP_STEPS = 5
TIMED_STEPS = 50


class TestWarpPerfBenchmark(TestBase):
    """Performance benchmark of the Phase 1 sensor rig."""

    async def test_multi_sensor_rig_step_time(self) -> None:
        cache = core.WarpSceneCache()
        vertices, indices = create_terrain(resolution=158, size=40.0, height=0.3)
        cache.add_mesh_raw(vertices, indices, "dirt", name="terrain")
        cache.add_mesh_raw(*create_box((4.0, 0.3, 3.0), (6.0, 0.0, 1.5)), "concrete", name="wall")
        cache.add_mesh_raw(*create_box((1.5, 1.5, 0.01), (4.0, 3.0, 1.5)), "clear_glass", name="window")
        self.assertGreaterEqual(cache.num_triangles, 49900)
        movers = [
            cache.add_mesh_raw(*create_box((0.5, 0.4, 1.7)), "skin", dynamic=True, position=[4.0, y, 1.2], name=name)
            for y, name in ((-2.0, "person_a"), (2.0, "person_b"))
        ]
        st.add_light_to_cache(cache, st.create_solar_spec(), direction=[0.3, 0.2, -1.0], name="sun")
        st.add_light_to_cache(cache, st.create_nir_illuminator_spec(940, 5.0), position=[0, 0, 2],
                              direction=[1, 0, -0.2], name="illuminator")  # fmt: skip
        st.add_light_to_cache(cache, st.create_uvc_lamp_spec(10.0), position=[5.0, -3.0, 1.0], name="uvc_lamp")
        st.add_light_to_cache(cache, st.create_ir_beacon_spec(beacon_id=7), position=[5.0, 3.0, 1.0],
                              direction=[-1, 0, 0], name="beacon")  # fmt: skip
        self.assertEqual(cache.num_lights, 4)

        lepton = st.ThermalCamera.flir_lepton(update_rate_hz=0.0)
        thermopile = st.ThermalCamera.mlx90640(update_rate_hz=0.0)
        photodiodes = [
            st.UVSensor.uvtron(),
            st.SpectralColorSensor(),
            st.IRBeaconReceiver(),
            st.SpectralPhotodiode(bands=Band.NIR_940),
        ]
        sensors = [lepton, thermopile, *photodiodes]
        for sensor in sensors:
            sensor.set_pose([0.0, 0.0, 1.5], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual((lepton.width, lepton.height, thermopile.width, thermopile.height), (160, 120, 32, 24))

        device = cache.device
        step_dt = 1.0 / 60.0
        timings = []
        for step in range(WARMUP_STEPS + TIMED_STEPS):
            wp.synchronize_device(device)
            start = time.perf_counter()
            # One full sensor step: batched dynamic pose update, one scene sync, then every sensor kernel.
            for index, mover in enumerate(movers):
                cache.set_object_pose(mover, [4.0 + 0.01 * step, -2.0 + 4.0 * index, 1.2], [1.0, 0.0, 0.0, 0.0])
            cache.sync()
            for sensor in sensors:
                sensor.step(cache, step_dt)
            wp.synchronize_device(device)
            if step >= WARMUP_STEPS:
                timings.append((time.perf_counter() - start) * 1.0e3)

        mean_ms = float(np.mean(timings))
        median_ms = float(np.median(timings))
        print(
            f"\nMulti-sensor rig on '{device}': {cache.num_triangles} triangles, {cache.num_lights} lights, "
            f"{len(sensors)} sensors: mean {mean_ms:.3f} ms, median {median_ms:.3f} ms, "
            f"min {min(timings):.3f} ms per step (budget {BUDGET_MS:.2f} ms on CUDA)"
        )

        # The outputs are valid: people are warmer than the terrain, and the beacon is decoded.
        temperature = lepton.get_temperature()
        self.assertTrue(np.all(np.isfinite(temperature)))
        self.assertGreater(float(temperature.max()), 300.0)
        self.assertEqual(thermopile.get_temperature().shape, (24, 32))
        self.assertTrue(photodiodes[2].is_detected())
        self.assertEqual(photodiodes[2].get_beacon_id(), 7)
        # The horizontal light sensor does not face the sun: it reads the sunlight reflected by the terrain.
        self.assertGreater(photodiodes[1].get_lux(), 1.0e3)

        if device.is_cuda:
            self.assertLess(median_ms, BUDGET_MS)
        else:
            print("No CUDA device: the 1.0 ms GPU budget is not enforced on the CPU device")


if __name__ == "__main__":
    unittest.main()
