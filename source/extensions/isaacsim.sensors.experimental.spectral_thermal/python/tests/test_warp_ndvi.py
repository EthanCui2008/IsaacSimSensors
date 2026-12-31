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

"""Phase 1 acceptance test: NDVI of live and dead vegetation under sunlight (standalone, no Kit)."""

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


class TestWarpNdvi(TestBase):
    """Acceptance test of the multispectral camera over vegetation."""

    def setUp(self) -> None:
        self.cache = core.WarpSceneCache()
        self.cache.add_mesh_raw(*create_quad((0, 2, 0), (4, 0, 0), (0, 2, 0)), "leaf_grass", name="live")
        self.cache.add_mesh_raw(*create_quad((0, -2, 0), (4, 0, 0), (0, 2, 0)), "dead_leaf_grass", name="dead")
        # Sun 30 degrees from the zenith.
        sun_direction = [np.sin(np.radians(30.0)), 0.0, -np.cos(np.radians(30.0))]
        st.add_light_to_cache(self.cache, st.create_solar_spec(), direction=sun_direction, name="sun")
        self.cache.sync()
        self.camera = st.MultispectralCamera(width=32, height=24)
        self.camera.look_at([0.0, 0.0, 10.0], [0.0, 0.0, 0.0])
        self.camera.step(self.cache, 1.0 / 60.0)

    async def test_ndvi_separates_live_from_dead_vegetation(self) -> None:
        # Calibrate with a downwelling light sensor, as a MicaSense DLS does.
        downwelling = st.SpectralPhotodiode(half_fov_deg=89.9, num_samples=0)
        downwelling.look_at([0.0, 0.0, 10.0], [0.0, 0.0, 20.0])
        downwelling.step(self.cache, 1.0 / 60.0)
        irradiance = downwelling.get_irradiance()
        np.testing.assert_allclose(irradiance, core.SOLAR_AM15_BAND_IRRADIANCE * np.cos(np.radians(30.0)), rtol=1e-4)

        ndvi = self.camera.compute_ndvi(irradiance)
        objects = self.camera.get_object_ids()
        live = ndvi[objects == 0]
        dead = ndvi[objects == 1]
        self.assertGreater(live.size, 100)
        self.assertGreater(dead.size, 100)
        self.assertGreater(float(live.min()), 0.5)
        self.assertLess(float(np.abs(dead).max()), 0.2)
        # The calibrated reflectance factor matches the material reflectance (the surface is not perfectly
        # Lambertian, so the reflectance factor depends slightly on the sun and view directions).
        reflectance = self.camera.compute_reflectance(irradiance)
        leaf = self.cache.registry.get("leaf_grass").reflectance
        expected = [float(leaf[int(band)]) for band in st.MultispectralCamera.BANDS]
        np.testing.assert_allclose(reflectance[objects == 0].mean(axis=0), expected, rtol=0.1)

    async def test_uncalibrated_ndvi_is_still_positive_for_live_vegetation(self) -> None:
        ndvi = self.camera.compute_ndvi()
        objects = self.camera.get_object_ids()
        self.assertGreater(float(ndvi[objects == 0].mean()), 0.5)
        self.assertLess(float(ndvi[objects == 1].mean()), float(ndvi[objects == 0].mean()) - 0.4)

    async def test_sunlight_readings(self) -> None:
        sensor = st.SpectralColorSensor(noise_fraction=0.0)
        sun_facing = np.array([-np.sin(np.radians(30.0)), 0.0, np.cos(np.radians(30.0))])
        sensor.look_at([0.0, 0.0, 10.0], np.array([0.0, 0.0, 10.0]) + sun_facing)
        sensor.step(self.cache, 1.0 / 60.0)
        # Full sun is about 100 klx and 2000 umol / m^2 / s.
        self.assertAlmostEqual(sensor.get_lux() / 1.0e5, 1.0, delta=0.15)
        self.assertAlmostEqual(sensor.get_par() / 2000.0, 1.0, delta=0.15)
        channels = sensor.get_channels()
        self.assertEqual(list(channels), list(st.SpectralColorSensor.CHANNEL_NAMES))
        self.assertGreater(channels["f5_555"], channels["f1_415"])
        uv = st.UVSensor.guva_s12sd(noise_fraction=0.0)
        uv.look_at([0.0, 0.0, 10.0], np.array([0.0, 0.0, 10.0]) + sun_facing)
        uv.step(self.cache, 1.0 / 60.0)
        self.assertAlmostEqual(uv.get_uv_index(), 10.0, delta=0.5)
        self.assertAlmostEqual(uv.get_voltage(), 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
