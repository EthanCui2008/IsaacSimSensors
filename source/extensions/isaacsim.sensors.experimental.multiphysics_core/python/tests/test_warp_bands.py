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

"""Standalone (no Kit) tests of the spectral band definitions and Planck functions."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

try:
    from .common import TestBase, bootstrap_extensions, create_box, create_quad
except ImportError:
    from common import TestBase, bootstrap_extensions, create_box, create_quad

bootstrap_extensions("multiphysics_core")

import isaacsim.sensors.experimental.multiphysics_core as core  # noqa: E402
from isaacsim.sensors.experimental.multiphysics_core import Band  # noqa: E402

wp.config.quiet = True


class TestWarpBands(TestBase):
    """Tests of the 10-band representation and the band-integrated blackbody functions."""

    async def test_band_definitions(self) -> None:
        self.assertEqual(core.NUM_BANDS, 10)
        self.assertEqual(len(core.BAND_NAMES), 10)
        self.assertEqual(core.BAND_WAVELENGTHS_M.shape, (10, 2))
        self.assertTrue(np.all(core.BAND_WAVELENGTHS_M[:, 0] < core.BAND_WAVELENGTHS_M[:, 1]))
        self.assertEqual(int(Band.UV_C), 0)
        self.assertEqual(int(Band.LWIR), 9)

    async def test_compute_band_mask(self) -> None:
        np.testing.assert_array_equal(core.compute_band_mask(Band.LWIR), np.eye(10)[9])
        np.testing.assert_array_equal(core.compute_band_mask([0, 7]), np.eye(10)[0] + np.eye(10)[7])
        with self.assertRaises(ValueError):
            core.compute_band_mask(10)

    async def test_planck_matches_stefan_boltzmann(self) -> None:
        for temperature in (300.0, 1000.0, 5778.0):
            # Integrate in sub-intervals because the integrand spans many decades of wavelength.
            edges = np.geomspace(0.05e-6, 2000e-6, 200)
            radiance = sum(
                float(core.compute_planck_band_radiance(temperature, low, high))
                for low, high in zip(edges[:-1], edges[1:])
            )
            expected = core.STEFAN_BOLTZMANN * temperature**4
            self.assertAlmostEqual(np.pi * radiance / expected, 1.0, delta=0.01)

    async def test_planck_lwir_radiance_room_temperature(self) -> None:
        # About 37% of the emission of a 300 K blackbody falls in the 8-14 um band.
        radiance = float(core.planck_lwir_radiance(300.0))
        fraction = np.pi * radiance / (core.STEFAN_BOLTZMANN * 300.0**4)
        self.assertAlmostEqual(fraction, 0.375, delta=0.02)
        self.assertEqual(float(core.planck_lwir_radiance(0.0)), 0.0)

    async def test_planck_lwir_is_monotonic_and_invertible(self) -> None:
        temperatures = np.linspace(200.0, 1500.0, 200)
        radiance = core.planck_lwir_radiance(temperatures)
        self.assertTrue(np.all(np.diff(radiance) > 0.0))
        recovered = core.compute_temperature_from_lwir_radiance(radiance)
        np.testing.assert_allclose(recovered, temperatures, atol=0.02)

    async def test_planck_lut(self) -> None:
        lut = core.compute_planck_lut()
        self.assertEqual(lut.shape[1], 10)
        self.assertEqual(lut.dtype, np.float32)
        self.assertAlmostEqual(float(lut[300, 9]), float(core.planck_lwir_radiance(300.0)), delta=1e-3)
        # A room-temperature body emits essentially nothing at visible wavelengths.
        self.assertLess(float(lut[300, int(Band.VIS_G)]), 1e-20)

    async def test_blackbody_band_fractions(self) -> None:
        sun = core.compute_blackbody_band_fractions(5778.0)
        room = core.compute_blackbody_band_fractions(300.0)
        self.assertLess(float(sun.sum()), 1.0)
        self.assertGreater(float(sun[int(Band.VIS_G)]), float(sun[int(Band.LWIR)]))
        self.assertGreater(float(room[int(Band.LWIR)]), 0.3)
        power = core.compute_blackbody_band_power(1200.0, area_m2=0.01, emissivity=0.9)
        total = 0.9 * core.STEFAN_BOLTZMANN * 1200.0**4 * 0.01
        self.assertLess(float(power.sum()), total)
        self.assertGreater(float(power[int(Band.SWIR_1550)]), float(power[int(Band.VIS_R)]))

    async def test_solar_spectrum(self) -> None:
        solar = core.SOLAR_AM15_BAND_IRRADIANCE
        self.assertEqual(float(solar[int(Band.UV_C)]), 0.0)
        self.assertGreater(float(solar[int(Band.VIS_G)]), float(solar[int(Band.NIR_940)]))


if __name__ == "__main__":
    unittest.main()
