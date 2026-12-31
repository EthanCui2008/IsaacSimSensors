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

"""Phase 1 acceptance test: UV-A excited fluorescence (standalone, no Kit)."""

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

GREEN = int(Band.VIS_G)
# Upper bound of the thermal emission of room-temperature surfaces in the visible bands (W / m^2 / sr).
DARK = 1e-20


class TestWarpFluorescence(TestBase):
    """Acceptance test of the fluorescence coupling between the UV-A and visible green bands."""

    def build(self, lamp_on: bool) -> tuple[core.WarpSceneCache, st.SpectralCamera]:
        """Build a dark scene with a fluorescent patch and a plain patch, optionally lit by a blacklight."""
        cache = core.WarpSceneCache()
        fluorescent = cache.registry.add_variant(
            "paper", fluorescence_yield=0.6, fluorescence_src_band=int(Band.UV_A), fluorescence_dst_band=GREEN
        )
        cache.add_mesh_raw(*create_quad((0, 1, 0), (1, 0, 0), (0, 1, 0)), fluorescent, name="fluorescent")
        cache.add_mesh_raw(*create_quad((0, -1, 0), (1, 0, 0), (0, 1, 0)), "paper", name="plain")
        if lamp_on:
            st.add_light_to_cache(cache, st.create_uva_blacklight_spec(power_w=5.0), position=[0, 0, 2], name="lamp")
        cache.sync()
        response = np.zeros((1, 10), dtype=np.float32)
        response[0, GREEN] = 1.0
        camera = st.SpectralCamera(width=32, height=32, horizontal_fov_deg=50.0, response=response)
        camera.look_at([0.0, 0.0, 4.0], [0.0, 0.0, 0.0])
        camera.step(cache, 1.0 / 60.0)
        return cache, camera

    async def test_fluorescent_surface_glows_green_under_blacklight(self) -> None:
        _, camera = self.build(lamp_on=True)
        green = camera.get_signal()[..., 0]
        objects = camera.get_object_ids()
        self.assertGreater(float(green[objects == 0].min()), 1e-3)
        # The plain paper reflects the blacklight but emits no green: the lamp has no green output.
        # (Only the negligible thermal emission of a room-temperature surface at visible wavelengths remains.)
        self.assertLess(float(green[objects == 1].max()), DARK)
        # The camera observes green only, yet lights are evaluated in the UV-A excitation band too.
        self.assertEqual(camera.sensor_mask[GREEN], 1.0)
        self.assertEqual(camera.sensor_mask[int(Band.UV_A)], 0.0)

    async def test_no_visible_emission_in_the_dark(self) -> None:
        _, camera = self.build(lamp_on=False)
        self.assertLess(float(camera.get_signal().max()), DARK)

    async def test_fluorescence_follows_the_excitation_irradiance(self) -> None:
        cache, camera = self.build(lamp_on=True)
        before = camera.get_signal()[..., 0].copy()
        cache.set_light_power(0, st.create_uva_blacklight_spec(power_w=10.0).band_power)
        cache.sync()
        camera.step(cache, 1.0 / 60.0)
        after = camera.get_signal()[..., 0]
        lit = before > 1e-6
        self.assertGreater(int(lit.sum()), 50)
        np.testing.assert_allclose(after[lit] / before[lit], 2.0, rtol=1e-4)
        # A visible-only lamp does not excite the fluorescence.
        red = np.zeros(10, dtype=np.float32)
        red[int(Band.VIS_R)] = 10.0
        cache.set_light_power(0, red)
        cache.sync()
        camera.step(cache, 1.0 / 60.0)
        self.assertLess(float(camera.get_signal().max()), DARK)


if __name__ == "__main__":
    unittest.main()
