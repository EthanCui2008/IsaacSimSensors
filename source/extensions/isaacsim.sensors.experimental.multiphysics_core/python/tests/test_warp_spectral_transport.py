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

"""Standalone (no Kit) tests of the 10-band spectral and thermal transport kernels."""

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

UV_C, UV_A, VIS_B, VIS_G, VIS_R, NIR_850, NIR_940, SWIR, LWIR = (
    int(band)
    for band in (Band.UV_C, Band.UV_A, Band.VIS_B, Band.VIS_G, Band.VIS_R, Band.NIR_850, Band.NIR_940,
                 Band.SWIR_1550, Band.LWIR)
)  # fmt: skip
ALL_BANDS = np.ones(10, dtype=np.float32)


def band_power(**bands: float) -> np.ndarray:
    """Create a band power array from keyword arguments such as ``VIS_G=10.0``."""
    power = np.zeros(10, dtype=np.float32)
    for name, value in bands.items():
        power[int(Band[name])] = value
    return power


def measure_irradiance(
    cache: core.WarpSceneCache,
    position: list,
    normal: list,
    *,
    mask: np.ndarray = ALL_BANDS,
    half_fov_deg: float = 89.9,
    num_samples: int = 0,
) -> np.ndarray:
    """Measure the band irradiance on one flat detector."""
    cache.sync()
    device = cache.device
    light_mask = cache.compute_light_mask(mask)
    out = wp.zeros(1, dtype=core.vec10, device=device)
    core.launch_irradiance(
        cache,
        positions=wp.array([position], dtype=wp.vec3, device=device),
        normals=wp.array([normal], dtype=wp.vec3, device=device),
        cos_half_fov=wp.array([np.cos(np.radians(half_fov_deg))], dtype=wp.float32, device=device),
        sensor_masks=wp.array([mask], dtype=core.vec10, device=device),
        light_masks=wp.array([light_mask], dtype=core.vec10, device=device),
        out_irradiance=out,
        num_samples=num_samples,
    )
    return out.numpy()[0].astype(np.float64)


def measure_radiance(
    cache: core.WarpSceneCache,
    position: list,
    orientation: list = (1.0, 0.0, 0.0, 0.0),
    *,
    mask: np.ndarray = ALL_BANDS,
    max_transparent_depth: int = 2,
) -> np.ndarray:
    """Measure the band radiance arriving along the +X axis of a sensor pose."""
    cache.sync()
    device = cache.device
    signal = wp.zeros((1, 10), dtype=wp.float32, device=device)
    core.launch_spectral_camera(
        cache, position=position, orientation=orientation, horizontal_fov_deg=0.1, vertical_fov_deg=0.1,
        width=1, height=1, sensor_mask=mask, light_mask=cache.compute_light_mask(mask),
        response=wp.array(np.eye(10, dtype=np.float32), dtype=core.vec10, device=device), out_signal=signal,
        out_range=wp.zeros(1, dtype=wp.float32, device=device), out_object=wp.zeros(1, dtype=wp.int32, device=device),
        max_transparent_depth=max_transparent_depth,
    )  # fmt: skip
    return signal.numpy()[0].astype(np.float64)


class TestWarpSpectralTransport(TestBase):
    """Tests of the light models, shadows, transparency, fluorescence, and thermal emission."""

    async def test_point_light_inverse_square_law(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_light_raw(band_power(VIS_G=100.0), position=[0, 0, 0])
        for distance in (1.0, 2.0, 4.0):
            irradiance = measure_irradiance(cache, [distance, 0, 0], [-1, 0, 0])
            self.assertAlmostEqual(irradiance[VIS_G], 100.0 / (4.0 * np.pi * distance**2), delta=1e-4)
            self.assertEqual(irradiance[VIS_R], 0.0)

    async def test_detector_cosine_response_and_field_of_view(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_light_raw(band_power(VIS_G=100.0), position=[0, 0, 0])
        facing = measure_irradiance(cache, [2, 0, 0], [-1, 0, 0])[VIS_G]
        tilt = np.radians(60.0)
        tilted = measure_irradiance(cache, [2, 0, 0], [-np.cos(tilt), np.sin(tilt), 0])[VIS_G]
        self.assertAlmostEqual(tilted / facing, 0.5, delta=1e-3)
        # The light is outside of a 30 degree field of view when the detector is tilted by 60 degrees.
        outside = measure_irradiance(cache, [2, 0, 0], [-np.cos(tilt), np.sin(tilt), 0], half_fov_deg=30.0)[VIS_G]
        self.assertEqual(outside, 0.0)
        self.assertEqual(measure_irradiance(cache, [2, 0, 0], [1, 0, 0])[VIS_G], 0.0)

    async def test_spot_light_cone(self) -> None:
        cache = core.WarpSceneCache()
        cone = 30.0
        cache.add_light_raw(band_power(NIR_850=10.0), model="spot", position=[0, 0, 0], direction=[1, 0, 0],
                            cone_angle_deg=cone)  # fmt: skip
        solid_angle = 2.0 * np.pi * (1.0 - np.cos(np.radians(cone)))
        on_axis = measure_irradiance(cache, [2, 0, 0], [-1, 0, 0])[NIR_850]
        self.assertAlmostEqual(on_axis, 10.0 / solid_angle / 4.0, delta=1e-4)
        # A point 45 degrees off axis is outside of the 30 degree cone.
        self.assertEqual(measure_irradiance(cache, [2, 2, 0], [-1, -1, 0])[NIR_850], 0.0)
        self.assertEqual(measure_irradiance(cache, [-2, 0, 0], [1, 0, 0])[NIR_850], 0.0)

    async def test_area_and_distant_lights(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_light_raw(band_power(VIS_R=10.0), model="area", position=[0, 0, 0], direction=[1, 0, 0])
        # A Lambertian emitter has an on-axis radiant intensity of P / pi and emits nothing backwards.
        self.assertAlmostEqual(measure_irradiance(cache, [2, 0, 0], [-1, 0, 0])[VIS_R], 10.0 / np.pi / 4.0, delta=1e-4)
        self.assertEqual(measure_irradiance(cache, [-2, 0, 0], [1, 0, 0])[VIS_R], 0.0)
        cache = core.WarpSceneCache()
        cache.add_light_raw(core.SOLAR_AM15_BAND_IRRADIANCE, model="distant", direction=[0, 0, -1])
        up = measure_irradiance(cache, [0, 0, 0], [0, 0, 1])
        np.testing.assert_allclose(up, core.SOLAR_AM15_BAND_IRRADIANCE, rtol=1e-5)
        tilt = np.radians(60.0)
        tilted = measure_irradiance(cache, [50, -20, 3], [np.sin(tilt), 0, np.cos(tilt)])
        np.testing.assert_allclose(tilted, 0.5 * core.SOLAR_AM15_BAND_IRRADIANCE, rtol=1e-4)

    async def test_opaque_shadow(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_light_raw(band_power(VIS_G=100.0, LWIR=100.0), position=[0, 0, 0])
        cache.add_mesh_raw(*create_quad((1, 0, 0), (0, 1, 0), (0, 0, 1)), "concrete")
        np.testing.assert_array_equal(measure_irradiance(cache, [2, 0, 0], [-1, 0, 0]), np.zeros(10))
        # A detector beside the wall is not shadowed.
        self.assertGreater(measure_irradiance(cache, [2, 5, 0], [-1, 0, 0], half_fov_deg=89.9)[VIS_G], 0.0)

    async def test_glass_transmits_visible_and_blocks_uvc_and_lwir(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_light_raw(np.full(10, 100.0, dtype=np.float32), position=[0, 0, 0])
        open_air = measure_irradiance(cache, [2, 0, 0], [-1, 0, 0])
        cache.add_mesh_raw(*create_quad((1, 0, 0), (0, 1, 0), (0, 0, 1)), "clear_glass")
        behind_glass = measure_irradiance(cache, [2, 0, 0], [-1, 0, 0])
        transmittance = cache.registry.get("clear_glass").transmittance
        np.testing.assert_allclose(behind_glass / open_air, transmittance, atol=1e-5)
        self.assertEqual(behind_glass[UV_C], 0.0)
        self.assertEqual(behind_glass[LWIR], 0.0)
        self.assertGreater(behind_glass[VIS_G] / open_air[VIS_G], 0.85)
        self.assertGreater(behind_glass[NIR_940] / open_air[NIR_940], 0.85)
        # A second pane multiplies the transmittance once more.
        cache.add_mesh_raw(*create_quad((1.5, 0, 0), (0, 1, 0), (0, 0, 1)), "clear_glass")
        double = measure_irradiance(cache, [2, 0, 0], [-1, 0, 0])
        np.testing.assert_allclose(double / open_air, transmittance**2, atol=1e-5)

    async def test_diffuse_reflection(self) -> None:
        cache = core.WarpSceneCache()
        cache.set_ambient(temperature_k=0.0)
        panel = cache.registry.get_id("calibration_lambertian")
        cache.add_mesh_raw(*create_quad((2, 0, 0), (0, 1, 0), (0, 0, 1)), panel, temperature_k=0.0)
        cache.add_light_raw(band_power(VIS_G=100.0, NIR_850=50.0), position=[0, 0, 0])
        radiance = measure_radiance(cache, [0, 0, 0])
        # A Lambertian panel of reflectance 0.5 reflects L = R * E / pi.
        # The tolerance covers the small ray offset used to avoid self-intersection.
        self.assertAlmostEqual(radiance[VIS_G], 0.5 * 100.0 / (4.0 * np.pi * 4.0) / np.pi, delta=1e-4)
        self.assertAlmostEqual(radiance[NIR_850], 0.5 * 50.0 / (4.0 * np.pi * 4.0) / np.pi, delta=1e-4)
        self.assertEqual(radiance[VIS_R], 0.0)

    async def test_band_mask_removes_unobserved_bands(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_mesh_raw(*create_quad((2, 0, 0), (0, 1, 0), (0, 0, 1)), "calibration_lambertian")
        cache.add_light_raw(band_power(VIS_G=100.0, NIR_850=50.0), position=[0, 0, 0])
        full = measure_radiance(cache, [0, 0, 0])
        masked = measure_radiance(cache, [0, 0, 0], mask=core.compute_band_mask(Band.NIR_850))
        self.assertAlmostEqual(masked[NIR_850], full[NIR_850], places=6)
        self.assertEqual(masked[VIS_G], 0.0)
        self.assertEqual(masked[LWIR], 0.0)

    async def test_thermal_emission(self) -> None:
        cache = core.WarpSceneCache()
        cache.set_ambient(temperature_k=0.0)
        black = cache.registry.add_variant("none", reflectance=np.zeros(10), roughness=1.0)
        gray = cache.registry.add_variant("none", reflectance=np.full(10, 0.4), roughness=1.0)
        cache.add_mesh_raw(*create_quad((2, 0, 0), (0, 1, 0), (0, 0, 1)), black, temperature_k=400.0)
        cache.add_mesh_raw(*create_quad((2, 5, 0), (0, 1, 0), (0, 0, 1)), gray, temperature_k=400.0)
        blackbody = float(core.planck_lwir_radiance(400.0))
        self.assertAlmostEqual(measure_radiance(cache, [0, 0, 0])[LWIR], blackbody, delta=blackbody * 1e-3)
        self.assertAlmostEqual(measure_radiance(cache, [0, 5, 0])[LWIR], 0.6 * blackbody, delta=blackbody * 1e-3)
        # Rays that leave the scene see the ambient radiance.
        cache.set_ambient(temperature_k=280.0)
        sky = measure_radiance(cache, [0, 0, 0], [0, 0, 0, 1])[LWIR]
        self.assertAlmostEqual(sky, float(core.planck_lwir_radiance(280.0)), delta=1e-2)

    async def test_isothermal_enclosure_looks_like_a_blackbody(self) -> None:
        # Inside a closed cavity at uniform temperature every surface must look like a blackbody at that
        # temperature, whatever its emissivity or roughness (Kirchhoff's law).
        temperature = 350.0
        expected = float(core.planck_lwir_radiance(temperature))
        for material in ("aluminum", "concrete", "mirror", "skin"):
            cache = core.WarpSceneCache()
            cache.set_ambient(temperature_k=temperature)
            cache.add_mesh_raw(*create_box((4, 4, 4)), material, temperature_k=temperature)
            for orientation in ((1, 0, 0, 0), (0.9, 0.1, 0.3, 0.2)):
                radiance = measure_radiance(cache, [0.3, -0.2, 0.1], orientation)[LWIR]
                self.assertAlmostEqual(radiance / expected, 1.0, delta=5e-3, msg=material)

    async def test_polished_metal_mirrors_thermal_surroundings(self) -> None:
        cache = core.WarpSceneCache()
        ambient = 293.15
        cache.set_ambient(temperature_k=ambient)
        mirror = cache.registry.add_variant("aluminum", roughness=0.0)
        # A hot polished plate in front of the sensor and a cold blackbody plate behind the sensor.
        cache.add_mesh_raw(*create_quad((2, 0, 0), (0, 3, 0), (0, 0, 3)), mirror, temperature_k=400.0)
        black = cache.registry.add_variant("none", reflectance=np.zeros(10), roughness=1.0)
        cache.add_mesh_raw(*create_quad((-2, 0, 0), (0, 3, 0), (0, 0, 3)), black, temperature_k=250.0)
        emissivity = float(cache.registry.get(mirror).emissivity[LWIR])
        expected = emissivity * core.planck_lwir_radiance(400.0) + (1 - emissivity) * core.planck_lwir_radiance(250.0)
        radiance = measure_radiance(cache, [0, 0, 0])[LWIR]
        self.assertAlmostEqual(radiance, float(expected), delta=float(expected) * 5e-3)
        # The hot metal plate therefore looks far colder than it is.
        apparent = float(core.compute_temperature_from_lwir_radiance(radiance))
        self.assertLess(apparent, 280.0)

    async def test_transparent_surfaces_are_seen_through_per_band(self) -> None:
        cache = core.WarpSceneCache()
        cache.set_ambient(temperature_k=293.15)
        cache.add_mesh_raw(*create_quad((1, 0, 0), (0, 2, 0), (0, 0, 2)), "clear_glass")
        black = cache.registry.add_variant("none", reflectance=np.zeros(10), roughness=1.0)
        target = cache.registry.add_variant("calibration_lambertian", roughness=1.0)
        cache.add_mesh_raw(*create_quad((3, 0, 0), (0, 1, 0), (0, 0, 1)), target, temperature_k=500.0)
        cache.add_mesh_raw(*create_quad((-3, 0, 0), (0, 9, 0), (0, 0, 9)), black, temperature_k=293.15)
        cache.add_light_raw(band_power(VIS_G=100.0), position=[2, 0, 0.5])
        through = measure_radiance(cache, [0, 0, 0])
        beyond = measure_radiance(cache, [1.5, 0, 0])
        glass = cache.registry.get("clear_glass")
        # Visible light reflected by the target passes through the glass.
        self.assertGreater(beyond[VIS_G], 0.0)
        self.assertAlmostEqual(through[VIS_G] / beyond[VIS_G], float(glass.transmittance[VIS_G]), delta=0.02)
        # In the LWIR the glass is opaque: the camera sees the room-temperature glass, not the 500 K target.
        self.assertGreater(beyond[LWIR], 0.5 * float(core.planck_lwir_radiance(500.0)))
        self.assertAlmostEqual(through[LWIR], float(core.planck_lwir_radiance(293.15)), delta=0.5)
        # Without transparency stepping the camera stops at the glass in every band.
        stopped = measure_radiance(cache, [0, 0, 0], max_transparent_depth=0)
        self.assertLess(stopped[VIS_G], 0.1 * through[VIS_G])

    async def test_fluorescence(self) -> None:
        cache = core.WarpSceneCache()
        cache.set_ambient(temperature_k=0.0)
        fluorescent = cache.registry.add_variant(
            "none", reflectance=np.zeros(10), roughness=1.0, fluorescence_yield=0.5,
            fluorescence_src_band=UV_A, fluorescence_dst_band=VIS_G,
        )  # fmt: skip
        cache.add_mesh_raw(*create_quad((2, 0, 0), (0, 1, 0), (0, 0, 1)), fluorescent, temperature_k=0.0)
        green = core.compute_band_mask(Band.VIS_G)
        self.assertEqual(measure_radiance(cache, [0, 0, 0], mask=green)[VIS_G], 0.0)
        light = cache.add_light_raw(band_power(UV_A=100.0), position=[0, 0, 0])
        irradiance = 100.0 / (4.0 * np.pi * 4.0)
        # The sensor only observes green, yet the UV-A light must still be evaluated.
        self.assertAlmostEqual(measure_radiance(cache, [0, 0, 0], mask=green)[VIS_G], 0.5 * irradiance / np.pi,
                               delta=1e-4)  # fmt: skip
        # Red light does not excite the fluorescence.
        cache.set_light_power(light, band_power(VIS_R=100.0))
        self.assertEqual(measure_radiance(cache, [0, 0, 0], mask=green)[VIS_G], 0.0)

    async def test_scene_irradiance_integration(self) -> None:
        # A detector facing a large uniform blackbody wall receives E = pi * L * sin^2(half field of view).
        cache = core.WarpSceneCache()
        cache.set_ambient(temperature_k=0.0)
        black = cache.registry.add_variant("none", reflectance=np.zeros(10), roughness=1.0)
        cache.add_mesh_raw(*create_quad((1, 0, 0), (0, 50, 0), (0, 0, 50)), black, temperature_k=320.0)
        radiance = float(core.planck_lwir_radiance(320.0))
        for half_fov in (30.0, 60.0):
            irradiance = measure_irradiance(cache, [0, 0, 0], [1, 0, 0], half_fov_deg=half_fov, num_samples=64)[LWIR]
            expected = np.pi * radiance * np.sin(np.radians(half_fov)) ** 2
            self.assertAlmostEqual(irradiance / expected, 1.0, delta=0.01)

    async def test_contact_temperature_query(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_mesh_raw(*create_box((1, 1, 1), (2, 0, 0)), "steel", temperature_k=350.0)
        cache.add_mesh_raw(*create_box((1, 1, 1)), "steel", dynamic=True, position=[-2, 0, 0], temperature_k=310.0)
        cache.sync()
        device = cache.device
        positions = wp.array([[1.498, 0, 0], [-1.497, 0.2, 0], [0, 0, 0]], dtype=wp.vec3, device=device)
        reach = wp.array([0.005, 0.005, 0.005], dtype=wp.float32, device=device)
        temperature = wp.zeros(3, dtype=wp.float32, device=device)
        distance = wp.zeros(3, dtype=wp.float32, device=device)
        core.launch_contact_temperature(cache, positions=positions, max_distance=reach, out_temperature=temperature,
                                        out_distance=distance)  # fmt: skip
        np.testing.assert_allclose(temperature.numpy(), [350.0, 310.0, -1.0])
        np.testing.assert_allclose(distance.numpy(), [0.002, 0.003, -1.0], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
