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

"""Standalone (no Kit) tests of the individual sensor models, light presets, and heat transfer solvers."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

try:
    from .common import TestBase, bootstrap_extensions, create_box, create_quad
except ImportError:
    from common import TestBase, bootstrap_extensions, create_box, create_quad

bootstrap_extensions("multiphysics_core", "spectral_thermal")

import isaacsim.sensors.experimental.multiphysics_core as core  # noqa: E402
import isaacsim.sensors.experimental.spectral_thermal as st  # noqa: E402
from isaacsim.sensors.experimental.multiphysics_core import Band  # noqa: E402

try:
    from pxr import Usd, UsdGeom, UsdLux

    HAS_USD = True
except ImportError:
    HAS_USD = False

wp.config.quiet = True

DT = 1.0 / 60.0
IDENTITY = [1.0, 0.0, 0.0, 0.0]


def create_wall_scene(material: str | int = "concrete", temperature_k: float = 300.0, distance: float = 2.0,
                      ambient_k: float | None = None) -> core.WarpSceneCache:  # fmt: skip
    """Create a scene with one large wall facing the origin at the given distance along +X."""
    cache = core.WarpSceneCache()
    if ambient_k is not None:
        cache.set_ambient(temperature_k=ambient_k)
    cache.add_mesh_raw(*create_quad((distance, 0, 0), (0, 50, 0), (0, 0, 50)), material, temperature_k=temperature_k)
    cache.sync()
    return cache


def create_black_material(cache_or_registry: core.WarpSceneCache | core.MaterialRegistry) -> int:
    """Register a perfectly black, diffuse material."""
    registry = getattr(cache_or_registry, "registry", cache_or_registry)
    return registry.add_variant("none", reflectance=np.zeros(10), roughness=1.0)


class TestWarpThermalCamera(TestBase):
    """Tests of the radiometric thermal camera."""

    async def test_presets(self) -> None:
        for factory, shape in (
            (st.ThermalCamera.flir_lepton, (120, 160)),
            (st.ThermalCamera.flir_boson, (512, 640)),
            (st.ThermalCamera.mlx90640, (24, 32)),
            (st.ThermalCamera.amg8833, (8, 8)),
            (st.ThermalCamera.mlx90614, (6, 6)),
        ):
            camera = factory()
            self.assertEqual((camera.height, camera.width), shape)
            self.assertEqual(camera.channel_names, ["lwir"])
            np.testing.assert_array_equal(camera.sensor_mask, core.compute_band_mask(Band.LWIR))
        self.assertEqual(st.ThermalCamera.flir_lepton(netd_k=0.2).netd_k, 0.2)
        with self.assertRaises(RuntimeError):
            st.ThermalCamera().get_temperature()

    async def test_blackbody_temperature_and_netd(self) -> None:
        registry = core.MaterialRegistry()
        cache = core.WarpSceneCache(registry=registry)
        cache.add_mesh_raw(*create_quad((2, 0, 0), (0, 50, 0), (0, 0, 50)), create_black_material(registry),
                           temperature_k=310.0)  # fmt: skip
        cache.sync()
        ideal = st.ThermalCamera(width=64, height=48, netd_k=0.0)
        ideal.step(cache, DT)
        np.testing.assert_allclose(ideal.get_temperature(), 310.0, atol=0.02)
        noisy = st.ThermalCamera(width=64, height=48, netd_k=0.05)
        noisy.step(cache, DT)
        first = noisy.get_temperature()
        self.assertAlmostEqual(float(first.mean()), 310.0, delta=0.01)
        self.assertAlmostEqual(float(first.std()), 0.05, delta=0.01)
        noisy.step(cache, DT)
        self.assertGreater(float(np.abs(noisy.get_temperature() - first).mean()), 0.01)
        # Fixed-pattern noise is identical from frame to frame.
        fixed = st.ThermalCamera(width=64, height=48, netd_k=0.0, fpn_k=0.3)
        fixed.step(cache, DT)
        pattern = fixed.get_temperature()
        fixed.step(cache, DT)
        np.testing.assert_array_equal(fixed.get_temperature(), pattern)
        self.assertAlmostEqual(float(pattern.std()), 0.3, delta=0.03)

    async def test_emissivity_correction(self) -> None:
        registry = core.MaterialRegistry()
        gray = registry.add_variant("none", reflectance=np.full(10, 0.4), roughness=1.0)
        cache = core.WarpSceneCache(registry=registry)
        cache.add_mesh_raw(*create_quad((2, 0, 0), (0, 50, 0), (0, 0, 50)), gray, temperature_k=350.0)
        cache.sync()
        uncorrected = st.ThermalCamera(width=8, height=8, netd_k=0.0)
        uncorrected.step(cache, DT)
        # An emissivity 0.6 surface in a room-temperature environment looks colder than it is.
        self.assertLess(float(uncorrected.get_temperature().mean()), 335.0)
        corrected = st.ThermalCamera(width=8, height=8, netd_k=0.0, emissivity_setting=0.6,
                                     reflected_temperature_k=core.AMBIENT_TEMPERATURE_K)  # fmt: skip
        corrected.step(cache, DT)
        np.testing.assert_allclose(corrected.get_temperature(), 350.0, atol=0.1)

    async def test_range_clamp_quantization_and_spot(self) -> None:
        cache = create_wall_scene(temperature_k=600.0)
        grid_eye = st.ThermalCamera.amg8833(netd_k=0.0, fpn_k=0.0)
        grid_eye.step(cache, DT)
        # The reading saturates at the 80 degC limit of the sensor (then snaps to its 0.25 K resolution).
        np.testing.assert_allclose(grid_eye.get_temperature(), 353.15, atol=0.13)
        cache = create_wall_scene(temperature_k=310.3)
        grid_eye = st.ThermalCamera.amg8833(netd_k=0.0, fpn_k=0.0)
        grid_eye.step(cache, DT)
        steps = grid_eye.get_temperature() / 0.25
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-3)
        spot = st.ThermalCamera.mlx90614(netd_k=0.0)
        spot.step(cache, DT)
        # Concrete has an emissivity of 0.94: the spot reading is slightly below the true temperature.
        self.assertAlmostEqual(spot.get_spot_temperature(), 310.3, delta=1.5)

    async def test_update_rate(self) -> None:
        cache = create_wall_scene()
        camera = st.ThermalCamera(width=4, height=4, update_rate_hz=10.0)
        produced = [camera.step(cache, DT) for _ in range(60)]
        self.assertTrue(produced[0])
        self.assertFalse(produced[1])
        self.assertEqual(camera.frame, 10)
        self.assertAlmostEqual(camera.time, 1.0, places=6)
        camera.reset()
        self.assertEqual((camera.frame, camera.time), (0, 0.0))

    async def test_flat_field_correction_freezes_the_image(self) -> None:
        cache = create_wall_scene(temperature_k=300.0)
        camera = st.ThermalCamera(width=4, height=4, netd_k=0.0, fpn_drift_k=0.5, ffc_interval_s=1.0, ffc_duration_s=0.35)
        steps = 0
        while not camera.is_ffc_active and steps < 30:
            camera.step(cache, 0.1)
            steps += 1
        self.assertTrue(camera.is_ffc_active)
        self.assertAlmostEqual(steps * 0.1, 1.0, delta=0.15)
        frozen = camera.get_temperature()
        # The fixed-pattern noise drifted before the correction.
        self.assertGreater(float(frozen.std()), 0.1)
        cache.set_object_temperature(0, 330.0)
        cache.sync()
        camera.step(cache, 0.1)
        self.assertTrue(camera.is_ffc_active)
        np.testing.assert_array_equal(camera.get_temperature(), frozen)
        for _ in range(6):
            camera.step(cache, 0.1)
        self.assertFalse(camera.is_ffc_active)
        # After the correction the image is live again and the drift has been removed.
        self.assertGreater(float(camera.get_temperature().mean()), 320.0)
        self.assertLess(float(camera.get_temperature().std()), float(frozen.std()))


class TestWarpSpectralCameras(TestBase):
    """Tests of the NIR, SWIR, and generic spectral cameras."""

    async def test_nir_camera_ir_cut_filter(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_mesh_raw(*create_quad((2, 0, 0), (0, 5, 0), (0, 0, 5)), "paper")
        st.add_light_to_cache(cache, st.create_nir_illuminator_spec(940, 5.0, cone_angle_deg=40.0),
                              position=[0, 0, 0.2], direction=[1, 0, 0])  # fmt: skip
        cache.sync()
        camera = st.NIRCamera(width=8, height=8, ir_cut_enabled=False)
        camera.step(cache, DT)
        night_vision = camera.get_image()
        # The central pixels look into the cone of the illuminator.
        self.assertGreater(float(night_vision[3:5, 3:5].min()), 1e-3)
        # Engaging the IR-cut filter makes the covert 940 nm illumination invisible.
        camera.set_ir_cut(True)
        self.assertTrue(camera.ir_cut_enabled)
        camera.step(cache, DT)
        self.assertLess(float(camera.get_image().max()), 1e-12)
        camera.set_ir_cut(False)
        camera.step(cache, DT)
        np.testing.assert_allclose(camera.get_image(), night_vision, rtol=1e-6)

    async def test_swir_camera_sees_water_as_dark(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_mesh_raw(*create_quad((2, 2, 0), (0, 2, 0), (0, 0, 5)), "concrete", name="dry")
        cache.add_mesh_raw(*create_quad((2, -2, 0), (0, 2, 0), (0, 0, 5)), "water", name="wet")
        st.add_light_to_cache(cache, st.create_swir_illuminator_spec(5.0, cone_angle_deg=60.0), position=[0, 0, 0.2],
                              direction=[1, 0, 0])  # fmt: skip
        cache.sync()
        camera = st.SWIRCamera(width=32, height=8, horizontal_fov_deg=60.0)
        camera.step(cache, DT)
        image, objects = camera.get_image(), camera.get_object_ids()
        dry = float(image[objects == 0].mean())
        wet = float(image[(objects == 1)].mean())
        self.assertGreater(dry, 5.0 * wet)
        np.testing.assert_array_equal(camera.sensor_mask, core.compute_band_mask(Band.SWIR_1550))
        self.assertEqual(st.SWIRCamera(swir_only=False).sensor_mask.sum(), 7.0)

    async def test_spectral_camera_noise_and_response(self) -> None:
        cache = create_wall_scene("calibration_lambertian")
        st.add_light_to_cache(cache, st.MultiBandLightSpec(band_power=np.full(10, 50.0)), position=[0, 0, 0])
        cache.sync()
        camera = st.SpectralCamera(width=32, height=32, horizontal_fov_deg=10.0)
        camera.step(cache, DT)
        clean = camera.get_signal()
        self.assertEqual(clean.shape, (32, 32, 10))
        self.assertEqual(camera.get_range().shape, (32, 32))
        self.assertAlmostEqual(float(camera.get_range()[16, 16]), 2.0, delta=0.01)
        noisy = st.SpectralCamera(width=32, height=32, horizontal_fov_deg=10.0, read_noise=0.01)
        noisy.step(cache, DT)
        difference = noisy.get_signal()[..., int(Band.VIS_G)] - clean[..., int(Band.VIS_G)]
        self.assertAlmostEqual(float(difference.std()), 0.01, delta=0.003)
        with self.assertRaises(ValueError):
            st.SpectralCamera(width=4, height=4, horizontal_fov_deg=10.0, response=np.ones((2, 3)))

    async def test_look_at(self) -> None:
        sensor = st.SpectralCamera(width=2, height=2, horizontal_fov_deg=10.0)
        sensor.look_at([1.0, 2.0, 3.0], [1.0, 2.0, 0.0])
        np.testing.assert_allclose(sensor.forward, [0.0, 0.0, -1.0], atol=1e-9)
        sensor.look_at([0.0, 0.0, 0.0], [1.0, 1.0, 0.0])
        np.testing.assert_allclose(sensor.forward, [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-9)
        up = core.rotate_vectors(sensor.orientation, np.array([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-9)


class TestWarpPhotodiodes(TestBase):
    """Tests of the UV sensors and the IR beacon receiver."""

    async def test_uvtron_flame_detection(self) -> None:
        cache = core.WarpSceneCache()
        cache.sync()
        detector = st.UVSensor.uvtron()
        detector.step(cache, 0.1)
        self.assertFalse(detector.is_flame_detected())
        st.add_light_to_cache(cache, st.create_uvc_lamp_spec(0.5), position=[3, 0, 0])
        cache.sync()
        detector.step(cache, 0.1)
        self.assertTrue(detector.is_flame_detected())
        self.assertGreater(detector.get_pulse_count(), 5)
        # Sunlight contains no UV-C: a solar-blind detector ignores it.
        cache = core.WarpSceneCache()
        st.add_light_to_cache(cache, st.create_solar_spec(), direction=[-1, 0, 0])
        cache.sync()
        detector = st.UVSensor.uvtron()
        detector.step(cache, 0.1)
        self.assertFalse(detector.is_flame_detected())

    def create_beacon_scene(self, **spec: float) -> core.WarpSceneCache:
        """Create a scene with one beacon 3 m in front of the origin, aimed at it."""
        cache = core.WarpSceneCache()
        st.add_light_to_cache(cache, st.create_ir_beacon_spec(**{"beacon_id": 42, **spec}), position=[3, 0, 0],
                              direction=[-1, 0, 0])  # fmt: skip
        return cache

    async def test_beacon_receiver_decodes_matching_carrier(self) -> None:
        cache = self.create_beacon_scene()
        cache.sync()
        receiver = st.IRBeaconReceiver()
        receiver.step(cache, DT)
        self.assertTrue(receiver.is_detected())
        self.assertEqual(receiver.get_beacon_id(), 42)
        self.assertGreater(receiver.get_beacon_irradiance(), receiver.threshold_w_m2)
        # A receiver tuned to another carrier frequency ignores the beacon.
        other = st.IRBeaconReceiver(carrier_hz=56000.0)
        other.step(cache, DT)
        self.assertFalse(other.is_detected())
        self.assertEqual(other.get_beacon_id(), -1)
        # A receiver looking away does not see the beacon.
        away = st.IRBeaconReceiver()
        away.set_pose([0, 0, 0], [0.0, 0.0, 0.0, 1.0])
        away.step(cache, DT)
        self.assertFalse(away.is_detected())

    async def test_beacon_receiver_occlusion_range_and_sunlight(self) -> None:
        cache = self.create_beacon_scene()
        cache.add_mesh_raw(*create_quad((1.5, 0, 0), (0, 1, 0), (0, 0, 1)), "clear_glass")
        cache.sync()
        receiver = st.IRBeaconReceiver()
        receiver.step(cache, DT)
        self.assertTrue(receiver.is_detected())
        cache.add_mesh_raw(*create_quad((2.0, 0, 0), (0, 1, 0), (0, 0, 1)), "cardboard")
        cache.sync()
        receiver.step(cache, DT)
        self.assertFalse(receiver.is_detected())
        # A weak beacon is detected in the dark but is drowned by direct sunlight on the receiver.
        cache = self.create_beacon_scene(power_w=0.02)
        cache.sync()
        receiver = st.IRBeaconReceiver()
        receiver.step(cache, DT)
        self.assertTrue(receiver.is_detected())
        st.add_light_to_cache(cache, st.create_solar_spec(), direction=[-1, 0, 0])
        cache.sync()
        receiver.step(cache, DT)
        self.assertFalse(receiver.is_detected())

    async def test_beacon_receiver_picks_the_strongest_beacon(self) -> None:
        cache = self.create_beacon_scene()
        st.add_light_to_cache(cache, st.create_ir_beacon_spec(beacon_id=7), position=[1, 0.2, 0], direction=[-1, 0, 0])
        cache.sync()
        receiver = st.IRBeaconReceiver()
        receiver.step(cache, DT)
        self.assertEqual(receiver.get_beacon_id(), 7)


class TestWarpThermistor(TestBase):
    """Tests of the point temperature probe."""

    async def test_air_temperature(self) -> None:
        cache = create_wall_scene(temperature_k=350.0)
        probe = st.ThermistorSensor(noise_k=0.0, ambient_temperature_k=295.0)
        probe.step(cache, DT)
        self.assertAlmostEqual(probe.get_temperature(), 295.0, places=3)
        self.assertFalse(probe.is_in_contact())

    async def test_contact_and_thermal_lag(self) -> None:
        cache = create_wall_scene(temperature_k=350.0, distance=2.0)
        probe = st.ThermistorSensor(time_constant_s=2.0, contact_coupling=1.0, noise_k=0.0)
        probe.set_pose([1.998, 0.0, 0.0])
        for _ in range(200):
            probe.step(cache, 0.01)
        self.assertTrue(probe.is_in_contact())
        ambient = core.AMBIENT_TEMPERATURE_K
        expected = ambient + (350.0 - ambient) * (1.0 - np.exp(-1.0))
        self.assertAlmostEqual(probe.get_temperature(), expected, delta=0.2)
        for _ in range(2000):
            probe.step(cache, 0.01)
        self.assertAlmostEqual(probe.get_temperature(), 350.0, delta=0.05)
        # Lifting the probe off the surface makes it relax back to the air temperature.
        probe.set_pose([1.5, 0.0, 0.0])
        for _ in range(2000):
            probe.step(cache, 0.01)
        self.assertFalse(probe.is_in_contact())
        self.assertAlmostEqual(probe.get_temperature(), ambient, delta=0.05)
        probe.reset()
        probe.step(cache, 0.01)
        self.assertAlmostEqual(probe.get_temperature(), ambient, delta=0.01)

    async def test_presets_noise_and_quantization(self) -> None:
        cache = create_wall_scene()
        digital = st.ThermistorSensor.ds18b20(update_rate_hz=0.0)
        readings = []
        for _ in range(200):
            digital.step(cache, DT)
            readings.append(digital.get_temperature())
        steps = np.array(readings) / 0.0625
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-2)
        thermocouple = st.ThermistorSensor.k_type()
        readings = []
        for _ in range(300):
            thermocouple.step(cache, DT)
            readings.append(thermocouple.get_temperature())
        self.assertAlmostEqual(float(np.std(readings)), 0.5, delta=0.15)
        self.assertLess(st.ThermistorSensor.pt100().noise_k, thermocouple.noise_k)


class TestWarpThermalDynamics(TestBase):
    """Tests of the lumped thermal network and of the diffusion grid."""

    async def test_newton_cooling(self) -> None:
        solver = st.LumpedThermalSolver(ambient_temperature_k=293.15)
        node = solver.add_node(-1, heat_capacity_j_per_k=500.0, convection_w_per_k=5.0, temperature_k=373.15)
        for _ in range(1000):
            solver.step(None, 0.1)
        # After one time constant (C / hA = 100 s) the excess temperature has decayed by 1 / e.
        expected = 293.15 + 80.0 * np.exp(-1.0)
        self.assertAlmostEqual(float(solver.temperatures[node]), expected, delta=0.05)

    async def test_heat_generation_steady_state_and_cache_update(self) -> None:
        cache = core.WarpSceneCache()
        motor = cache.add_mesh_raw(*create_box((0.1, 0.1, 0.1)), "steel")
        solver = st.LumpedThermalSolver(ambient_temperature_k=293.15)
        node = solver.add_node(motor, heat_capacity_j_per_k=100.0, convection_w_per_k=2.0, heat_generation_w=50.0)
        # The implicit solver is stable for steps much longer than the time constant (50 s).
        for _ in range(50):
            solver.step(cache, 100.0)
        self.assertAlmostEqual(float(solver.temperatures[node]), 293.15 + 25.0, delta=0.01)
        self.assertAlmostEqual(float(cache.object_temperatures[motor]), 318.15, delta=0.01)
        solver.set_heat_generation(node, 0.0)
        for _ in range(50):
            solver.step(cache, 100.0)
        self.assertAlmostEqual(float(cache.object_temperatures[motor]), 293.15, delta=0.01)

    async def test_radiative_cooling_and_material_node(self) -> None:
        cache = core.WarpSceneCache()
        plate = cache.add_mesh_raw(*create_box((1.0, 1.0, 0.01)), "oxidized_steel", temperature_k=600.0)
        solver = st.LumpedThermalSolver()
        node = solver.add_node_from_material(cache, plate, volume_m3=0.01, area_m2=2.0, convection_coefficient=0.0)
        material = cache.registry.get("oxidized_steel")
        capacity = material.density * material.heat_capacity * 0.01
        emissivity = float(material.emissivity[int(Band.LWIR)])
        loss = emissivity * core.STEFAN_BOLTZMANN * 2.0 * (600.0**4 - core.AMBIENT_TEMPERATURE_K**4)
        solver.step(cache, 1.0)
        self.assertAlmostEqual(600.0 - float(solver.temperatures[node]), loss / capacity, delta=0.02 * loss / capacity)
        with self.assertRaises(ValueError):
            solver.add_node(-1, heat_capacity_j_per_k=0.0)

    async def test_linked_nodes_equalize_and_conserve_energy(self) -> None:
        solver = st.LumpedThermalSolver()
        hot = solver.add_node(-1, heat_capacity_j_per_k=100.0, temperature_k=400.0)
        cold = solver.add_node(-1, heat_capacity_j_per_k=300.0, temperature_k=300.0)
        solver.add_link(hot, cold, 10.0)
        for _ in range(500):
            solver.step(None, 1.0)
        temperatures = solver.temperatures
        self.assertAlmostEqual(float(temperatures[hot]), 325.0, delta=0.01)
        self.assertAlmostEqual(float(temperatures[cold]), 325.0, delta=0.01)

    async def test_heat_diffusion_grid(self) -> None:
        grid = st.HeatDiffusionGrid(cell_size_m=0.1, resolution=24, diffusivity_m2_per_s=1.0e-3,
                                    ambient_temperature_k=300.0)  # fmt: skip
        field = np.full(grid.shape, 300.0, dtype=np.float32)
        field[12, 12, 12] = 400.0
        grid.set_temperature(field)
        self.assertAlmostEqual(grid.sample([1.25, 1.25, 1.25]), 400.0, places=3)
        substeps = grid.step(5.0)
        self.assertGreater(substeps, 1)
        after = grid.temperature
        # Heat spreads to the neighbors, the peak drops, and energy is conserved away from the boundary.
        self.assertLess(float(after[12, 12, 12]), 400.0)
        self.assertGreater(float(after[13, 12, 12]), 300.0)
        self.assertAlmostEqual(float(after[13, 12, 12]), float(after[12, 12, 11]), places=3)
        self.assertAlmostEqual(float((after - 300.0).sum()), 100.0, delta=0.5)
        # A source heats its cell; an insulating region (zero diffusivity) keeps the heat in place.
        grid = st.HeatDiffusionGrid(cell_size_m=0.1, resolution=8, diffusivity_m2_per_s=0.0, ambient_temperature_k=300.0)
        source = np.zeros(grid.shape, dtype=np.float32)
        source[4, 4, 4] = 2.0
        grid.set_source(source)
        grid.step(3.0)
        self.assertAlmostEqual(float(grid.temperature[4, 4, 4]), 306.0, delta=1e-3)
        self.assertAlmostEqual(float(grid.temperature[5, 4, 4]), 300.0, delta=1e-3)
        self.assertEqual(grid.compute_cell_index([-5.0, 0.45, 99.0]), (0, 4, 7))


class TestWarpPirAndToF(TestBase):
    """Tests of the PIR motion sensor and of the multi-zone time-of-flight sensor."""

    async def test_pir_detects_a_moving_warm_body(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_mesh_raw(*create_quad((5, 0, 0), (0, 20, 0), (0, 0, 20)), "concrete")
        person = cache.add_mesh_raw(*create_box((0.4, 0.5, 1.7)), "skin", dynamic=True, position=[3.0, -3.0, 0.0])
        cache.sync()
        sensor = st.PIRMotionSensor.hc_sr501(hold_time_s=2.0)
        dt = 1.0 / 30.0
        # A static scene never triggers the sensor, even though a warm body is in view.
        for _ in range(60):
            sensor.step(cache, dt)
        self.assertFalse(sensor.is_motion_detected())
        self.assertAlmostEqual(sensor.get_level(), 0.0, places=6)
        # The body walks across the field of view at 1 m / s.
        detections = 0
        for step in range(180):
            cache.set_object_pose(person, [3.0, -3.0 + step * dt, 0.0], IDENTITY)
            cache.sync()
            sensor.step(cache, dt)
            detections += int(sensor.is_motion_detected())
        self.assertGreater(detections, 60)
        self.assertTrue(sensor.is_motion_detected())
        # The output stays high for the hold time after the body stops, then clears.
        for _ in range(30):
            sensor.step(cache, dt)
        self.assertTrue(sensor.is_motion_detected())
        # (The filtered signal first decays below the threshold with the 1 s time constant of the detector.)
        for _ in range(300):
            sensor.step(cache, dt)
        self.assertFalse(sensor.is_motion_detected())
        self.assertLess(abs(sensor.get_level()), sensor.threshold)

    async def test_pir_ignores_bodies_at_ambient_temperature_and_out_of_range(self) -> None:
        dt = 1.0 / 30.0
        for temperature, distance in ((core.AMBIENT_TEMPERATURE_K, 3.0), (307.15, 12.0)):
            cache = core.WarpSceneCache()
            cache.set_ambient(temperature_k=core.AMBIENT_TEMPERATURE_K)
            black = create_black_material(cache)
            cache.add_mesh_raw(*create_quad((20, 0, 0), (0, 50, 0), (0, 0, 50)), black)
            body = cache.add_mesh_raw(*create_box((0.4, 0.5, 1.7)), black, dynamic=True, temperature_k=temperature,
                                      position=[distance, -3.0, 0.0])  # fmt: skip
            sensor = st.PIRMotionSensor.hc_sr501()
            detections = 0
            for step in range(180):
                cache.set_object_pose(body, [distance, -3.0 + step * dt, 0.0], IDENTITY)
                cache.sync()
                sensor.step(cache, dt)
                detections += int(sensor.is_motion_detected())
            self.assertEqual(detections, 0, f"temperature {temperature}, distance {distance}")

    async def test_time_of_flight_ranging(self) -> None:
        cache = create_wall_scene("paper", distance=1.0)
        sensor = st.MultiZoneToFSensor.vl53l5cx(noise_abs_m=0.0, noise_rel=0.0)
        sensor.step(cache, DT)
        distances = sensor.get_distances()
        self.assertEqual(distances.shape, (8, 8))
        self.assertTrue(sensor.get_valid().all())
        # Zones report the range along their own axis: 1 m in the center, slightly more towards the corners.
        self.assertAlmostEqual(float(distances[3:5, 3:5].mean()), 1.0, delta=0.005)
        self.assertAlmostEqual(float(distances[0, 0]), 1.0 / np.cos(np.arctan(np.tan(np.radians(22.5)) * 0.875 * 2**0.5)),
                               delta=0.01)  # fmt: skip
        noisy = st.MultiZoneToFSensor.vl53l5cx(noise_abs_m=0.0, noise_rel=0.02)
        noisy.step(cache, DT)
        error = noisy.get_distances() - distances
        self.assertAlmostEqual(float(error.std()), 0.02, delta=0.008)

    async def test_time_of_flight_validity(self) -> None:
        # Out of range.
        sensor = st.MultiZoneToFSensor.vl53l5cx()
        sensor.step(create_wall_scene("paper", distance=6.0), DT)
        self.assertFalse(sensor.get_valid().any())
        np.testing.assert_array_equal(sensor.get_distances(), -1.0)
        # At 3 m a bright target is ranged but a dark (rubber) target returns too little light.
        bright = st.MultiZoneToFSensor.vl53l5cx()
        bright.step(create_wall_scene("paper", distance=3.0), DT)
        self.assertTrue(bright.get_valid().all())
        dark = st.MultiZoneToFSensor.vl53l5cx()
        dark.step(create_wall_scene("rubber", distance=3.0), DT)
        self.assertFalse(dark.get_valid().any())
        # The dark target is ranged at short range.
        near = st.MultiZoneToFSensor.vl53l5cx()
        near.step(create_wall_scene("rubber", distance=0.5), DT)
        self.assertTrue(near.get_valid().all())
        # An empty scene yields no valid zone.
        empty = core.WarpSceneCache()
        empty.sync()
        sensor = st.MultiZoneToFSensor.vl53l5cx()
        sensor.step(empty, DT)
        self.assertFalse(sensor.get_valid().any())


class TestWarpLightPresets(TestBase):
    """Tests of the multi-band light specifications and of their USD authoring."""

    async def test_preset_spectra(self) -> None:
        solar = st.create_solar_spec()
        self.assertEqual((solar.light_type, solar.light_model), ("DistantLight", "distant"))
        np.testing.assert_allclose(st.create_solar_spec(0.5).band_power, 0.5 * core.SOLAR_AM15_BAND_IRRADIANCE)
        np.testing.assert_array_equal(st.create_uvc_lamp_spec(8.0).band_power, np.eye(10)[0] * 8.0)
        blacklight = st.create_uva_blacklight_spec(5.0).band_power
        self.assertEqual(float(blacklight[int(Band.UV_A)]), 5.0)
        self.assertGreater(float(blacklight[int(Band.VIS_B)]), 0.0)
        covert = st.create_nir_illuminator_spec(940).band_power
        glowing = st.create_nir_illuminator_spec(850).band_power
        # A 940 nm illuminator has no visible leakage; an 850 nm one glows faintly red.
        self.assertEqual(float(covert[: int(Band.NIR_940)].sum()), 0.0)
        self.assertGreater(float(glowing[int(Band.VIS_R)]), 0.0)
        self.assertEqual(float(st.create_nir_illuminator_spec(850, red_glow=False).band_power[int(Band.VIS_R)]), 0.0)
        with self.assertRaises(ValueError):
            st.create_nir_illuminator_spec(905)
        beacon = st.create_ir_beacon_spec(beacon_id=42)
        self.assertEqual((beacon.modulation_hz, beacon.beacon_id), (38000.0, 42))
        self.assertEqual(float(st.create_swir_illuminator_spec(2.0).band_power[int(Band.SWIR_1550)]), 2.0)
        with self.assertRaises(ValueError):
            st.MultiBandLightSpec(band_power=[1.0, 2.0])

    async def test_blackbody_heat_lamp(self) -> None:
        warm = st.create_blackbody_heat_lamp_spec(600.0).band_power
        hot = st.create_blackbody_heat_lamp_spec(2500.0).band_power
        # A 600 K radiator emits in the LWIR only; a 2500 K filament also emits near-infrared and visible light.
        self.assertGreater(float(warm[int(Band.LWIR)]), 100.0 * float(warm[int(Band.NIR_850)]))
        self.assertGreater(float(hot[int(Band.NIR_850)]), float(hot[int(Band.LWIR)]))
        self.assertGreater(float(hot[int(Band.VIS_R)]), float(hot[int(Band.VIS_B)]))
        # A heat lamp warms the reading of a thermal camera pointed at a lit surface.
        cache = create_wall_scene("concrete", temperature_k=293.15)
        camera = st.ThermalCamera(width=4, height=4, netd_k=0.0, horizontal_fov_deg=10.0)
        camera.step(cache, DT)
        before = float(camera.get_temperature().mean())
        st.add_light_to_cache(cache, st.create_blackbody_heat_lamp_spec(1200.0, area_m2=0.05), position=[1.0, 0, 0])
        cache.sync()
        camera.step(cache, DT)
        self.assertGreater(float(camera.get_temperature().mean()), before + 0.2)

    @unittest.skipUnless(HAS_USD, "pxr (usd-core) is not available")
    async def test_author_multi_band_light_round_trip(self) -> None:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        specs = {
            "/World/sun": st.create_solar_spec(),
            "/World/illuminator": st.create_nir_illuminator_spec(940, 12.0, cone_angle_deg=35.0),
            "/World/beacon": st.create_ir_beacon_spec(beacon_id=42),
            "/World/uvc": st.create_uvc_lamp_spec(),
        }
        for path, spec in specs.items():
            prim = st.author_multi_band_light(stage, path, spec)
            self.assertEqual(prim.GetTypeName(), spec.light_type)
        illuminator = stage.GetPrimAtPath("/World/illuminator")
        self.assertTrue(illuminator.HasAPI(UsdLux.ShapingAPI))
        # The light stays invisible to RGB renders: only the spectral attributes carry its power.
        self.assertEqual(UsdLux.LightAPI(illuminator).GetIntensityAttr().Get(), 0.0)
        self.assertEqual(list(illuminator.GetAttribute("isaac:spectral:bandPower").Get()),
                         [0, 0, 0, 0, 0, 0, 0, 12.0, 0, 0])  # fmt: skip
        self.assertEqual(illuminator.GetAttribute("isaac:spectral:lightModel").Get(), "spot")
        # An existing light prim is reused whatever its type.
        UsdLux.RectLight.Define(stage, "/World/panel")
        self.assertEqual(st.author_multi_band_light(stage, "/World/panel", specs["/World/uvc"]).GetTypeName(), "RectLight")
        UsdGeom.Cube.Define(stage, "/World/cube")
        with self.assertRaises(ValueError):
            st.author_multi_band_light(stage, "/World/cube", specs["/World/uvc"])

        cache = core.WarpSceneCache()
        binding = core.populate_cache_from_stage(cache, stage)
        self.assertEqual(binding.light_paths, ["/World/sun", "/World/illuminator", "/World/beacon", "/World/uvc",
                                               "/World/panel"])  # fmt: skip
        data = cache.sync()
        np.testing.assert_array_equal(
            data.light_model.numpy(),
            [core.LightModel.DISTANT, core.LightModel.SPOT, core.LightModel.SPOT, core.LightModel.POINT,
             core.LightModel.POINT],
        )  # fmt: skip
        self.assertAlmostEqual(float(data.light_cos_cone.numpy()[1]), float(np.cos(np.radians(35.0))), places=5)
        np.testing.assert_allclose(cache.light_modulations_hz, [0.0, 0.0, 38000.0, 0.0, 0.0])
        np.testing.assert_array_equal(cache.light_beacon_ids, [0, 0, 42, 0, 0])
        np.testing.assert_allclose(data.light_power.numpy()[0], core.SOLAR_AM15_BAND_IRRADIANCE)


if __name__ == "__main__":
    unittest.main()
