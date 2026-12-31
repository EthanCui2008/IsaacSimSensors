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

"""Standalone (no Kit) tests of the Warp scene cache and of its population from a USD stage."""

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

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

    HAS_USD = True
except ImportError:
    HAS_USD = False

wp.config.quiet = True


def trace_range(cache: core.WarpSceneCache, origin: list, target: list) -> tuple[float, float]:
    """Trace a single ray and return the range and echo strength of the first hit."""
    origin = np.asarray(origin, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - origin
    forward /= np.linalg.norm(forward)
    # Shortest-arc rotation that maps +X onto the ray direction.
    axis = np.cross([1.0, 0.0, 0.0], forward)
    w = 1.0 + forward[0]
    orientation = np.array([w, *axis]) if w > 1e-9 else np.array([0.0, 0.0, 0.0, 1.0])
    out_range = wp.zeros(1, dtype=wp.float32, device=cache.device)
    out_strength = wp.zeros(1, dtype=wp.float32, device=cache.device)
    cache.sync()
    core.launch_time_of_flight(
        cache, position=origin, orientation=orientation, horizontal_fov_deg=1.0, vertical_fov_deg=1.0,
        width=1, height=1, band=int(Band.NIR_940), out_range=out_range, out_strength=out_strength,
    )  # fmt: skip
    return float(out_range.numpy()[0]), float(out_strength.numpy()[0])


class TestWarpSceneCache(TestBase):
    """Tests of geometry injection, dynamic transforms, and scene buffers."""

    async def test_empty_scene(self) -> None:
        cache = core.WarpSceneCache()
        distance, _ = trace_range(cache, [0, 0, 0], [1, 0, 0])
        self.assertEqual(distance, -1.0)
        self.assertEqual(cache.num_objects, 0)
        self.assertEqual(cache.num_lights, 0)

    async def test_static_meshes_are_merged(self) -> None:
        cache = core.WarpSceneCache()
        first = cache.add_mesh_raw(*create_box((1, 1, 1), (3, 0, 0)), "concrete", name="near")
        second = cache.add_mesh_raw(*create_box((1, 1, 1), (0, 5, 0)), "aluminum", name="side")
        self.assertEqual((first, second), (0, 1))
        self.assertEqual(cache.num_triangles, 24)
        self.assertEqual(cache.object_names, ["near", "side"])
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 2.5, places=4)
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [0, 1, 0])[0], 4.5, places=4)
        self.assertEqual(trace_range(cache, [0, 0, 0], [0, 0, 1])[0], -1.0)
        # The echo strength is reflectance / range^2 for a surface facing the ray.
        concrete = cache.registry.get("concrete").reflectance[int(Band.NIR_940)]
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[1], concrete / 2.5**2, places=4)
        np.testing.assert_array_equal(cache.object_material_ids, [25, 1])

    async def test_static_mesh_pose_is_baked(self) -> None:
        cache = core.WarpSceneCache()
        half = np.sqrt(0.5)
        # Rotating the box by 90 degrees about Z turns its 4 m long X side towards Y.
        cache.add_mesh_raw(*create_box((4, 1, 1)), "wood", position=[0, 5, 0], orientation=[half, 0, 0, half])
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [0, 1, 0])[0], 3.0, places=4)

    async def test_dynamic_mesh_follows_pose_without_rebuild(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_mesh_raw(*create_box((1, 1, 1), (10, 0, 0)), "concrete")
        moving = cache.add_mesh_raw(*create_box((1, 1, 1)), "plastic", dynamic=True, position=[4, 0, 0])
        self.assertEqual(cache.dynamic_object_ids, [moving])
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 3.5, places=4)
        static_mesh_id = cache.data.static_mesh
        cache.set_object_pose(moving, [6, 0, 0], [1, 0, 0, 0])
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 5.5, places=4)
        # Moving the object out of the way reveals the static box behind it.
        cache.set_dynamic_poses([[6, 3, 0]], [[1, 0, 0, 0]])
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 9.5, places=4)
        # Rotating a non-cubic dynamic box changes its extent along the ray.
        slab = cache.add_mesh_raw(*create_box((0.2, 4, 0.2)), "plastic", dynamic=True, position=[5, 0, 0])
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 4.9, places=4)
        half = np.sqrt(0.5)
        cache.set_object_pose(slab, [5, 0, 0], [half, 0, 0, half])
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 3.0, places=4)
        with self.assertRaises(ValueError):
            cache.set_object_pose(0, [0, 0, 0], [1, 0, 0, 0])
        with self.assertRaises(ValueError):
            cache.set_dynamic_poses(np.zeros((5, 3)), np.zeros((5, 4)))
        self.assertNotEqual(static_mesh_id, 0)

    async def test_object_temperatures(self) -> None:
        cache = core.WarpSceneCache()
        skin = cache.add_mesh_raw(*create_box((1, 1, 1)), "skin")
        hot = cache.add_mesh_raw(*create_box((1, 1, 1), (3, 0, 0)), "steel", temperature_k=500.0)
        np.testing.assert_allclose(cache.object_temperatures, [307.15, 500.0])
        cache.set_object_temperature(skin, 310.0)
        cache.sync()
        np.testing.assert_allclose(cache.data.object_temperature.numpy(), [310.0, 500.0])
        cache.set_object_temperatures([280.0, 290.0])
        cache.sync()
        np.testing.assert_allclose(cache.data.object_temperature.numpy(), [280.0, 290.0])
        self.assertEqual(hot, 1)
        with self.assertRaises(ValueError):
            cache.set_object_temperatures([1.0])

    async def test_lights_and_ambient(self) -> None:
        cache = core.WarpSceneCache()
        power = np.eye(10, dtype=np.float32)[int(Band.NIR_940)] * 2.0
        light = cache.add_light_raw(power, model="spot", position=[0, 0, 2], cone_angle_deg=30.0,
                                    modulation_hz=38000.0, beacon_id=42, name="beacon")  # fmt: skip
        self.assertEqual(light, 0)
        self.assertEqual(cache.light_names, ["beacon"])
        np.testing.assert_allclose(cache.light_modulations_hz, [38000.0])
        np.testing.assert_array_equal(cache.light_beacon_ids, [42])
        # Dome lights are folded into the ambient radiance instead of the light table.
        dome = cache.add_light_raw(np.full(10, np.pi, dtype=np.float32), model=core.LightModel.DOME)
        self.assertEqual(dome, -1)
        self.assertEqual(cache.num_lights, 1)
        cache.set_ambient(temperature_k=300.0)
        data = cache.sync()
        ambient = np.array([data.ambient_radiance[i] for i in range(10)])
        self.assertAlmostEqual(ambient[int(Band.VIS_G)], 1.0, places=5)
        self.assertAlmostEqual(ambient[9], 1.0 + float(core.planck_lwir_radiance(300.0)), places=2)
        cache.set_light_power(light, power * 2.0)
        cache.set_light_pose(light, [1, 2, 3], [0, 0, -2])
        data = cache.sync()
        np.testing.assert_allclose(data.light_position.numpy()[0], [1, 2, 3])
        np.testing.assert_allclose(data.light_direction.numpy()[0], [0, 0, -1])
        self.assertAlmostEqual(float(data.light_power.numpy()[0][int(Band.NIR_940)]), 4.0)
        with self.assertRaises(ValueError):
            cache.add_light_raw([1.0, 2.0])

    async def test_light_mask_includes_fluorescence_excitation(self) -> None:
        cache = core.WarpSceneCache()
        green = core.compute_band_mask(Band.VIS_G)
        cache.add_mesh_raw(*create_quad((0, 0, 0), (1, 0, 0), (0, 1, 0)), "paper")
        np.testing.assert_array_equal(cache.compute_light_mask(green), green)
        fluorescent = cache.registry.add_variant(
            "paper", fluorescence_yield=0.4, fluorescence_src_band=int(Band.UV_A), fluorescence_dst_band=int(Band.VIS_G)
        )
        cache.add_mesh_raw(*create_quad((3, 0, 0), (1, 0, 0), (0, 1, 0)), fluorescent)
        expected = green + core.compute_band_mask(Band.UV_A)
        np.testing.assert_array_equal(cache.compute_light_mask(green), expected)
        # A sensor that does not observe the emission band does not need the excitation band.
        lwir = core.compute_band_mask(Band.LWIR)
        np.testing.assert_array_equal(cache.compute_light_mask(lwir), lwir)

    async def test_invalid_meshes_are_rejected(self) -> None:
        cache = core.WarpSceneCache()
        vertices, indices = create_box((1, 1, 1))
        with self.assertRaises(ValueError):
            cache.add_mesh_raw(vertices, indices + 100)
        with self.assertRaises(ValueError):
            cache.add_mesh_raw(vertices, indices, 9999)
        with self.assertRaises(KeyError):
            cache.add_mesh_raw(vertices, indices, "unobtainium")

    async def test_clear(self) -> None:
        cache = core.WarpSceneCache()
        cache.add_mesh_raw(*create_box((1, 1, 1), (3, 0, 0)), "concrete")
        cache.add_light_raw(np.ones(10, dtype=np.float32))
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 2.5, places=4)
        cache.clear()
        self.assertEqual((cache.num_objects, cache.num_lights, cache.num_triangles), (0, 0, 0))
        self.assertEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], -1.0)


@unittest.skipUnless(HAS_USD, "pxr (usd-core) is not available")
class TestWarpSceneCacheUsd(TestBase):
    """Tests of the scene cache population from a USD stage (pure pxr, no Kit)."""

    def create_stage(self, meters_per_unit: float = 1.0) -> Usd.Stage:
        """Create a stage with a static wall, a rigid-body sphere, a quad mesh, and two multi-band lights."""
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        scale = 1.0 / meters_per_unit
        wall = UsdGeom.Cube.Define(stage, "/World/wall")
        wall.GetSizeAttr().Set(1.0 * scale)
        wall.AddTranslateOp().Set(Gf.Vec3d(5.0 * scale, 0.0, 0.0))
        wall.AddScaleOp().Set(Gf.Vec3f(0.2, 4.0, 4.0))
        core.write_material_overrides(wall.GetPrim(), base="concrete")
        body = UsdGeom.Xform.Define(stage, "/World/body")
        body.AddTranslateOp().Set(Gf.Vec3d(2.0 * scale, 0.0, 0.0))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        ball = UsdGeom.Sphere.Define(stage, "/World/body/ball")
        ball.GetRadiusAttr().Set(0.25 * scale)
        core.write_material_overrides(ball.GetPrim(), base="skin")
        floor = UsdGeom.Mesh.Define(stage, "/World/floor")
        floor.GetPointsAttr().Set([Gf.Vec3f(*(np.array(p) * scale)) for p in
                                   [(-9, -9, -1), (9, -9, -1), (9, 9, -1), (-9, 9, -1)]])  # fmt: skip
        floor.GetFaceVertexCountsAttr().Set([4])
        floor.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
        hidden = UsdGeom.Cube.Define(stage, "/World/hidden")
        hidden.AddTranslateOp().Set(Gf.Vec3d(1.0 * scale, 0.0, 0.0))
        hidden.MakeInvisible()
        lamp = UsdLux.SphereLight.Define(stage, "/World/lamp")
        lamp.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 3.0 * scale))
        lamp.GetPrim().CreateAttribute("isaac:spectral:bandPower", Sdf.ValueTypeNames.FloatArray).Set(
            [0, 0, 0, 0, 0, 0, 0, 12.0, 0, 0]
        )
        lamp.GetPrim().CreateAttribute("isaac:spectral:modulationHz", Sdf.ValueTypeNames.Float).Set(38000.0)
        lamp.GetPrim().CreateAttribute("isaac:spectral:beaconId", Sdf.ValueTypeNames.UInt).Set(42)
        UsdLux.SphereLight.Define(stage, "/World/plain_light")  # No band power: not a multi-band light.
        sun = UsdLux.DistantLight.Define(stage, "/World/sun")
        sun.AddRotateXOp().Set(90.0)
        sun.GetPrim().CreateAttribute("isaac:spectral:bandPower", Sdf.ValueTypeNames.FloatArray).Set(
            [float(value) for value in core.SOLAR_AM15_BAND_IRRADIANCE]
        )
        return stage

    async def test_populate_from_stage(self) -> None:
        for meters_per_unit in (1.0, 0.01):
            cache = core.WarpSceneCache()
            binding = core.populate_cache_from_stage(cache, self.create_stage(meters_per_unit))
            self.assertEqual(binding.meters_per_unit, meters_per_unit)
            self.assertEqual(cache.object_names, ["/World/wall", "/World/body/ball", "/World/floor"])
            self.assertEqual(binding.dynamic_paths, ["/World/body"])
            self.assertEqual(cache.dynamic_object_ids, [1])
            self.assertEqual(binding.light_paths, ["/World/lamp", "/World/sun"])
            np.testing.assert_array_equal(cache.object_material_ids, [25, 34, 0])
            self.assertAlmostEqual(float(cache.object_temperatures[1]), 307.15, places=2)
            # The rigid-body sphere (radius 0.25 m at x = 2 m) is in front of the scaled wall (x = 4.9 m).
            self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 1.75, delta=0.01)
            self.assertAlmostEqual(trace_range(cache, [0, 1, 0], [1, 1, 0])[0], 4.9, places=3)
            self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [0, 0, -1])[0], 1.0, places=3)
            # Moving the tracked body moves the sphere without touching USD.
            cache.set_dynamic_poses([[3.0, 0.0, 0.0]], [[1, 0, 0, 0]])
            self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 2.75, delta=0.01)
            data = cache.sync()
            np.testing.assert_array_equal(data.light_model.numpy()[:2], [core.LightModel.POINT, core.LightModel.DISTANT])
            np.testing.assert_allclose(data.light_position.numpy()[0], [0, 0, 3], atol=1e-5)
            # A distant light rotated +90 degrees about X emits along +Y (USD lights emit along local -Z).
            np.testing.assert_allclose(data.light_direction.numpy()[1], [0, 1, 0], atol=1e-5)
            np.testing.assert_allclose(cache.light_modulations_hz, [38000.0, 0.0])
            np.testing.assert_array_equal(cache.light_beacon_ids, [42, 0])

    async def test_analytic_shapes_and_dynamic_flag(self) -> None:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        cylinder = UsdGeom.Cylinder.Define(stage, "/World/cylinder")
        cylinder.GetRadiusAttr().Set(0.5)
        cylinder.GetHeightAttr().Set(2.0)
        cylinder.GetAxisAttr().Set("Z")
        cylinder.AddTranslateOp().Set(Gf.Vec3d(3.0, 0.0, 0.0))
        capsule = UsdGeom.Capsule.Define(stage, "/World/capsule")
        capsule.GetRadiusAttr().Set(0.5)
        capsule.GetHeightAttr().Set(1.0)
        capsule.GetAxisAttr().Set("X")
        capsule.AddTranslateOp().Set(Gf.Vec3d(0.0, 4.0, 0.0))
        cone = UsdGeom.Cone.Define(stage, "/World/cone")
        cone.GetRadiusAttr().Set(1.0)
        cone.GetHeightAttr().Set(2.0)
        cone.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 5.0))
        plane = UsdGeom.Plane.Define(stage, "/World/plane")
        plane.GetAxisAttr().Set("Z")
        plane.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -2.0))
        plane.GetPrim().CreateAttribute("isaac:multiphysics:dynamic", Sdf.ValueTypeNames.Bool).Set(True)
        cache = core.WarpSceneCache()
        binding = core.populate_cache_from_stage(cache, stage)
        self.assertEqual(cache.num_objects, 4)
        self.assertEqual(binding.dynamic_paths, ["/World/plane"])
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [1, 0, 0])[0], 2.5, delta=0.02)
        # The capsule along X has a total half-length of 1.0 m and a radius of 0.5 m.
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [0, 1, 0])[0], 3.5, delta=0.02)
        self.assertAlmostEqual(trace_range(cache, [-5, 4, 0], [0, 4, 0])[0], 4.0, delta=0.02)
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [0, 0, 1])[0], 4.0, delta=0.02)
        self.assertAlmostEqual(trace_range(cache, [0, 0, 0], [0, 0, -1])[0], 2.0, places=4)


if __name__ == "__main__":
    unittest.main()
