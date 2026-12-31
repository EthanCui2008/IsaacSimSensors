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

"""Standalone (no Kit) tests of the material property registry."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

import numpy as np

try:
    from .common import TestBase, bootstrap_extensions
except ImportError:
    from common import TestBase, bootstrap_extensions

bootstrap_extensions("multiphysics_core")

import isaacsim.sensors.experimental.multiphysics_core as core  # noqa: E402
from isaacsim.sensors.experimental.multiphysics_core import Band  # noqa: E402

try:
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    HAS_USD = True
except ImportError:
    HAS_USD = False

UV_C, UV_A, VIS_G, VIS_R, NIR_850, NIR_940, SWIR, LWIR = (
    int(band)
    for band in (Band.UV_C, Band.UV_A, Band.VIS_G, Band.VIS_R, Band.NIR_850, Band.NIR_940, Band.SWIR_1550, Band.LWIR)
)


class TestWarpMaterialRegistry(TestBase):
    """Tests of the default material table, variants, and USD overrides."""

    async def test_base_materials_match_simready_specification(self) -> None:
        self.assertEqual(len(core.BASE_MATERIAL_NAMES), 48)
        extensions_dir = next(parent for parent in Path(__file__).resolve().parents if parent.name == "extensions")
        specification = extensions_dir / "isaacsim.core.experimental.materials/data/specifications/base.csv"
        if not specification.is_file():
            self.skipTest("The SimReady base material specification is not available in this layout")
        with open(specification, encoding="utf-8") as file:
            rows = list(csv.reader(file))[1:]
        expected = [name for name, _, _ in sorted(rows, key=lambda row: int(row[1]))]
        self.assertEqual(list(core.BASE_MATERIAL_NAMES), expected)
        registry = core.MaterialRegistry()
        for name, index, _ in rows:
            self.assertEqual(registry.get_id(name), int(index))

    async def test_default_properties_are_physical(self) -> None:
        registry = core.MaterialRegistry()
        arrays = registry.to_arrays()
        self.assertEqual(arrays["reflectance"].shape, (48, 10))
        total = arrays["reflectance"] + arrays["transmittance"]
        self.assertTrue(np.all(total <= 1.0 + 1e-6))
        self.assertTrue(np.all(arrays["reflectance"] >= 0.0))
        np.testing.assert_allclose(arrays["emissivity"], 1.0 - total, atol=1e-6)
        self.assertTrue(np.all(arrays["heat_capacity"] > 0.0))
        self.assertTrue(np.all(arrays["density"] > 0.0))

    async def test_key_spectral_behaviors(self) -> None:
        registry = core.MaterialRegistry()
        glass = registry.get("clear_glass")
        self.assertEqual(float(glass.transmittance[UV_C]), 0.0)
        self.assertEqual(float(glass.transmittance[LWIR]), 0.0)
        self.assertGreater(float(glass.transmittance[VIS_G]), 0.85)
        self.assertGreater(float(glass.transmittance[NIR_940]), 0.85)
        self.assertGreater(float(glass.emissivity[LWIR]), 0.8)
        for metal in ("aluminum", "silver", "brass", "steel"):
            self.assertLess(float(registry.get(metal).emissivity[LWIR]), 0.25, metal)
        leaf = registry.get("leaf_grass").reflectance
        dead = registry.get("dead_leaf_grass").reflectance
        self.assertGreater((leaf[NIR_850] - leaf[VIS_R]) / (leaf[NIR_850] + leaf[VIS_R]), 0.5)
        self.assertLess(abs((dead[NIR_850] - dead[VIS_R]) / (dead[NIR_850] + dead[VIS_R])), 0.2)
        self.assertLessEqual(float(registry.get("water").reflectance[SWIR]), 0.02)
        self.assertEqual(float(registry.get("water").transmittance[SWIR]), 0.0)
        self.assertAlmostEqual(registry.get("skin").temperature_k, 307.15)
        self.assertAlmostEqual(registry.get("concrete").temperature_k, core.AMBIENT_TEMPERATURE_K)
        self.assertTrue(registry.get("steel").is_ferrous)
        self.assertFalse(registry.get("aluminum").is_ferrous)

    async def test_lookup(self) -> None:
        registry = core.MaterialRegistry()
        self.assertEqual(registry.get_id("oxidized_Bronze_Patina"), 9)
        self.assertEqual(registry.get_id("OXIDIZED_BRONZE_PATINA"), 9)
        self.assertEqual(registry.get(19).name, "clear_glass")
        with self.assertRaises(KeyError):
            registry.get_id("unobtainium")

    async def test_variants_and_kirchhoff(self) -> None:
        registry = core.MaterialRegistry()
        self.assertEqual(registry.add_variant("paper"), registry.get_id("paper"))
        first = registry.add_variant("paper", fluorescence_yield=0.5, fluorescence_src_band=UV_A)
        second = registry.add_variant("paper", fluorescence_src_band=UV_A, fluorescence_yield=0.5)
        self.assertEqual(first, second)
        self.assertEqual(len(registry), 49)
        self.assertEqual(registry.get(first).fluorescence_yield, 0.5)
        dark = registry.add_variant("paper", reflectance=np.full(10, 0.1))
        np.testing.assert_allclose(registry.get(dark).emissivity, 0.9, atol=1e-6)
        explicit = registry.get("paper").replace(emissivity=np.full(10, 0.3))
        np.testing.assert_allclose(explicit.emissivity, 0.3, atol=1e-6)
        with self.assertRaises(ValueError):
            core.MaterialProperties(reflectance=[0.1, 0.2])
        with self.assertRaises(ValueError):
            core.MaterialProperties(fluorescence_dst_band=12)

    @unittest.skipUnless(HAS_USD, "pxr (usd-core) is not available")
    async def test_resolve_prim_material_from_usd(self) -> None:
        stage = Usd.Stage.CreateInMemory()
        registry = core.MaterialRegistry()
        # Geometry without any material information resolves to the default material.
        plain = UsdGeom.Cube.Define(stage, "/World/plain").GetPrim()
        self.assertEqual(core.resolve_prim_material(plain, registry), 0)
        # The base token is read from the bound material.
        material = UsdShade.Material.Define(stage, "/World/Looks/glass")
        core.write_material_overrides(material.GetPrim(), base="clear_glass")
        window = UsdGeom.Cube.Define(stage, "/World/window").GetPrim()
        UsdShade.MaterialBindingAPI.Apply(window).Bind(material)
        self.assertEqual(core.resolve_prim_material(window, registry), registry.get_id("clear_glass"))
        # Overrides on the prim take precedence over the bound material and create a variant.
        heated = UsdGeom.Cube.Define(stage, "/World/heated").GetPrim()
        UsdShade.MaterialBindingAPI.Apply(heated).Bind(material)
        core.write_material_overrides(heated, temperature_k=350.0, roughness=0.4)
        heated_id = core.resolve_prim_material(heated, registry)
        self.assertGreaterEqual(heated_id, 48)
        self.assertAlmostEqual(registry.get(heated_id).temperature_k, 350.0)
        self.assertAlmostEqual(registry.get(heated_id).roughness, 0.4, places=6)
        self.assertGreater(float(registry.get(heated_id).transmittance[VIS_G]), 0.85)
        # A base token and a per-band override directly on the geometry prim.
        panel = UsdGeom.Cube.Define(stage, "/World/panel").GetPrim()
        core.write_material_overrides(panel, base="aluminum", reflectance=np.full(10, 0.2))
        panel_id = core.resolve_prim_material(panel, registry)
        np.testing.assert_allclose(registry.get(panel_id).reflectance, 0.2, atol=1e-6)
        np.testing.assert_allclose(registry.get(panel_id).emissivity, 0.8, atol=1e-6)
        self.assertEqual(panel.GetAttribute("isaac:spectral:reflectance").GetTypeName(), Sdf.ValueTypeNames.FloatArray)
        with self.assertRaises(KeyError):
            core.write_material_overrides(panel, not_a_property=1.0)


if __name__ == "__main__":
    unittest.main()
