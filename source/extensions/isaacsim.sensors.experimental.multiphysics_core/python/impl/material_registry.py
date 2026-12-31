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

"""Material property registry for the non-visual multi-sensor suites.

The registry maps the SimReady non-visual base material tokens (``omni:simready:nonvisual:base``, see the
``base.csv`` specification of ``isaacsim.core.experimental.materials``) to default spectral, thermal, acoustic,
RF, and radiation properties. Per-prim ``isaac:*`` USD attributes override the defaults.

The default values are representative engineering approximations intended for sensor simulation, not metrology.
The module depends only on NumPy; USD (``pxr``) is imported lazily by the functions that read or write a stage.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .bands import AMBIENT_TEMPERATURE_K, NUM_BANDS

__all__ = [
    "BASE_MATERIAL_NAMES",
    "NON_VISUAL_BASE_ATTRIBUTE",
    "USD_ATTRIBUTE_NAMES",
    "MaterialProperties",
    "MaterialRegistry",
    "resolve_prim_material",
    "write_material_overrides",
]

NON_VISUAL_BASE_ATTRIBUTE = "omni:simready:nonvisual:base"
"""USD attribute holding the SimReady non-visual base material token."""


@dataclass
class MaterialProperties:
    """Spectral, thermal, acoustic, RF, and radiation properties of a material."""

    name: str = "none"
    """Material name."""
    reflectance: np.ndarray = field(default_factory=lambda: np.full(NUM_BANDS, 0.5, dtype=np.float32))
    """Hemispherical reflectance per band (shape ``(NUM_BANDS,)``)."""
    transmittance: np.ndarray = field(default_factory=lambda: np.zeros(NUM_BANDS, dtype=np.float32))
    """Straight-through transmittance per band (shape ``(NUM_BANDS,)``)."""
    emissivity: np.ndarray | None = None
    """Emissivity per band (shape ``(NUM_BANDS,)``). Defaults to ``1 - reflectance - transmittance`` (Kirchhoff)."""
    roughness: float = 0.6
    """Surface roughness in ``[0, 1]``. Controls the split between diffuse and specular reflection."""
    fluorescence_yield: float = 0.0
    """Fraction of the irradiance in the source band re-emitted diffusely in the destination band."""
    fluorescence_src_band: int = 1
    """Band index that excites fluorescence."""
    fluorescence_dst_band: int = 3
    """Band index in which fluorescence is emitted."""
    temperature_k: float = AMBIENT_TEMPERATURE_K
    """Default surface temperature in Kelvin."""
    conductivity: float = 0.25
    """Thermal conductivity in W / m / K."""
    heat_capacity: float = 1500.0
    """Specific heat capacity in J / kg / K."""
    density: float = 1100.0
    """Density in kg / m^3."""
    heat_generation_w: float = 0.0
    """Internal heat generation in Watts."""
    acoustic_absorption: float = 0.05
    """Sound absorption coefficient in ``[0, 1]``."""
    acoustic_transmission_loss_db: float = 20.0
    """Sound transmission loss through a typical wall of the material in dB."""
    acoustic_scattering: float = 0.3
    """Sound scattering coefficient in ``[0, 1]``."""
    rf_attenuation_db_per_m: float = 2.0
    """Radio-frequency attenuation per meter of material in dB / m."""
    rf_wall_loss_db: float = 1.0
    """Radio-frequency loss per wall crossing in dB."""
    is_ferrous: bool = False
    """Whether the material is ferromagnetic."""
    conductivity_s: float = 0.0
    """Electrical conductivity in S / m."""
    linear_attenuation_mu: float = 0.1
    """Gamma linear attenuation coefficient at 662 keV in 1 / cm."""
    activity_bq: float = 0.0
    """Radioactive source activity in Becquerel."""

    def __post_init__(self) -> None:
        self.reflectance = _as_band_array(self.reflectance, "reflectance")
        self.transmittance = _as_band_array(self.transmittance, "transmittance")
        if self.emissivity is None:
            self.emissivity = np.clip(1.0 - self.reflectance - self.transmittance, 0.0, 1.0).astype(np.float32)
        else:
            self.emissivity = _as_band_array(self.emissivity, "emissivity")
        for name in ("fluorescence_src_band", "fluorescence_dst_band"):
            if not 0 <= int(getattr(self, name)) < NUM_BANDS:
                raise ValueError(f"'{name}' must be in [0, {NUM_BANDS}), got {getattr(self, name)}")

    def replace(self, **changes: Any) -> MaterialProperties:
        """Create a copy of the material with some properties replaced.

        The emissivity is recomputed from the reflectance and transmittance (Kirchhoff's law) unless it is given.

        Args:
            **changes: Properties to replace, keyed by field name.

        Returns:
            New material properties.
        """
        values = {item.name: getattr(self, item.name) for item in dataclasses.fields(self)}
        if "emissivity" not in changes and ("reflectance" in changes or "transmittance" in changes):
            values["emissivity"] = None
        values.update(changes)
        return MaterialProperties(**values)


def _as_band_array(value: Any, name: str) -> np.ndarray:
    """Convert a value to a per-band ``float32`` array.

    Args:
        value: Scalar (broadcast to all bands) or sequence of ``NUM_BANDS`` values.
        name: Property name used in error messages.

    Returns:
        Array of shape ``(NUM_BANDS,)``.

    Raises:
        ValueError: If the value does not have ``NUM_BANDS`` entries.
    """
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        return np.full(NUM_BANDS, float(array), dtype=np.float32)
    if array.shape != (NUM_BANDS,):
        raise ValueError(f"'{name}' must have {NUM_BANDS} values, got shape {array.shape}")
    return array.copy()


_OPAQUE = (0.0,) * NUM_BANDS

# Rows: reflectance[10], transmittance[10], roughness,
#       thermal conductivity (W/m/K), specific heat (J/kg/K), density (kg/m^3),
#       acoustic absorption, acoustic transmission loss (dB),
#       RF attenuation (dB/m), RF wall loss (dB), ferrous, electrical conductivity (S/m),
#       gamma linear attenuation at 662 keV (1/cm).
# Band order: UV_C, UV_A, VIS_B, VIS_G, VIS_R, RED_EDGE, NIR_850, NIR_940, SWIR_1550, LWIR.
# The row order matches the `Index` column of `base.csv`.
_BASE_TABLE: tuple[tuple[Any, ...], ...] = (
    ("none", (0.10, 0.20, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.40, 0.05), _OPAQUE, 0.60,
     0.25, 1500.0, 1100.0, 0.05, 20.0, 2.0, 1.0, False, 0.0, 0.10),
    ("aluminum", (0.90, 0.92, 0.91, 0.91, 0.90, 0.89, 0.87, 0.90, 0.95, 0.93), _OPAQUE, 0.25,
     205.0, 900.0, 2700.0, 0.02, 35.0, 1000.0, 60.0, False, 3.5e7, 0.202),
    ("steel", (0.35, 0.45, 0.55, 0.57, 0.58, 0.58, 0.59, 0.60, 0.65, 0.80), _OPAQUE, 0.35,
     50.0, 490.0, 7850.0, 0.02, 45.0, 1000.0, 60.0, True, 6.0e6, 0.577),
    ("oxidized_steel", (0.08, 0.10, 0.12, 0.16, 0.22, 0.24, 0.26, 0.27, 0.30, 0.20), _OPAQUE, 0.80,
     45.0, 490.0, 7800.0, 0.03, 45.0, 1000.0, 60.0, True, 1.0e6, 0.570),
    ("iron", (0.35, 0.45, 0.52, 0.54, 0.56, 0.56, 0.57, 0.58, 0.62, 0.75), _OPAQUE, 0.40,
     80.0, 450.0, 7870.0, 0.02, 45.0, 1000.0, 60.0, True, 1.0e7, 0.580),
    ("oxidized_iron", (0.07, 0.09, 0.11, 0.14, 0.20, 0.22, 0.24, 0.25, 0.28, 0.22), _OPAQUE, 0.85,
     60.0, 450.0, 7800.0, 0.03, 45.0, 1000.0, 60.0, True, 1.0e6, 0.570),
    ("silver", (0.25, 0.80, 0.95, 0.97, 0.97, 0.97, 0.98, 0.98, 0.98, 0.97), _OPAQUE, 0.10,
     429.0, 235.0, 10490.0, 0.02, 45.0, 1000.0, 60.0, False, 6.3e7, 0.790),
    ("brass", (0.30, 0.40, 0.55, 0.75, 0.88, 0.90, 0.92, 0.93, 0.95, 0.90), _OPAQUE, 0.25,
     109.0, 380.0, 8500.0, 0.02, 45.0, 1000.0, 60.0, False, 1.6e7, 0.620),
    ("bronze", (0.25, 0.35, 0.45, 0.60, 0.80, 0.82, 0.85, 0.86, 0.90, 0.85), _OPAQUE, 0.30,
     60.0, 380.0, 8800.0, 0.02, 45.0, 1000.0, 60.0, False, 7.0e6, 0.640),
    ("oxidized_Bronze_Patina", (0.06, 0.10, 0.20, 0.30, 0.15, 0.16, 0.20, 0.22, 0.25, 0.15), _OPAQUE, 0.85,
     50.0, 380.0, 8700.0, 0.03, 45.0, 1000.0, 60.0, False, 1.0e6, 0.630),
    ("tin", (0.50, 0.60, 0.70, 0.72, 0.74, 0.75, 0.76, 0.77, 0.80, 0.90), _OPAQUE, 0.20,
     67.0, 228.0, 7310.0, 0.02, 40.0, 1000.0, 60.0, False, 9.0e6, 0.550),
    ("plastic", (0.05, 0.10, 0.40, 0.40, 0.40, 0.42, 0.50, 0.50, 0.35, 0.08), _OPAQUE, 0.50,
     0.25, 1500.0, 1100.0, 0.05, 20.0, 2.0, 1.0, False, 0.0, 0.095),
    ("fiberglass", (0.05, 0.10, 0.45, 0.45, 0.45, 0.46, 0.50, 0.50, 0.40, 0.10), _OPAQUE, 0.50,
     0.30, 1200.0, 1800.0, 0.08, 25.0, 3.0, 1.5, False, 0.0, 0.150),
    ("carbon_fiber", (0.04, 0.04, 0.05, 0.05, 0.05, 0.05, 0.06, 0.06, 0.07, 0.12), _OPAQUE, 0.40,
     7.0, 800.0, 1600.0, 0.05, 25.0, 300.0, 30.0, False, 1.0e4, 0.130),
    ("vinyl", (0.05, 0.08, 0.30, 0.30, 0.30, 0.32, 0.45, 0.45, 0.35, 0.08), _OPAQUE, 0.50,
     0.19, 1000.0, 1400.0, 0.05, 20.0, 2.0, 1.0, False, 0.0, 0.110),
    ("plexiglass", (0.05, 0.05, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.05),
     (0.00, 0.60, 0.92, 0.92, 0.92, 0.92, 0.92, 0.91, 0.60, 0.00), 0.05,
     0.19, 1470.0, 1180.0, 0.04, 25.0, 2.0, 1.0, False, 0.0, 0.100),
    ("pvc", (0.05, 0.10, 0.60, 0.60, 0.60, 0.60, 0.62, 0.62, 0.45, 0.08), _OPAQUE, 0.40,
     0.19, 900.0, 1400.0, 0.05, 22.0, 2.0, 1.0, False, 0.0, 0.110),
    ("nylon", (0.05, 0.10, 0.50, 0.50, 0.50, 0.52, 0.60, 0.60, 0.40, 0.10), _OPAQUE, 0.50,
     0.25, 1700.0, 1150.0, 0.05, 20.0, 2.0, 1.0, False, 0.0, 0.100),
    ("polyester", (0.05, 0.10, 0.45, 0.45, 0.45, 0.50, 0.60, 0.60, 0.45, 0.12), _OPAQUE, 0.90,
     0.05, 1300.0, 400.0, 0.30, 5.0, 1.0, 0.5, False, 0.0, 0.035),
    ("clear_glass", (0.05, 0.05, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.12),
     (0.00, 0.75, 0.90, 0.91, 0.91, 0.91, 0.90, 0.90, 0.85, 0.00), 0.02,
     1.0, 840.0, 2500.0, 0.03, 28.0, 20.0, 2.0, False, 0.0, 0.190),
    ("frosted_glass", (0.05, 0.10, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.12, 0.10),
     (0.00, 0.50, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.65, 0.00), 0.60,
     1.0, 840.0, 2500.0, 0.03, 28.0, 20.0, 2.0, False, 0.0, 0.190),
    ("one_way_mirror", (0.30, 0.50, 0.70, 0.70, 0.70, 0.70, 0.72, 0.72, 0.70, 0.40),
     (0.00, 0.05, 0.12, 0.12, 0.12, 0.12, 0.10, 0.10, 0.08, 0.00), 0.02,
     1.0, 840.0, 2500.0, 0.03, 28.0, 60.0, 8.0, False, 0.0, 0.190),
    ("mirror", (0.30, 0.80, 0.92, 0.93, 0.93, 0.93, 0.93, 0.93, 0.90, 0.12), _OPAQUE, 0.01,
     1.0, 840.0, 2500.0, 0.03, 28.0, 200.0, 20.0, False, 0.0, 0.190),
    ("ceramic_glass", (0.05, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.10),
     (0.00, 0.30, 0.80, 0.85, 0.85, 0.85, 0.85, 0.85, 0.80, 0.00), 0.05,
     1.5, 800.0, 2550.0, 0.03, 32.0, 20.0, 3.0, False, 0.0, 0.195),
    ("asphalt", (0.04, 0.05, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.15, 0.07), _OPAQUE, 0.95,
     0.75, 920.0, 2360.0, 0.05, 45.0, 30.0, 10.0, False, 0.0, 0.160),
    ("concrete", (0.10, 0.20, 0.30, 0.33, 0.36, 0.37, 0.40, 0.40, 0.42, 0.06), _OPAQUE, 0.90,
     1.4, 880.0, 2300.0, 0.03, 50.0, 40.0, 12.0, False, 0.01, 0.178),
    ("leaf_grass", (0.03, 0.04, 0.05, 0.12, 0.05, 0.25, 0.50, 0.50, 0.28, 0.03), _OPAQUE, 0.70,
     0.40, 3500.0, 700.0, 0.30, 3.0, 5.0, 0.5, False, 0.0, 0.060),
    ("dead_leaf_grass", (0.04, 0.08, 0.12, 0.18, 0.25, 0.28, 0.32, 0.34, 0.38, 0.06), _OPAQUE, 0.85,
     0.10, 1500.0, 300.0, 0.30, 3.0, 1.0, 0.3, False, 0.0, 0.025),
    ("rubber", (0.03, 0.04, 0.05, 0.05, 0.05, 0.05, 0.06, 0.06, 0.07, 0.06), _OPAQUE, 0.80,
     0.16, 2000.0, 1100.0, 0.10, 25.0, 3.0, 1.5, False, 0.0, 0.095),
    ("wood", (0.05, 0.15, 0.25, 0.35, 0.45, 0.50, 0.60, 0.62, 0.50, 0.10), _OPAQUE, 0.70,
     0.15, 1700.0, 600.0, 0.10, 25.0, 10.0, 4.0, False, 0.0, 0.050),
    ("bark", (0.04, 0.06, 0.10, 0.14, 0.20, 0.25, 0.35, 0.37, 0.35, 0.05), _OPAQUE, 0.95,
     0.12, 1700.0, 500.0, 0.15, 25.0, 10.0, 4.0, False, 0.0, 0.045),
    ("cardboard", (0.05, 0.15, 0.30, 0.40, 0.50, 0.52, 0.60, 0.60, 0.45, 0.10), _OPAQUE, 0.85,
     0.06, 1400.0, 700.0, 0.10, 12.0, 2.0, 0.5, False, 0.0, 0.060),
    ("paper", (0.10, 0.40, 0.75, 0.80, 0.82, 0.82, 0.85, 0.85, 0.60, 0.08), _OPAQUE, 0.80,
     0.05, 1340.0, 800.0, 0.08, 8.0, 2.0, 0.3, False, 0.0, 0.070),
    ("fabric", (0.05, 0.15, 0.40, 0.40, 0.40, 0.45, 0.60, 0.60, 0.45, 0.12), _OPAQUE, 0.95,
     0.05, 1300.0, 300.0, 0.40, 5.0, 1.0, 0.3, False, 0.0, 0.026),
    ("skin", (0.03, 0.08, 0.30, 0.33, 0.50, 0.55, 0.60, 0.58, 0.10, 0.02), _OPAQUE, 0.60,
     0.37, 3470.0, 1100.0, 0.05, 30.0, 200.0, 3.0, False, 0.5, 0.090),
    ("fur_hair", (0.03, 0.06, 0.10, 0.12, 0.15, 0.20, 0.30, 0.32, 0.30, 0.05), _OPAQUE, 0.95,
     0.04, 1300.0, 200.0, 0.40, 3.0, 1.0, 0.3, False, 0.0, 0.017),
    ("leather", (0.04, 0.08, 0.15, 0.18, 0.25, 0.30, 0.45, 0.47, 0.40, 0.06), _OPAQUE, 0.70,
     0.16, 1500.0, 900.0, 0.10, 15.0, 3.0, 1.0, False, 0.0, 0.078),
    ("marble", (0.20, 0.40, 0.70, 0.72, 0.74, 0.74, 0.75, 0.75, 0.70, 0.07), _OPAQUE, 0.20,
     2.8, 880.0, 2700.0, 0.01, 50.0, 40.0, 10.0, False, 0.0, 0.200),
    ("brick", (0.05, 0.10, 0.15, 0.20, 0.35, 0.38, 0.42, 0.43, 0.45, 0.07), _OPAQUE, 0.90,
     0.70, 840.0, 1900.0, 0.03, 45.0, 30.0, 8.0, False, 0.0, 0.140),
    ("stone", (0.08, 0.15, 0.25, 0.28, 0.30, 0.31, 0.33, 0.33, 0.35, 0.07), _OPAQUE, 0.80,
     2.5, 800.0, 2600.0, 0.02, 50.0, 40.0, 10.0, False, 0.0, 0.200),
    ("gravel", (0.07, 0.12, 0.20, 0.23, 0.26, 0.27, 0.30, 0.30, 0.32, 0.07), _OPAQUE, 0.95,
     0.70, 800.0, 1700.0, 0.25, 30.0, 25.0, 6.0, False, 0.0, 0.130),
    ("dirt", (0.04, 0.08, 0.12, 0.17, 0.22, 0.25, 0.30, 0.31, 0.35, 0.07), _OPAQUE, 0.95,
     0.50, 800.0, 1500.0, 0.20, 30.0, 30.0, 6.0, False, 0.001, 0.115),
    ("mud", (0.03, 0.05, 0.08, 0.10, 0.13, 0.14, 0.15, 0.14, 0.06, 0.04), _OPAQUE, 0.70,
     1.2, 2500.0, 1800.0, 0.10, 35.0, 100.0, 10.0, False, 0.05, 0.140),
    ("water", (0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02),
     (0.10, 0.80, 0.95, 0.94, 0.85, 0.80, 0.60, 0.40, 0.00, 0.00), 0.02,
     0.60, 4186.0, 1000.0, 0.01, 30.0, 300.0, 10.0, False, 0.05, 0.086),
    ("salt_water", (0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02),
     (0.10, 0.75, 0.93, 0.92, 0.83, 0.78, 0.58, 0.38, 0.00, 0.00), 0.02,
     0.60, 3990.0, 1025.0, 0.01, 30.0, 1000.0, 30.0, False, 4.8, 0.088),
    ("snow", (0.90, 0.92, 0.95, 0.95, 0.93, 0.90, 0.85, 0.80, 0.10, 0.02), _OPAQUE, 0.90,
     0.15, 2090.0, 300.0, 0.60, 10.0, 2.0, 1.0, False, 0.0, 0.026),
    ("ice", (0.05, 0.05, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.03, 0.02),
     (0.10, 0.70, 0.90, 0.90, 0.85, 0.80, 0.70, 0.60, 0.05, 0.00), 0.05,
     2.2, 2090.0, 917.0, 0.02, 30.0, 5.0, 2.0, False, 0.0, 0.079),
    ("calibration_lambertian", (0.50,) * NUM_BANDS, _OPAQUE, 1.00,
     0.25, 1000.0, 1500.0, 0.05, 20.0, 2.0, 1.0, False, 0.0, 0.100),
)  # fmt: skip

_DEFAULT_TEMPERATURES_K = {"skin": 307.15, "snow": 271.15, "ice": 271.15}

BASE_MATERIAL_NAMES: tuple[str, ...] = tuple(row[0] for row in _BASE_TABLE)
"""SimReady non-visual base material names ordered by their ``base.csv`` index."""

# Mapping: `MaterialProperties` field name -> (USD attribute name, Sdf value type name, is per-band array).
USD_ATTRIBUTE_NAMES: dict[str, tuple[str, str, bool]] = {
    "reflectance": ("isaac:spectral:reflectance", "FloatArray", True),
    "transmittance": ("isaac:spectral:transmittance", "FloatArray", True),
    "emissivity": ("isaac:spectral:emissivity", "FloatArray", True),
    "roughness": ("isaac:spectral:roughness", "Float", False),
    "fluorescence_yield": ("isaac:spectral:fluorescenceYield", "Float", False),
    "fluorescence_src_band": ("isaac:spectral:fluorescenceSrcBand", "Int", False),
    "fluorescence_dst_band": ("isaac:spectral:fluorescenceDstBand", "Int", False),
    "temperature_k": ("isaac:thermal:temperatureK", "Float", False),
    "conductivity": ("isaac:thermal:conductivity", "Float", False),
    "heat_capacity": ("isaac:thermal:heatCapacity", "Float", False),
    "density": ("isaac:thermal:density", "Float", False),
    "heat_generation_w": ("isaac:thermal:heatGenerationW", "Float", False),
    "acoustic_absorption": ("isaac:acoustic:absorption", "Float", False),
    "acoustic_transmission_loss_db": ("isaac:acoustic:transmissionLossDb", "Float", False),
    "acoustic_scattering": ("isaac:acoustic:scattering", "Float", False),
    "rf_attenuation_db_per_m": ("isaac:rf:attenuationDbPerMeter", "Float", False),
    "rf_wall_loss_db": ("isaac:rf:wallLossDb", "Float", False),
    "is_ferrous": ("isaac:rf:isFerrous", "Bool", False),
    "conductivity_s": ("isaac:rf:conductivityS", "Float", False),
    "linear_attenuation_mu": ("isaac:radiation:linearAttenuationMu", "Float", False),
    "activity_bq": ("isaac:radiation:activityBq", "Float", False),
}
"""USD attribute name, value type, and array flag for each overridable material property."""


def _create_base_material(row: tuple[Any, ...]) -> MaterialProperties:
    """Create the material properties of a row of the base material table.

    Args:
        row: Row of the base material table.

    Returns:
        Material properties.
    """
    name, reflectance, transmittance, roughness = row[:4]
    conductivity, heat_capacity, density, absorption, transmission_loss = row[4:9]
    rf_attenuation, rf_wall_loss, is_ferrous, conductivity_s, attenuation_mu = row[9:]
    return MaterialProperties(
        name=name,
        reflectance=np.array(reflectance, dtype=np.float32),
        transmittance=np.array(transmittance, dtype=np.float32),
        roughness=roughness,
        temperature_k=_DEFAULT_TEMPERATURES_K.get(name, AMBIENT_TEMPERATURE_K),
        conductivity=conductivity,
        heat_capacity=heat_capacity,
        density=density,
        acoustic_absorption=absorption,
        acoustic_transmission_loss_db=transmission_loss,
        acoustic_scattering=float(np.clip(0.1 + 0.6 * roughness, 0.0, 1.0)),
        rf_attenuation_db_per_m=rf_attenuation,
        rf_wall_loss_db=rf_wall_loss,
        is_ferrous=is_ferrous,
        conductivity_s=conductivity_s,
        linear_attenuation_mu=attenuation_mu,
    )


class MaterialRegistry:
    """Registry of material properties addressed by integer material id.

    The first entries are the SimReady non-visual base materials, so the material id of a base material equals
    its ``base.csv`` index. Custom materials are appended after them.
    """

    def __init__(self) -> None:
        self._materials: list[MaterialProperties] = [_create_base_material(row) for row in _BASE_TABLE]
        self._ids_by_name: dict[str, int] = {material.name: i for i, material in enumerate(self._materials)}
        self._ids_by_key: dict[tuple, int] = {}
        self._version = 0

    def __len__(self) -> int:
        return len(self._materials)

    @property
    def version(self) -> int:
        """Counter incremented every time a material is added or modified."""
        return self._version

    def get_id(self, name: str) -> int:
        """Get the material id of a named material.

        Args:
            name: Material name (case-insensitive for the base materials).

        Returns:
            Material id.

        Raises:
            KeyError: If no material with the given name is registered.
        """
        if name in self._ids_by_name:
            return self._ids_by_name[name]
        lowered = name.lower()
        for known, material_id in self._ids_by_name.items():
            if known.lower() == lowered:
                return material_id
        raise KeyError(f"Unknown material '{name}'")

    def get(self, material: str | int) -> MaterialProperties:
        """Get the properties of a material.

        Args:
            material: Material name or id.

        Returns:
            Material properties. Call :py:meth:`add_material` to register a modified copy.
        """
        material_id = self.get_id(material) if isinstance(material, str) else int(material)
        return self._materials[material_id]

    def add_material(self, properties: MaterialProperties) -> int:
        """Register a custom material.

        Args:
            properties: Material properties. If the name is already registered a unique suffix is appended.

        Returns:
            Material id of the new material.
        """
        name = properties.name
        suffix = 1
        while name in self._ids_by_name:
            name = f"{properties.name}_{suffix}"
            suffix += 1
        if name != properties.name:
            properties = properties.replace(name=name)
        self._materials.append(properties)
        self._ids_by_name[name] = len(self._materials) - 1
        self._version += 1
        return len(self._materials) - 1

    def add_variant(self, base: str | int, **overrides: Any) -> int:
        """Register (or reuse) a variant of an existing material with some properties overridden.

        Identical variants of the same base material share one material id.

        Args:
            base: Name or id of the material to derive from.
            **overrides: Properties to override, keyed by :class:`MaterialProperties` field name.

        Returns:
            Material id of the variant, or of the base material if there are no overrides.
        """
        base_id = self.get_id(base) if isinstance(base, str) else int(base)
        if not overrides:
            return base_id
        key = (base_id, tuple(sorted((name, _freeze(value)) for name, value in overrides.items())))
        if key not in self._ids_by_key:
            base_properties = self._materials[base_id]
            variant = base_properties.replace(name=f"{base_properties.name}_variant", **overrides)
            self._ids_by_key[key] = self.add_material(variant)
        return self._ids_by_key[key]

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Pack all materials into contiguous arrays indexed by material id.

        Returns:
            Dictionary of arrays keyed by :class:`MaterialProperties` field name. Per-band properties have
            shape ``(N, NUM_BANDS)``; scalar properties have shape ``(N,)``.
        """
        arrays: dict[str, np.ndarray] = {}
        for item in dataclasses.fields(MaterialProperties):
            if item.name == "name":
                continue
            values = [getattr(material, item.name) for material in self._materials]
            if item.name in ("fluorescence_src_band", "fluorescence_dst_band"):
                arrays[item.name] = np.asarray(values, dtype=np.int32)
            elif item.name == "is_ferrous":
                arrays[item.name] = np.asarray(values, dtype=np.int32)
            else:
                arrays[item.name] = np.asarray(values, dtype=np.float32)
        return arrays


def _freeze(value: Any) -> Any:
    """Convert a property value into a hashable representation.

    Args:
        value: Scalar or array-like value.

    Returns:
        Hashable value.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(round(float(item), 6) for item in np.asarray(value).ravel())
    return value


def resolve_prim_material(prim: Any, registry: MaterialRegistry) -> int:
    """Resolve the material id of a USD prim from its SimReady base token and ``isaac:*`` attribute overrides.

    The base material is read from the ``omni:simready:nonvisual:base`` attribute of the prim or of its bound
    material. ``isaac:*`` overrides authored on the bound material are applied first and overrides authored on
    the prim itself take precedence.

    .. warning::

        This function reads USD attributes. Call it when the scene is (re)built, never during a physics step.

    Args:
        prim: USD prim (``Usd.Prim``) of the geometry.
        registry: Registry in which the resolved material is registered.

    Returns:
        Material id.
    """
    from pxr import UsdShade

    material_prim = None
    if prim.HasAPI(UsdShade.MaterialBindingAPI) or prim.HasRelationship("material:binding"):
        bound_material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if bound_material:
            material_prim = bound_material.GetPrim()

    base = "none"
    overrides: dict[str, Any] = {}
    for source in (material_prim, prim):
        if source is None or not source.IsValid():
            continue
        base_attribute = source.GetAttribute(NON_VISUAL_BASE_ATTRIBUTE)
        if base_attribute and base_attribute.HasAuthoredValue():
            base = str(base_attribute.Get())
        for name, (attribute_name, _, is_band_array) in USD_ATTRIBUTE_NAMES.items():
            attribute = source.GetAttribute(attribute_name)
            if not attribute or not attribute.HasAuthoredValue():
                continue
            value = attribute.Get()
            if is_band_array:
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (NUM_BANDS,):
                    _log_warn(f"Ignoring '{attribute_name}' on {source.GetPath()}: expected {NUM_BANDS} values")
                    continue
            overrides[name] = value
    try:
        base_id = registry.get_id(base)
    except KeyError:
        _log_warn(f"Unknown non-visual base material '{base}' on {prim.GetPath()}, using 'none'")
        base_id = 0
    return registry.add_variant(base_id, **overrides)


def write_material_overrides(prim: Any, *, base: str | None = None, **overrides: Any) -> None:
    """Author the SimReady base token and/or ``isaac:*`` material override attributes on a USD prim.

    Args:
        prim: USD prim (``Usd.Prim``) to author the attributes on (geometry or material prim).
        base: SimReady non-visual base material token. Not authored if ``None``.
        **overrides: Property values keyed by :class:`MaterialProperties` field name.

    Raises:
        KeyError: If an override is not an overridable material property.
    """
    from pxr import Sdf

    if base is not None:
        prim.CreateAttribute(NON_VISUAL_BASE_ATTRIBUTE, Sdf.ValueTypeNames.Token).Set(base)
    for name, value in overrides.items():
        if name not in USD_ATTRIBUTE_NAMES:
            raise KeyError(f"'{name}' is not an overridable material property")
        attribute_name, type_name, is_band_array = USD_ATTRIBUTE_NAMES[name]
        if is_band_array:
            value = [float(item) for item in _as_band_array(value, name)]
        prim.CreateAttribute(attribute_name, getattr(Sdf.ValueTypeNames, type_name)).Set(value)


def _log_warn(message: str) -> None:
    """Log a warning through Carbonite when available.

    Args:
        message: Warning message.
    """
    try:
        import carb
    except ImportError:
        import warnings

        warnings.warn(message, stacklevel=2)
    else:
        carb.log_warn(message)
