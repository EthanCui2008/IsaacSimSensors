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

"""Multi-band light specifications, presets, and USD authoring.

A multi-band light is a standard ``UsdLux`` light with additional ``isaac:spectral:*`` attributes, so existing
lights and renderers are unaffected. This module depends on NumPy only; ``pxr`` is imported lazily by the
functions that author a stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from isaacsim.sensors.experimental.multiphysics_core import (
    LIGHT_ATTRIBUTE_NAMES,
    NUM_BANDS,
    SOLAR_AM15_BAND_IRRADIANCE,
    Band,
    WarpSceneCache,
    compute_blackbody_band_power,
)

__all__ = [
    "MultiBandLightSpec",
    "add_light_to_cache",
    "author_multi_band_light",
    "create_blackbody_heat_lamp_spec",
    "create_ir_beacon_spec",
    "create_nir_illuminator_spec",
    "create_solar_spec",
    "create_swir_illuminator_spec",
    "create_uva_blacklight_spec",
    "create_uvc_lamp_spec",
]


@dataclass
class MultiBandLightSpec:
    """Specification of a multi-band light."""

    band_power: np.ndarray = field(default_factory=lambda: np.zeros(NUM_BANDS, dtype=np.float32))
    """Power per band (shape ``(NUM_BANDS,)``): Watts for point, spot, and area lights; irradiance in W / m^2
    for distant and dome lights."""
    light_type: str = "SphereLight"
    """``UsdLux`` prim type: ``SphereLight``, ``RectLight``, ``DiskLight``, ``CylinderLight``, ``DistantLight``,
    or ``DomeLight``."""
    light_model: str = "point"
    """Emission model: ``point``, ``spot``, ``area``, ``distant``, or ``dome``."""
    cone_angle_deg: float = 90.0
    """Half-angle of the emission cone of spot lights in degrees."""
    cone_softness: float = 0.0
    """Fraction of the cone (from the edge inwards) over which the intensity falls off."""
    modulation_hz: float = 0.0
    """Carrier frequency in Hz (``0`` for an unmodulated light)."""
    beacon_id: int = 0
    """Digital beacon code transmitted by the light."""
    visible_intensity: float = 0.0
    """``inputs:intensity`` authored on the ``UsdLux`` light, that is its brightness in RGB renders."""

    def __post_init__(self) -> None:
        self.band_power = np.asarray(self.band_power, dtype=np.float32)
        if self.band_power.shape != (NUM_BANDS,):
            raise ValueError(f"'band_power' must have {NUM_BANDS} values, got shape {self.band_power.shape}")


def _create_single_band_power(band: Band, power: float) -> np.ndarray:
    """Create a band power array with power in a single band.

    Args:
        band: Band index.
        power: Power in the band.

    Returns:
        Band power (shape ``(NUM_BANDS,)``).
    """
    band_power = np.zeros(NUM_BANDS, dtype=np.float32)
    band_power[int(band)] = power
    return band_power


def create_solar_spec(irradiance_scale: float = 1.0, visible_intensity: float = 3000.0) -> MultiBandLightSpec:
    """Create the specification of sunlight (AM1.5 spectrum from UV-A to LWIR) as a distant light.

    Args:
        irradiance_scale: Scale applied to the clear-sky sea-level band irradiance.
        visible_intensity: Brightness of the light in RGB renders.

    Returns:
        Light specification.
    """
    return MultiBandLightSpec(
        band_power=SOLAR_AM15_BAND_IRRADIANCE * irradiance_scale,
        light_type="DistantLight",
        light_model="distant",
        visible_intensity=visible_intensity,
    )


def create_uvc_lamp_spec(power_w: float = 10.0) -> MultiBandLightSpec:
    """Create the specification of a 254 nm germicidal lamp or arc source.

    Args:
        power_w: Radiant UV-C power in Watts.

    Returns:
        Light specification.
    """
    return MultiBandLightSpec(band_power=_create_single_band_power(Band.UV_C, power_w))


def create_uva_blacklight_spec(power_w: float = 5.0, visible_leak: float = 0.02) -> MultiBandLightSpec:
    """Create the specification of a 365 nm blacklight used to excite fluorescence.

    Args:
        power_w: Radiant UV-A power in Watts.
        visible_leak: Fraction of the UV-A power emitted as visible violet-blue light.

    Returns:
        Light specification.
    """
    band_power = _create_single_band_power(Band.UV_A, power_w)
    band_power[int(Band.VIS_B)] = power_w * visible_leak
    return MultiBandLightSpec(band_power=band_power)


def create_nir_illuminator_spec(
    wavelength_nm: int = 850, power_w: float = 2.0, cone_angle_deg: float = 30.0, red_glow: bool | None = None
) -> MultiBandLightSpec:
    """Create the specification of a near-infrared night-vision illuminator spotlight.

    Args:
        wavelength_nm: Emission wavelength, ``850`` or ``940``.
        power_w: Radiant power in Watts.
        cone_angle_deg: Half-angle of the beam in degrees.
        red_glow: Whether a faint visible red glow is emitted. Defaults to true for 850 nm (whose emitters glow
            faintly) and false for 940 nm (covert).

    Returns:
        Light specification.

    Raises:
        ValueError: If the wavelength is not ``850`` or ``940``.
    """
    if wavelength_nm not in (850, 940):
        raise ValueError(f"'wavelength_nm' must be 850 or 940, got {wavelength_nm}")
    band_power = _create_single_band_power(Band.NIR_850 if wavelength_nm == 850 else Band.NIR_940, power_w)
    if red_glow if red_glow is not None else wavelength_nm == 850:
        band_power[int(Band.VIS_R)] = power_w * 1.0e-3
    return MultiBandLightSpec(
        band_power=band_power,
        light_type="DiskLight",
        light_model="spot",
        cone_angle_deg=cone_angle_deg,
        cone_softness=0.2,
    )


def create_ir_beacon_spec(
    beacon_id: int = 0, power_w: float = 0.1, modulation_hz: float = 38000.0, cone_angle_deg: float = 60.0
) -> MultiBandLightSpec:
    """Create the specification of a modulated 940 nm infrared beacon (remote-control style emitter).

    Args:
        beacon_id: Digital code transmitted by the beacon.
        power_w: Radiant power in Watts.
        modulation_hz: Carrier frequency in Hz.
        cone_angle_deg: Half-angle of the beam in degrees.

    Returns:
        Light specification.
    """
    return MultiBandLightSpec(
        band_power=_create_single_band_power(Band.NIR_940, power_w),
        light_type="SphereLight",
        light_model="spot",
        cone_angle_deg=cone_angle_deg,
        cone_softness=0.3,
        modulation_hz=modulation_hz,
        beacon_id=beacon_id,
    )


def create_swir_illuminator_spec(power_w: float = 1.0, cone_angle_deg: float = 30.0) -> MultiBandLightSpec:
    """Create the specification of a 1550 nm short-wave infrared illuminator spotlight.

    Args:
        power_w: Radiant power in Watts.
        cone_angle_deg: Half-angle of the beam in degrees.

    Returns:
        Light specification.
    """
    return MultiBandLightSpec(
        band_power=_create_single_band_power(Band.SWIR_1550, power_w),
        light_type="DiskLight",
        light_model="spot",
        cone_angle_deg=cone_angle_deg,
        cone_softness=0.2,
    )


def create_blackbody_heat_lamp_spec(
    temperature_k: float = 1200.0, area_m2: float = 0.01, emissivity: float = 0.9
) -> MultiBandLightSpec:
    """Create the specification of a thermal radiator whose band power follows Planck's law.

    Args:
        temperature_k: Temperature of the radiating element in Kelvin.
        area_m2: Radiating surface area in m^2.
        emissivity: Emissivity of the radiating element.

    Returns:
        Light specification.
    """
    return MultiBandLightSpec(band_power=compute_blackbody_band_power(temperature_k, area_m2, emissivity))


def author_multi_band_light(stage: Any, path: str, spec: MultiBandLightSpec) -> Any:
    """Define (or update) a ``UsdLux`` light prim and author the multi-band attributes on it.

    Args:
        stage: USD stage (``Usd.Stage``).
        path: Path of the light prim. An existing light prim is reused whatever its type.
        spec: Light specification.

    Returns:
        The light prim (``Usd.Prim``).

    Raises:
        ValueError: If the prim exists and is not a ``UsdLux`` light.
    """
    from pxr import Sdf, UsdLux

    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        prim = stage.DefinePrim(path, spec.light_type)
    if not prim.HasAPI(UsdLux.LightAPI):
        raise ValueError(f"Prim at {path} is not a UsdLux light")
    UsdLux.LightAPI(prim).CreateIntensityAttr().Set(float(spec.visible_intensity))
    if spec.light_model == "spot":
        shaping = UsdLux.ShapingAPI.Apply(prim)
        shaping.CreateShapingConeAngleAttr().Set(float(spec.cone_angle_deg))
        shaping.CreateShapingConeSoftnessAttr().Set(float(spec.cone_softness))
    prim.CreateAttribute(LIGHT_ATTRIBUTE_NAMES["band_power"], Sdf.ValueTypeNames.FloatArray).Set(
        [float(value) for value in spec.band_power]
    )
    prim.CreateAttribute(LIGHT_ATTRIBUTE_NAMES["light_model"], Sdf.ValueTypeNames.Token).Set(spec.light_model)
    prim.CreateAttribute(LIGHT_ATTRIBUTE_NAMES["modulation_hz"], Sdf.ValueTypeNames.Float).Set(
        float(spec.modulation_hz)
    )
    prim.CreateAttribute(LIGHT_ATTRIBUTE_NAMES["beacon_id"], Sdf.ValueTypeNames.UInt).Set(int(spec.beacon_id))
    return prim


def add_light_to_cache(
    cache: WarpSceneCache,
    spec: MultiBandLightSpec,
    *,
    position: list | np.ndarray | None = None,
    direction: list | np.ndarray | None = None,
    name: str | None = None,
) -> int:
    """Add a multi-band light to a scene cache directly, without a USD stage.

    Args:
        cache: Scene cache.
        spec: Light specification.
        position: Position of the light in meters (shape ``(3,)``).
        direction: Emission axis (shape ``(3,)``). For distant lights it is the direction in which the light
            travels. Defaults to ``-Z``.
        name: Light name.

    Returns:
        Light id, or ``-1`` for dome lights.
    """
    return cache.add_light_raw(
        spec.band_power,
        model=spec.light_model,
        position=position,
        direction=direction,
        cone_angle_deg=spec.cone_angle_deg,
        cone_softness=spec.cone_softness,
        modulation_hz=spec.modulation_hz,
        beacon_id=spec.beacon_id,
        name=name,
    )
