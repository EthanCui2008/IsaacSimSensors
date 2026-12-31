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

"""Fixed 10-band spectral representation shared by multi-band lights, materials, and sensors.

Every spectral quantity (light band power, material reflectance/transmittance/emissivity, sensor response) is a
``float32[NUM_BANDS]`` array indexed by :class:`Band`. The module also provides band-integrated Planck blackbody
functions and standard source spectra. It depends only on NumPy so that it can be used without Kit.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

__all__ = [
    "AMBIENT_TEMPERATURE_K",
    "BAND_NAMES",
    "BAND_WAVELENGTHS_M",
    "NUM_BANDS",
    "PLANCK_LUT_T_MAX_K",
    "PLANCK_LUT_T_STEP_K",
    "SOLAR_AM15_BAND_IRRADIANCE",
    "STEFAN_BOLTZMANN",
    "Band",
    "compute_band_mask",
    "compute_blackbody_band_fractions",
    "compute_blackbody_band_power",
    "compute_planck_band_radiance",
    "compute_planck_lut",
    "compute_temperature_from_lwir_radiance",
    "planck_lwir_radiance",
]

NUM_BANDS = 10
"""Number of spectral bands of the fixed spectral representation."""

STEFAN_BOLTZMANN = 5.670374419e-8
"""Stefan-Boltzmann constant (W / m^2 / K^4)."""

AMBIENT_TEMPERATURE_K = 293.15
"""Default ambient temperature (K)."""

PLANCK_LUT_T_STEP_K = 1.0
"""Temperature step of the band radiance look-up table (K)."""

PLANCK_LUT_T_MAX_K = 3500.0
"""Maximum temperature covered by the band radiance look-up table (K)."""

_PLANCK_H = 6.62607015e-34
_LIGHT_SPEED = 2.99792458e8
_BOLTZMANN = 1.380649e-23


class Band(IntEnum):
    """Indices of the fixed spectral bands."""

    UV_C = 0
    """200-280 nm. Germicidal lamps, arcs, and flames. Blocked by glass."""
    UV_A = 1
    """315-400 nm. Blacklights and solar UV. Excites fluorescence."""
    VIS_B = 2
    """450-495 nm. Visible blue."""
    VIS_G = 3
    """495-570 nm. Visible green."""
    VIS_R = 4
    """620-700 nm. Visible red (chlorophyll absorption band)."""
    RED_EDGE = 5
    """700-740 nm. Vegetation red edge."""
    NIR_850 = 6
    """820-880 nm. Night-vision illuminators and the NDVI near-infrared band."""
    NIR_940 = 7
    """910-970 nm. Covert illuminators, IR remote beacons, and time-of-flight emitters."""
    SWIR_1550 = 8
    """1400-1700 nm. InGaAs short-wave infrared. Strongly absorbed by water."""
    LWIR = 9
    """8-14 um. Thermal imaging band."""


BAND_NAMES: tuple[str, ...] = tuple(band.name for band in Band)
"""Band names ordered by band index."""

BAND_WAVELENGTHS_M: np.ndarray = np.array(
    [
        [200e-9, 280e-9],
        [315e-9, 400e-9],
        [450e-9, 495e-9],
        [495e-9, 570e-9],
        [620e-9, 700e-9],
        [700e-9, 740e-9],
        [820e-9, 880e-9],
        [910e-9, 970e-9],
        [1400e-9, 1700e-9],
        [8e-6, 14e-6],
    ],
    dtype=np.float64,
)
"""Lower and upper wavelength of each band in meters (shape ``(NUM_BANDS, 2)``)."""

SOLAR_AM15_BAND_IRRADIANCE: np.ndarray = np.array(
    [0.0, 46.0, 68.0, 112.0, 112.0, 50.0, 60.0, 30.0, 55.0, 1.0], dtype=np.float32
)
"""Approximate band irradiance of direct plus diffuse AM1.5 sunlight at sea level (W / m^2 per band)."""

_INTEGRATION_SAMPLES = 256


def compute_band_mask(bands: Band | int | list[Band | int] | tuple[Band | int, ...]) -> np.ndarray:
    """Compute a 0/1 band mask.

    Args:
        bands: Band index or indices to enable.

    Returns:
        Mask with ones for the enabled bands (shape ``(NUM_BANDS,)``).

    Raises:
        ValueError: If a band index is out of range.
    """
    mask = np.zeros(NUM_BANDS, dtype=np.float32)
    for band in np.atleast_1d(np.asarray(bands, dtype=np.int64)):
        if not 0 <= band < NUM_BANDS:
            raise ValueError(f"Band index {band} is out of range [0, {NUM_BANDS})")
        mask[band] = 1.0
    return mask


def compute_planck_band_radiance(
    temperature_k: float | np.ndarray, wavelength_min_m: float, wavelength_max_m: float
) -> np.ndarray:
    """Compute the blackbody radiance integrated over a wavelength interval.

    Args:
        temperature_k: Blackbody temperature(s) in Kelvin.
        wavelength_min_m: Lower wavelength of the interval in meters.
        wavelength_max_m: Upper wavelength of the interval in meters.

    Returns:
        Band-integrated radiance in W / m^2 / sr, with the shape of ``temperature_k``.
    """
    temperature = np.atleast_1d(np.asarray(temperature_k, dtype=np.float64))
    wavelengths = np.linspace(wavelength_min_m, wavelength_max_m, _INTEGRATION_SAMPLES)
    safe_temperature = np.maximum(temperature, 1e-3)[..., None]
    exponent = np.minimum((_PLANCK_H * _LIGHT_SPEED) / (wavelengths * _BOLTZMANN * safe_temperature), 700.0)
    spectral = (2.0 * _PLANCK_H * _LIGHT_SPEED**2) / (wavelengths**5 * np.expm1(exponent))
    # Trapezoidal rule (written out because the NumPy function name differs between NumPy 1.x and 2.x).
    radiance = np.sum(0.5 * (spectral[..., 1:] + spectral[..., :-1]) * np.diff(wavelengths), axis=-1)
    radiance = np.where(temperature > 1e-3, radiance, 0.0)
    return radiance.reshape(np.shape(temperature_k))


def planck_lwir_radiance(temperature_k: float | np.ndarray) -> np.ndarray:
    """Compute the blackbody radiance integrated over the LWIR band (8-14 um).

    Args:
        temperature_k: Blackbody temperature(s) in Kelvin.

    Returns:
        LWIR band radiance in W / m^2 / sr, with the shape of ``temperature_k``.
    """
    low, high = BAND_WAVELENGTHS_M[Band.LWIR]
    return compute_planck_band_radiance(temperature_k, low, high)


def compute_planck_lut(
    temperature_step_k: float = PLANCK_LUT_T_STEP_K, temperature_max_k: float = PLANCK_LUT_T_MAX_K
) -> np.ndarray:
    """Compute the look-up table of blackbody band radiance for all bands.

    Row ``i`` holds the band radiance of a blackbody at ``i * temperature_step_k`` Kelvin.

    Args:
        temperature_step_k: Temperature step between rows in Kelvin.
        temperature_max_k: Maximum temperature covered by the table in Kelvin.

    Returns:
        Band radiance in W / m^2 / sr (shape ``(M, NUM_BANDS)``, ``float32``).
    """
    temperatures = np.arange(0.0, temperature_max_k + temperature_step_k, temperature_step_k)
    lut = np.zeros((temperatures.shape[0], NUM_BANDS), dtype=np.float64)
    for band in range(NUM_BANDS):
        low, high = BAND_WAVELENGTHS_M[band]
        lut[:, band] = compute_planck_band_radiance(temperatures, low, high)
    return lut.astype(np.float32)


def compute_temperature_from_lwir_radiance(radiance: float | np.ndarray) -> np.ndarray:
    """Compute the blackbody (apparent) temperature that produces a given LWIR band radiance.

    Args:
        radiance: LWIR band radiance in W / m^2 / sr.

    Returns:
        Apparent temperature in Kelvin, with the shape of ``radiance``.
    """
    temperatures, lwir = _get_lwir_inverse_table()
    return np.interp(np.asarray(radiance, dtype=np.float64), lwir, temperatures)


def compute_blackbody_band_fractions(temperature_k: float) -> np.ndarray:
    """Compute the fraction of the total blackbody emission that falls in each band.

    Args:
        temperature_k: Blackbody temperature in Kelvin.

    Returns:
        Fraction of ``sigma * T^4`` emitted in each band (shape ``(NUM_BANDS,)``).
    """
    exitance = np.array(
        [np.pi * float(compute_planck_band_radiance(temperature_k, low, high)) for low, high in BAND_WAVELENGTHS_M]
    )
    total = STEFAN_BOLTZMANN * float(temperature_k) ** 4
    return (exitance / total).astype(np.float32) if total > 0.0 else np.zeros(NUM_BANDS, dtype=np.float32)


def compute_blackbody_band_power(temperature_k: float, area_m2: float, emissivity: float = 1.0) -> np.ndarray:
    """Compute the power radiated in each band by a gray body of the given temperature and area.

    Args:
        temperature_k: Surface temperature in Kelvin.
        area_m2: Radiating surface area in square meters.
        emissivity: Gray-body emissivity.

    Returns:
        Radiated power per band in Watts (shape ``(NUM_BANDS,)``).
    """
    total_power = emissivity * STEFAN_BOLTZMANN * float(temperature_k) ** 4 * area_m2
    return (compute_blackbody_band_fractions(temperature_k) * total_power).astype(np.float32)


_lwir_inverse_table: tuple[np.ndarray, np.ndarray] | None = None


def _get_lwir_inverse_table() -> tuple[np.ndarray, np.ndarray]:
    """Get the cached (temperature, LWIR radiance) table used to invert the LWIR Planck function.

    Returns:
        Temperatures in Kelvin and the matching LWIR band radiance.
    """
    global _lwir_inverse_table
    if _lwir_inverse_table is None:
        temperatures = np.arange(1.0, PLANCK_LUT_T_MAX_K + 1.0, 1.0)
        _lwir_inverse_table = (temperatures, planck_lwir_radiance(temperatures))
    return _lwir_inverse_table
