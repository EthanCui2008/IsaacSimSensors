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

"""Single-element spectral detectors: UV sensors, ambient light and spectral sensors, and IR beacon receivers.

A photodiode measures the cosine-weighted band irradiance arriving within its field of view. The direct light of
each emitter is evaluated analytically (one shadow ray per emitter with power in an observed band) and the light
arriving from the scene is integrated with a few rays.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import warp as wp
from isaacsim.sensors.experimental.multiphysics_core import (
    NUM_BANDS,
    Band,
    WarpSceneCache,
    compute_band_mask,
    launch_irradiance,
    launch_light_irradiance,
    vec10,
)

from .sensor_model import SensorModel

__all__ = ["IRBeaconReceiver", "SpectralColorSensor", "SpectralPhotodiode", "UVSensor"]

# Luminous efficacy (lm / W) of the irradiance in each band, from the photopic curve averaged over the band.
# The factor 1.35 compensates for the 570-620 nm gap between the green and red bands under broadband light.
_LUX_PER_BAND = 683.0 * 1.35 * np.array([0.0, 0.0, 0.10, 0.80, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0])
# Photosynthetic photon flux (umol / J) of the visible bands, compensated for the 400-450 and 570-620 nm gaps.
_PAR_PER_BAND = 4.57 * 1.5 * np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
# UV-A irradiance (W / m^2) per unit of UV index under sunlight.
_UVA_PER_UV_INDEX = 4.6


@wp.kernel
def beacon_decode_kernel(
    light_irradiance: wp.array2d(dtype=wp.float32),
    modulation_hz: wp.array(dtype=wp.float32),
    beacon_id: wp.array(dtype=wp.int32),
    num_lights: int,
    carrier_hz: float,
    bandwidth_hz: float,
    threshold: float,
    saturation: float,
    out_detected: wp.array(dtype=wp.int32),
    out_beacon_id: wp.array(dtype=wp.int32),
    out_irradiance: wp.array(dtype=wp.float32),
):
    """Find the strongest emitter modulated at the carrier frequency of a demodulating IR receiver.

    Unmodulated in-band light (for example sunlight) desensitizes the receiver.
    """
    tid = wp.tid()
    best = float(0.0)
    best_id = int(0)
    unmodulated = float(0.0)
    for light in range(num_lights):
        value = light_irradiance[tid, light]
        if wp.abs(modulation_hz[light] - carrier_hz) <= bandwidth_hz:
            if value > best:
                best = value
                best_id = beacon_id[light]
        else:
            unmodulated = unmodulated + value
    effective_threshold = threshold * (1.0 + unmodulated / saturation)
    if best >= effective_threshold:
        out_detected[tid] = 1
        out_beacon_id[tid] = best_id
    else:
        out_detected[tid] = 0
        out_beacon_id[tid] = -1
    out_irradiance[tid] = best


class SpectralPhotodiode(SensorModel):
    """Flat detector that measures the band irradiance within a conical field of view.

    The detector faces the ``+X`` axis of the sensor frame.

    Args:
        bands: Band or bands observed by the detector. Defaults to all bands.
        half_fov_deg: Half-angle of the field of view in degrees.
        num_samples: Number of rays used to integrate the light arriving from the scene (reflections, thermal
            emission, ambient). ``0`` measures only the direct light of the emitters.
        noise_fraction: Standard deviation of the multiplicative noise, as a fraction of the reading.
        update_rate_hz: Output rate in Hz (``0`` measures on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        bands: Band | int | list[Band | int] | None = None,
        half_fov_deg: float = 60.0,
        num_samples: int = 16,
        noise_fraction: float = 0.0,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(update_rate_hz=update_rate_hz, seed=seed)
        self.sensor_mask = np.ones(NUM_BANDS, dtype=np.float32) if bands is None else compute_band_mask(bands)
        self.half_fov_deg = float(half_fov_deg)
        self.num_samples = int(num_samples)
        self.noise_fraction = float(noise_fraction)
        self._rng = np.random.default_rng(seed)
        self._light_mask_key: tuple | None = None
        self._positions: wp.array | None = None
        self._normals: wp.array | None = None
        self._cos_half_fov: wp.array | None = None
        self._sensor_masks: wp.array | None = None
        self._light_masks: wp.array | None = None
        self._irradiance: wp.array | None = None

    def get_irradiance(self) -> np.ndarray:
        """Read back the measured band irradiance.

        Returns:
            Irradiance per band in W / m^2 (shape ``(NUM_BANDS,)``), zero outside the observed bands.

        Raises:
            RuntimeError: If the sensor has not been stepped yet.
        """
        if self._irradiance is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")
        irradiance = self._irradiance.numpy()[0].astype(np.float64)
        if self.noise_fraction > 0.0:
            irradiance = irradiance * (1.0 + self.noise_fraction * self._rng.standard_normal(NUM_BANDS))
        return np.maximum(irradiance, 0.0)

    def reset(self) -> None:
        super().reset()
        self._rng = np.random.default_rng(self._seed)

    def _allocate(self, cache: WarpSceneCache) -> None:
        device = cache.device
        self._positions = wp.zeros(1, dtype=wp.vec3, device=device)
        self._normals = wp.zeros(1, dtype=wp.vec3, device=device)
        self._cos_half_fov = wp.zeros(1, dtype=wp.float32, device=device)
        self._sensor_masks = wp.zeros(1, dtype=vec10, device=device)
        self._light_masks = wp.zeros(1, dtype=vec10, device=device)
        self._irradiance = wp.zeros(1, dtype=vec10, device=device)
        self._light_mask_key = None

    def _upload_pose(self, cache: WarpSceneCache) -> None:
        """Upload the detector pose, field of view, and band masks.

        Args:
            cache: Shared scene cache.
        """
        self._positions.assign(np.asarray([self._position], dtype=np.float32))
        self._normals.assign(np.asarray([self.forward], dtype=np.float32))
        self._cos_half_fov.fill_(float(np.cos(np.radians(self.half_fov_deg))))
        key = (cache.registry.version, cache.num_objects, tuple(self.sensor_mask))
        if key != self._light_mask_key:
            self._sensor_masks.assign(np.asarray([self.sensor_mask], dtype=np.float32))
            self._light_masks.assign(np.asarray([cache.compute_light_mask(self.sensor_mask)], dtype=np.float32))
            self._light_mask_key = key

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        self._upload_pose(cache)
        launch_irradiance(
            cache,
            positions=self._positions,
            normals=self._normals,
            cos_half_fov=self._cos_half_fov,
            sensor_masks=self._sensor_masks,
            light_masks=self._light_masks,
            out_irradiance=self._irradiance,
            num_samples=self.num_samples,
        )


class UVSensor(SpectralPhotodiode):
    """Ultraviolet sensor: analog UV photodiode, UV index sensor, or UV-C flame and arc detector.

    Args:
        bands: Band or bands observed by the detector (UV-A by default).
        half_fov_deg: Half-angle of the field of view in degrees.
        volts_per_uv_index: Output voltage per unit of UV index of an analog sensor.
        counts_per_joule_m2: Discharge pulses of a UV-C tube per J / m^2 of UV-C exposure.
        background_counts_per_s: Background pulse rate of a UV-C tube in counts per second.
        flame_threshold_counts_per_s: Pulse rate above which a flame or arc is reported.
        num_samples: Number of rays used to integrate the light arriving from the scene.
        noise_fraction: Standard deviation of the multiplicative noise, as a fraction of the reading.
        update_rate_hz: Output rate in Hz (``0`` measures on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        bands: Band | int | list[Band | int] | None = Band.UV_A,
        half_fov_deg: float = 60.0,
        volts_per_uv_index: float = 0.1,
        counts_per_joule_m2: float = 5.0e4,
        background_counts_per_s: float = 0.05,
        flame_threshold_counts_per_s: float = 5.0,
        num_samples: int = 16,
        noise_fraction: float = 0.02,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(
            bands=bands,
            half_fov_deg=half_fov_deg,
            num_samples=num_samples,
            noise_fraction=noise_fraction,
            update_rate_hz=update_rate_hz,
            seed=seed,
        )
        self.volts_per_uv_index = float(volts_per_uv_index)
        self.counts_per_joule_m2 = float(counts_per_joule_m2)
        self.background_counts_per_s = float(background_counts_per_s)
        self.flame_threshold_counts_per_s = float(flame_threshold_counts_per_s)
        self._elapsed = 0.0

    @classmethod
    def guva_s12sd(cls, **kwargs: float) -> Self:
        """Create a GUVA-S12SD style analog UV photodiode (UV-A, about 0.1 V per UV index).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured UV sensor.
        """
        return cls(**{"bands": Band.UV_A, "half_fov_deg": 65.0, "volts_per_uv_index": 0.1, **kwargs})

    @classmethod
    def veml6075(cls, **kwargs: float) -> Self:
        """Create a VEML6075 style digital UV index sensor (UV-A, cosine response).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured UV sensor.
        """
        return cls(**{"bands": Band.UV_A, "half_fov_deg": 55.0, "noise_fraction": 0.01, **kwargs})

    @classmethod
    def uvtron(cls, **kwargs: float) -> Self:
        """Create a Hamamatsu UVTron style flame and arc detector (solar-blind, UV-C only, pulse output).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured UV sensor.
        """
        return cls(**{"bands": Band.UV_C, "half_fov_deg": 60.0, "noise_fraction": 0.0, **kwargs})

    def get_uv_index(self) -> float:
        """Read back the UV index estimated from the UV-A irradiance.

        Returns:
            UV index.
        """
        return float(self.get_irradiance()[int(Band.UV_A)] / _UVA_PER_UV_INDEX)

    def get_voltage(self) -> float:
        """Read back the output voltage of an analog UV photodiode.

        Returns:
            Output voltage in Volts.
        """
        return self.get_uv_index() * self.volts_per_uv_index

    def get_pulse_count(self) -> int:
        """Read back the number of discharge pulses of a UV-C tube during the last output period.

        The count is Poisson distributed around the UV-C exposure plus the background rate.

        Returns:
            Number of pulses.
        """
        exposure = self.get_irradiance()[int(Band.UV_C)] * self._elapsed
        expected = exposure * self.counts_per_joule_m2 + self.background_counts_per_s * self._elapsed
        return int(self._rng.poisson(min(expected, 1.0e9)))

    def is_flame_detected(self) -> bool:
        """Read back whether the UV-C pulse rate exceeds the flame threshold.

        Returns:
            Whether a flame or arc is detected.
        """
        if self._elapsed <= 0.0:
            return False
        return self.get_pulse_count() / self._elapsed >= self.flame_threshold_counts_per_s

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        super()._evaluate(cache, elapsed)
        self._elapsed = elapsed


class SpectralColorSensor(SpectralPhotodiode):
    """Ambient light, PAR, and multi-channel spectral sensor (BH1750, VEML7700, AS7341 style).

    Args:
        half_fov_deg: Half-angle of the field of view in degrees.
        counts_per_w_m2: Channel counts per W / m^2 of in-band irradiance of the spectral channels.
        lux_range: Minimum and maximum illuminance that the sensor can report in lux.
        lux_resolution: Quantization step of the illuminance in lux (``0`` for no quantization).
        num_samples: Number of rays used to integrate the light arriving from the scene.
        noise_fraction: Standard deviation of the multiplicative noise, as a fraction of the reading.
        update_rate_hz: Output rate in Hz (``0`` measures on every step).
        seed: Seed of the sensor noise.
    """

    CHANNEL_NAMES: tuple[str, ...] = ("f1_415", "f2_445", "f3_480", "f4_515", "f5_555", "f6_590", "f7_630",
                                      "f8_680", "clear", "nir", "flicker")  # fmt: skip
    """Names of the 11 spectral channels (AS7341 layout)."""

    # Contribution of each spectral band to each AS7341-style channel.
    _CHANNEL_RESPONSE = np.array(
        [
            # UV_C UV_A  B     G     R     RE    N850  N940  SWIR  LWIR
            [0.0, 0.30, 0.20, 0.00, 0.00, 0.00, 0.00, 0.00, 0.0, 0.0],  # F1 415 nm
            [0.0, 0.00, 0.60, 0.00, 0.00, 0.00, 0.00, 0.00, 0.0, 0.0],  # F2 445 nm
            [0.0, 0.00, 0.80, 0.10, 0.00, 0.00, 0.00, 0.00, 0.0, 0.0],  # F3 480 nm
            [0.0, 0.00, 0.10, 0.70, 0.00, 0.00, 0.00, 0.00, 0.0, 0.0],  # F4 515 nm
            [0.0, 0.00, 0.00, 0.90, 0.00, 0.00, 0.00, 0.00, 0.0, 0.0],  # F5 555 nm
            [0.0, 0.00, 0.00, 0.35, 0.35, 0.00, 0.00, 0.00, 0.0, 0.0],  # F6 590 nm
            [0.0, 0.00, 0.00, 0.00, 0.80, 0.00, 0.00, 0.00, 0.0, 0.0],  # F7 630 nm
            [0.0, 0.00, 0.00, 0.00, 0.70, 0.20, 0.00, 0.00, 0.0, 0.0],  # F8 680 nm
            [0.0, 0.05, 0.70, 1.00, 0.90, 0.60, 0.30, 0.15, 0.0, 0.0],  # Clear
            [0.0, 0.00, 0.00, 0.00, 0.00, 0.10, 0.60, 1.00, 0.0, 0.0],  # NIR
            [0.0, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.0, 0.0],  # Flicker (not modeled)
        ]
    )

    def __init__(
        self,
        *,
        half_fov_deg: float = 60.0,
        counts_per_w_m2: float = 500.0,
        lux_range: tuple[float, float] = (0.0, 120000.0),
        lux_resolution: float = 0.0,
        num_samples: int = 32,
        noise_fraction: float = 0.01,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(
            bands=[band for band in Band if band not in (Band.UV_C, Band.SWIR_1550, Band.LWIR)],
            half_fov_deg=half_fov_deg,
            num_samples=num_samples,
            noise_fraction=noise_fraction,
            update_rate_hz=update_rate_hz,
            seed=seed,
        )
        self.counts_per_w_m2 = float(counts_per_w_m2)
        self.lux_range = (float(lux_range[0]), float(lux_range[1]))
        self.lux_resolution = float(lux_resolution)

    @classmethod
    def bh1750(cls, **kwargs: float) -> Self:
        """Create a BH1750 style ambient light sensor (1 to 65535 lux in 1 lux steps).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured sensor.
        """
        return cls(**{"lux_range": (0.0, 65535.0), "lux_resolution": 1.0, "update_rate_hz": 8.0, **kwargs})

    @classmethod
    def veml7700(cls, **kwargs: float) -> Self:
        """Create a VEML7700 style high-dynamic-range ambient light sensor (0 to 120 klx).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured sensor.
        """
        return cls(**{"lux_range": (0.0, 120000.0), "lux_resolution": 0.0036, "update_rate_hz": 10.0, **kwargs})

    @classmethod
    def as7341(cls, **kwargs: float) -> Self:
        """Create an AS7341 style 11-channel spectral sensor.

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured sensor.
        """
        return cls(**{"half_fov_deg": 45.0, "update_rate_hz": 5.0, **kwargs})

    def get_lux(self) -> float:
        """Read back the illuminance.

        Returns:
            Illuminance in lux.
        """
        lux = float(np.dot(_LUX_PER_BAND, self.get_irradiance()))
        if self.lux_resolution > 0.0:
            lux = round(lux / self.lux_resolution) * self.lux_resolution
        return float(np.clip(lux, *self.lux_range))

    def get_par(self) -> float:
        """Read back the photosynthetically active radiation.

        Returns:
            Photosynthetic photon flux density in umol / m^2 / s.
        """
        return float(np.dot(_PAR_PER_BAND, self.get_irradiance()))

    def get_channels(self) -> dict[str, float]:
        """Read back the spectral channel counts.

        Returns:
            Counts keyed by channel name (see :py:attr:`CHANNEL_NAMES`).
        """
        counts = self._CHANNEL_RESPONSE @ self.get_irradiance() * self.counts_per_w_m2
        return {name: float(np.clip(round(value), 0, 65535)) for name, value in zip(self.CHANNEL_NAMES, counts)}


class IRBeaconReceiver(SpectralPhotodiode):
    """Demodulating infrared receiver (TSOP38238 style) that detects emitters modulated at its carrier frequency.

    Args:
        carrier_hz: Carrier frequency of the receiver in Hz.
        bandwidth_hz: Half-width of the accepted carrier frequency range in Hz.
        threshold_w_m2: Minimum in-band irradiance of a modulated emitter needed for detection, in W / m^2.
        saturation_w_m2: Unmodulated in-band irradiance that doubles the detection threshold, in W / m^2.
        bands: Band or bands observed by the receiver (940 nm by default).
        half_fov_deg: Half-angle of the field of view in degrees.
        update_rate_hz: Output rate in Hz (``0`` measures on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        carrier_hz: float = 38000.0,
        bandwidth_hz: float = 2000.0,
        threshold_w_m2: float = 3.5e-4,
        saturation_w_m2: float = 5.0,
        bands: Band | int | list[Band | int] | None = Band.NIR_940,
        half_fov_deg: float = 45.0,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(bands=bands, half_fov_deg=half_fov_deg, num_samples=0, update_rate_hz=update_rate_hz,
                         seed=seed)  # fmt: skip
        self.carrier_hz = float(carrier_hz)
        self.bandwidth_hz = float(bandwidth_hz)
        self.threshold_w_m2 = float(threshold_w_m2)
        self.saturation_w_m2 = float(saturation_w_m2)
        self._num_lights = -1
        self._light_table_key: tuple | None = None
        self._light_irradiance: wp.array | None = None
        self._modulation: wp.array | None = None
        self._beacon_ids: wp.array | None = None
        self._detected: wp.array | None = None
        self._detected_id: wp.array | None = None
        self._beacon_irradiance: wp.array | None = None

    def is_detected(self) -> bool:
        """Read back whether a modulated emitter is received.

        Returns:
            Whether a beacon is detected.
        """
        return bool(self._read(self._detected)[0])

    def get_beacon_id(self) -> int:
        """Read back the digital code of the strongest received beacon.

        Returns:
            Beacon code, or ``-1`` if no beacon is detected.
        """
        return int(self._read(self._detected_id)[0])

    def get_beacon_irradiance(self) -> float:
        """Read back the in-band irradiance of the strongest emitter at the carrier frequency.

        Returns:
            Irradiance in W / m^2.
        """
        return float(self._read(self._beacon_irradiance)[0])

    def _read(self, array: wp.array | None) -> np.ndarray:
        """Read back a device array.

        Args:
            array: Device array.

        Returns:
            Host copy of the array.

        Raises:
            RuntimeError: If the sensor has not been stepped yet.
        """
        if array is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")
        return array.numpy()

    def _allocate(self, cache: WarpSceneCache) -> None:
        super()._allocate(cache)
        self._detected = wp.zeros(1, dtype=wp.int32, device=cache.device)
        self._detected_id = wp.full(1, -1, dtype=wp.int32, device=cache.device)
        self._beacon_irradiance = wp.zeros(1, dtype=wp.float32, device=cache.device)
        self._light_table_key = None

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        self._upload_pose(cache)
        light_table_key = (cache.num_lights, id(cache.light_names))
        if light_table_key != self._light_table_key:
            self._light_table_key = light_table_key
            # The light table changed: refresh the per-light modulation tables (host data, no USD access).
            self._num_lights = cache.num_lights
            count = max(self._num_lights, 1)
            modulation = np.zeros(count, dtype=np.float32)
            beacon_ids = np.zeros(count, dtype=np.int32)
            modulation[: self._num_lights] = cache.light_modulations_hz
            beacon_ids[: self._num_lights] = cache.light_beacon_ids
            self._modulation = wp.array(modulation, dtype=wp.float32, device=cache.device)
            self._beacon_ids = wp.array(beacon_ids, dtype=wp.int32, device=cache.device)
            self._light_irradiance = wp.zeros((1, count), dtype=wp.float32, device=cache.device)
        launch_light_irradiance(
            cache,
            positions=self._positions,
            normals=self._normals,
            cos_half_fov=self._cos_half_fov,
            sensor_masks=self._sensor_masks,
            out_irradiance=self._light_irradiance,
        )
        wp.launch(
            beacon_decode_kernel,
            dim=1,
            inputs=[self._light_irradiance, self._modulation, self._beacon_ids, self._num_lights, self.carrier_hz,
                    self.bandwidth_hz, self.threshold_w_m2, self.saturation_w_m2],
            outputs=[self._detected, self._detected_id, self._beacon_irradiance],
            device=cache.device,
        )  # fmt: skip
