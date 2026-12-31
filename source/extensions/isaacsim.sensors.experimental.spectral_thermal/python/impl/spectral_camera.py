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

"""Spectral and thermal cameras rendered with Warp ray casting on the shared scene cache.

No RTX render product is used: every pixel is one ray through the unified 10-band transport kernel, followed by a
small per-sensor kernel for the noise and radiometric conversion.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import warp as wp
from isaacsim.sensors.experimental.multiphysics_core import (
    AMBIENT_TEMPERATURE_K,
    NUM_BANDS,
    PLANCK_LUT_T_STEP_K,
    Band,
    WarpSceneCache,
    compute_temperature_from_lwir_radiance,
    launch_spectral_camera,
    planck_lwir_radiance,
    vec10,
)

from .sensor_model import SensorModel

__all__ = ["MultispectralCamera", "NIRCamera", "SWIRCamera", "SpectralCamera", "ThermalCamera"]

_LWIR = int(Band.LWIR)
# Relative quantum efficiency of a silicon sensor per band (no response beyond ~1000 nm).
_SILICON_RESPONSE = np.array([0.0, 0.05, 0.50, 0.60, 0.55, 0.50, 0.30, 0.15, 0.0, 0.0], dtype=np.float32)
# Relative quantum efficiency of an extended InGaAs sensor (Sony SenSWIR) per band.
_INGAAS_RESPONSE = np.array([0.0, 0.0, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.75, 0.0], dtype=np.float32)


@wp.kernel
def signal_noise_kernel(
    signal: wp.array2d(dtype=wp.float32),
    read_noise: float,
    shot_noise: float,
    seed: int,
):
    """Add read noise and signal-dependent shot noise to a camera signal in place."""
    pixel, channel = wp.tid()
    state = wp.rand_init(seed, pixel * signal.shape[1] + channel)
    value = signal[pixel, channel]
    sigma = read_noise + shot_noise * wp.sqrt(wp.max(value, 0.0))
    signal[pixel, channel] = wp.max(value + sigma * wp.randn(state), 0.0)


@wp.kernel
def thermal_post_kernel(
    signal: wp.array2d(dtype=wp.float32),
    planck_lut: wp.array(dtype=vec10),
    lut_step: float,
    emissivity: float,
    reflected_radiance: float,
    netd: float,
    fpn_pattern: wp.array(dtype=wp.float32),
    fpn_scale: float,
    temperature_min: float,
    temperature_max: float,
    resolution: float,
    seed: int,
    out_temperature: wp.array(dtype=wp.float32),
):
    """Convert LWIR radiance to a radiometric temperature image with NETD and fixed-pattern noise."""
    tid = wp.tid()
    radiance = (signal[tid, 0] - (1.0 - emissivity) * reflected_radiance) / emissivity
    # Invert the Planck look-up table (monotonic in the LWIR band) with a binary search.
    low = int(0)
    high = planck_lut.shape[0] - 1
    for _ in range(12):
        middle = (low + high) // 2
        if high - low > 1:
            if planck_lut[middle][_LWIR] <= radiance:
                low = middle
            else:
                high = middle
    radiance_low = planck_lut[low][_LWIR]
    radiance_high = planck_lut[high][_LWIR]
    fraction = wp.clamp((radiance - radiance_low) / wp.max(radiance_high - radiance_low, 1.0e-12), 0.0, 1.0)
    temperature = (float(low) + fraction) * lut_step
    state = wp.rand_init(seed, tid)
    temperature = temperature + netd * wp.randn(state) + fpn_scale * fpn_pattern[tid]
    temperature = wp.clamp(temperature, temperature_min, temperature_max)
    if resolution > 0.0:
        temperature = wp.round(temperature / resolution) * resolution
    out_temperature[tid] = temperature


class SpectralCamera(SensorModel):
    """Pinhole camera with an arbitrary spectral response per output channel.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees. Derived from the aspect ratio if not given.
        response: Spectral response of each channel (shape ``(C, NUM_BANDS)``). Defaults to one channel per band.
        channel_names: Names of the output channels.
        read_noise: Standard deviation of the additive noise, in signal units (W / m^2 / sr).
        shot_noise: Scale of the signal-dependent noise (standard deviation ``shot_noise * sqrt(signal)``).
        max_transparent_depth: Maximum number of transparent surfaces a pixel ray passes through.
        far: Maximum ray length in meters.
        update_rate_hz: Frame rate in Hz (``0`` renders on every step).
        seed: Seed of the sensor noise.

    Raises:
        ValueError: If the spectral response does not have ``NUM_BANDS`` columns.
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        horizontal_fov_deg: float,
        vertical_fov_deg: float | None = None,
        response: list | np.ndarray | None = None,
        channel_names: list[str] | None = None,
        read_noise: float = 0.0,
        shot_noise: float = 0.0,
        max_transparent_depth: int = 2,
        far: float = 1.0e4,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(update_rate_hz=update_rate_hz, seed=seed)
        self.width = int(width)
        self.height = int(height)
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        if vertical_fov_deg is None:
            half = np.arctan(np.tan(np.radians(horizontal_fov_deg) * 0.5) * height / width)
            vertical_fov_deg = float(np.degrees(half) * 2.0)
        self.vertical_fov_deg = float(vertical_fov_deg)
        self.read_noise = float(read_noise)
        self.shot_noise = float(shot_noise)
        self.max_transparent_depth = int(max_transparent_depth)
        self.far = float(far)
        self._response = np.eye(NUM_BANDS, dtype=np.float32)
        self._response_wp: wp.array | None = None
        self._signal: wp.array | None = None
        self._range: wp.array | None = None
        self._object: wp.array | None = None
        self._light_mask = np.ones(NUM_BANDS, dtype=np.float32)
        self._light_mask_key: tuple | None = None
        self.channel_names: list[str] = []
        self.set_response(self._response if response is None else response, channel_names)

    @property
    def num_channels(self) -> int:
        """Number of output channels."""
        return self._response.shape[0]

    @property
    def response(self) -> np.ndarray:
        """Spectral response of each channel (shape ``(C, NUM_BANDS)``)."""
        return self._response

    @property
    def sensor_mask(self) -> np.ndarray:
        """0/1 mask of the bands observed by at least one channel (shape ``(NUM_BANDS,)``)."""
        return (np.abs(self._response).sum(axis=0) > 0.0).astype(np.float32)

    def set_response(self, response: list | np.ndarray, channel_names: list[str] | None = None) -> None:
        """Set the spectral response of the output channels.

        Args:
            response: Spectral response of each channel (shape ``(C, NUM_BANDS)``).
            channel_names: Names of the output channels.

        Raises:
            ValueError: If the spectral response does not have ``NUM_BANDS`` columns.
        """
        response = np.atleast_2d(np.asarray(response, dtype=np.float32))
        if response.shape[1] != NUM_BANDS:
            raise ValueError(f"'response' must have {NUM_BANDS} columns, got shape {response.shape}")
        channels_changed = response.shape[0] != self._response.shape[0]
        self._response = response
        self.channel_names = list(channel_names) if channel_names else [f"channel_{i}" for i in range(len(response))]
        self._light_mask_key = None
        if self._device is not None:
            self._response_wp = wp.array(self._response, dtype=vec10, device=self._device)
            if channels_changed:
                self._signal = wp.zeros((self.width * self.height, self.num_channels), dtype=wp.float32,
                                        device=self._device)  # fmt: skip

    def get_signal(self) -> np.ndarray:
        """Read back the image of each channel.

        Returns:
            Response-weighted radiance in W / m^2 / sr (shape ``(height, width, C)``).

        Raises:
            RuntimeError: If the camera has not been stepped yet.
        """
        self._check_stepped()
        return np.array(self._signal.numpy()).reshape(self.height, self.width, self.num_channels)

    def get_range(self) -> np.ndarray:
        """Read back the range of the first surface along each pixel ray.

        Returns:
            Range in meters, ``-1`` where the ray leaves the scene (shape ``(height, width)``).

        Raises:
            RuntimeError: If the camera has not been stepped yet.
        """
        self._check_stepped()
        return np.array(self._range.numpy()).reshape(self.height, self.width)

    def get_object_ids(self) -> np.ndarray:
        """Read back the scene cache object id of the first surface along each pixel ray.

        Returns:
            Object ids, ``-1`` where the ray leaves the scene (shape ``(height, width)``).

        Raises:
            RuntimeError: If the camera has not been stepped yet.
        """
        self._check_stepped()
        return np.array(self._object.numpy()).reshape(self.height, self.width)

    def _check_stepped(self) -> None:
        """Check that an output is available.

        Raises:
            RuntimeError: If the camera has not been stepped yet.
        """
        if self._signal is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")

    def _allocate(self, cache: WarpSceneCache) -> None:
        count = self.width * self.height
        self._response_wp = wp.array(self._response, dtype=vec10, device=cache.device)
        self._signal = wp.zeros((count, self.num_channels), dtype=wp.float32, device=cache.device)
        self._range = wp.zeros(count, dtype=wp.float32, device=cache.device)
        self._object = wp.zeros(count, dtype=wp.int32, device=cache.device)

    def _render(self, cache: WarpSceneCache) -> None:
        """Render the response-weighted radiance, range, and object id images.

        Args:
            cache: Shared scene cache.
        """
        key = (cache.registry.version, cache.num_objects)
        if key != self._light_mask_key:
            self._light_mask = cache.compute_light_mask(self.sensor_mask)
            self._light_mask_key = key
        launch_spectral_camera(
            cache,
            position=self._position,
            orientation=self._orientation,
            horizontal_fov_deg=self.horizontal_fov_deg,
            vertical_fov_deg=self.vertical_fov_deg,
            width=self.width,
            height=self.height,
            sensor_mask=self.sensor_mask,
            light_mask=self._light_mask,
            response=self._response_wp,
            out_signal=self._signal,
            out_range=self._range,
            out_object=self._object,
            max_transparent_depth=self.max_transparent_depth,
            far=self.far,
        )

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        self._render(cache)
        if self.read_noise > 0.0 or self.shot_noise > 0.0:
            wp.launch(
                signal_noise_kernel,
                dim=self._signal.shape,
                inputs=[self._signal, self.read_noise, self.shot_noise, self._next_seed()],
                device=cache.device,
            )


class ThermalCamera(SpectralCamera):
    """Radiometric LWIR thermal camera or thermopile array.

    The camera sees the emissivity-weighted thermal emission of surfaces plus the thermal radiation they reflect,
    so smooth metals and glass act as thermal mirrors and glass is opaque. The output is the apparent temperature
    after the radiometric correction for the configured emissivity setting.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees. Derived from the aspect ratio if not given.
        netd_k: Noise-equivalent temperature difference (temporal noise standard deviation) in Kelvin.
        fpn_k: Residual fixed-pattern noise (standard deviation over pixels) in Kelvin.
        fpn_drift_k: Additional fixed-pattern noise accumulated over one flat-field correction interval in Kelvin.
        ffc_interval_s: Time between flat-field corrections (shutter events) in seconds. ``0`` disables them.
        ffc_duration_s: Duration of a flat-field correction, during which the image is frozen, in seconds.
        emissivity_setting: Target emissivity assumed by the radiometric correction.
        reflected_temperature_k: Reflected apparent temperature assumed by the radiometric correction in Kelvin.
        temperature_range_k: Minimum and maximum temperature that the sensor can report in Kelvin.
        resolution_k: Quantization step of the reported temperature in Kelvin (``0`` for no quantization).
        update_rate_hz: Frame rate in Hz (``0`` renders on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        width: int = 160,
        height: int = 120,
        horizontal_fov_deg: float = 57.0,
        vertical_fov_deg: float | None = None,
        netd_k: float = 0.05,
        fpn_k: float = 0.0,
        fpn_drift_k: float = 0.0,
        ffc_interval_s: float = 0.0,
        ffc_duration_s: float = 0.5,
        emissivity_setting: float = 1.0,
        reflected_temperature_k: float = AMBIENT_TEMPERATURE_K,
        temperature_range_k: tuple[float, float] = (233.15, 673.15),
        resolution_k: float = 0.0,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        response = np.zeros((1, NUM_BANDS), dtype=np.float32)
        response[0, _LWIR] = 1.0
        super().__init__(
            width=width,
            height=height,
            horizontal_fov_deg=horizontal_fov_deg,
            vertical_fov_deg=vertical_fov_deg,
            response=response,
            channel_names=["lwir"],
            update_rate_hz=update_rate_hz,
            seed=seed,
        )
        self.netd_k = float(netd_k)
        self.fpn_k = float(fpn_k)
        self.fpn_drift_k = float(fpn_drift_k)
        self.ffc_interval_s = float(ffc_interval_s)
        self.ffc_duration_s = float(ffc_duration_s)
        self.emissivity_setting = float(emissivity_setting)
        self.reflected_temperature_k = float(reflected_temperature_k)
        self.temperature_range_k = (float(temperature_range_k[0]), float(temperature_range_k[1]))
        self.resolution_k = float(resolution_k)
        self._temperature: wp.array | None = None
        self._fpn_pattern: wp.array | None = None
        self._time_since_ffc = 0.0
        self._ffc_remaining = 0.0

    @classmethod
    def flir_lepton(cls, **kwargs: float) -> Self:
        """Create a FLIR Lepton 3.5 style camera (160 x 120, 57 degrees, 8.7 Hz, shutter every 3 minutes).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured thermal camera.
        """
        defaults = {"width": 160, "height": 120, "horizontal_fov_deg": 57.0, "vertical_fov_deg": 44.0,
                    "netd_k": 0.05, "fpn_k": 0.02, "fpn_drift_k": 0.15, "ffc_interval_s": 180.0,
                    "ffc_duration_s": 0.5, "temperature_range_k": (263.15, 673.15), "update_rate_hz": 8.7}  # fmt: skip
        return cls(**{**defaults, **kwargs})

    @classmethod
    def flir_boson(cls, **kwargs: float) -> Self:
        """Create a FLIR Boson 640 style camera (640 x 512, 50 degrees, 60 Hz, shutter every 5 minutes).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured thermal camera.
        """
        defaults = {"width": 640, "height": 512, "horizontal_fov_deg": 50.0, "vertical_fov_deg": 40.0,
                    "netd_k": 0.04, "fpn_k": 0.015, "fpn_drift_k": 0.1, "ffc_interval_s": 300.0,
                    "ffc_duration_s": 0.4, "temperature_range_k": (233.15, 823.15), "update_rate_hz": 60.0}  # fmt: skip
        return cls(**{**defaults, **kwargs})

    @classmethod
    def mlx90640(cls, **kwargs: float) -> Self:
        """Create a Melexis MLX90640 style thermopile array (32 x 24, 110 x 75 degrees, 16 Hz).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured thermal camera.
        """
        defaults = {"width": 32, "height": 24, "horizontal_fov_deg": 110.0, "vertical_fov_deg": 75.0,
                    "netd_k": 0.1, "fpn_k": 0.3, "temperature_range_k": (233.15, 573.15),
                    "update_rate_hz": 16.0}  # fmt: skip
        return cls(**{**defaults, **kwargs})

    @classmethod
    def amg8833(cls, **kwargs: float) -> Self:
        """Create a Panasonic AMG8833 Grid-EYE style thermopile array (8 x 8, 60 degrees, 10 Hz, 0.25 K steps).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured thermal camera.
        """
        defaults = {"width": 8, "height": 8, "horizontal_fov_deg": 60.0, "vertical_fov_deg": 60.0,
                    "netd_k": 0.16, "fpn_k": 0.8, "temperature_range_k": (273.15, 353.15), "resolution_k": 0.25,
                    "update_rate_hz": 10.0}  # fmt: skip
        return cls(**{**defaults, **kwargs})

    @classmethod
    def mlx90614(cls, **kwargs: float) -> Self:
        """Create a Melexis MLX90614 style IR spot thermometer (single 90 degree zone, 0.02 K steps).

        The zone is sampled with a 6 x 6 grid of rays; read it with :py:meth:`get_spot_temperature`.

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured thermal camera.
        """
        defaults = {"width": 6, "height": 6, "horizontal_fov_deg": 90.0, "vertical_fov_deg": 90.0,
                    "netd_k": 0.02, "temperature_range_k": (203.15, 653.15), "resolution_k": 0.02,
                    "update_rate_hz": 10.0}  # fmt: skip
        return cls(**{**defaults, **kwargs})

    @property
    def is_ffc_active(self) -> bool:
        """Whether a flat-field correction is in progress (the image is frozen)."""
        return self._ffc_remaining > 0.0

    def get_temperature(self) -> np.ndarray:
        """Read back the radiometric temperature image.

        Returns:
            Apparent temperature in Kelvin (shape ``(height, width)``).

        Raises:
            RuntimeError: If the camera has not been stepped yet.
        """
        self._check_stepped()
        return np.array(self._temperature.numpy()).reshape(self.height, self.width)

    def get_spot_temperature(self) -> float:
        """Read back the temperature of the whole field of view treated as a single detector.

        The pixel radiances are averaged before converting to temperature, as a single thermopile would.

        Returns:
            Apparent temperature in Kelvin.

        Raises:
            RuntimeError: If the camera has not been stepped yet.
        """
        radiance = planck_lwir_radiance(self.get_temperature().astype(np.float64)).mean()
        return float(compute_temperature_from_lwir_radiance(radiance))

    def trigger_ffc(self) -> None:
        """Start a flat-field correction now (freezes the image and removes the accumulated drift)."""
        self._ffc_remaining = self.ffc_duration_s
        self._time_since_ffc = 0.0

    def reset(self) -> None:
        super().reset()
        self._time_since_ffc = 0.0
        self._ffc_remaining = 0.0

    def _allocate(self, cache: WarpSceneCache) -> None:
        super()._allocate(cache)
        count = self.width * self.height
        self._temperature = wp.zeros(count, dtype=wp.float32, device=cache.device)
        pattern = np.random.default_rng(self._seed).standard_normal(count).astype(np.float32)
        self._fpn_pattern = wp.array(pattern, dtype=wp.float32, device=cache.device)

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        if self._ffc_remaining > 0.0 and self._frame > 0:
            self._ffc_remaining -= elapsed
            return
        self._time_since_ffc += elapsed
        fpn_scale = self.fpn_k
        if self.ffc_interval_s > 0.0:
            if self._time_since_ffc >= self.ffc_interval_s and self._frame > 0:
                self.trigger_ffc()
                return
            fpn_scale += self.fpn_drift_k * float(np.sqrt(self._time_since_ffc / self.ffc_interval_s))
        self._render(cache)
        wp.launch(
            thermal_post_kernel,
            dim=self.width * self.height,
            inputs=[
                self._signal,
                cache.data.planck_lut,
                PLANCK_LUT_T_STEP_K,
                self.emissivity_setting,
                float(planck_lwir_radiance(self.reflected_temperature_k)),
                self.netd_k,
                self._fpn_pattern,
                fpn_scale,
                self.temperature_range_k[0],
                self.temperature_range_k[1],
                self.resolution_k,
                self._next_seed(),
            ],
            outputs=[self._temperature],
            device=cache.device,
        )


class NIRCamera(SpectralCamera):
    """Monochrome silicon camera with a switchable IR-cut filter (day / night-vision camera).

    With the IR-cut filter engaged the camera only responds to visible light. With the filter removed it also
    responds to the 850 nm and 940 nm bands, so it sees scenes lit by near-infrared illuminators.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees. Derived from the aspect ratio if not given.
        ir_cut_enabled: Whether the IR-cut filter is engaged.
        read_noise: Standard deviation of the additive noise, in signal units (W / m^2 / sr).
        shot_noise: Scale of the signal-dependent noise.
        update_rate_hz: Frame rate in Hz (``0`` renders on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        width: int = 320,
        height: int = 240,
        horizontal_fov_deg: float = 70.0,
        vertical_fov_deg: float | None = None,
        ir_cut_enabled: bool = False,
        read_noise: float = 0.0,
        shot_noise: float = 0.0,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(
            width=width,
            height=height,
            horizontal_fov_deg=horizontal_fov_deg,
            vertical_fov_deg=vertical_fov_deg,
            read_noise=read_noise,
            shot_noise=shot_noise,
            update_rate_hz=update_rate_hz,
            seed=seed,
        )
        self._ir_cut_enabled = not ir_cut_enabled
        self.set_ir_cut(ir_cut_enabled)

    @property
    def ir_cut_enabled(self) -> bool:
        """Whether the IR-cut filter is engaged."""
        return self._ir_cut_enabled

    def set_ir_cut(self, enabled: bool) -> None:
        """Engage or remove the IR-cut filter.

        Args:
            enabled: Whether the IR-cut filter is engaged.
        """
        if enabled == self._ir_cut_enabled:
            return
        self._ir_cut_enabled = bool(enabled)
        response = _SILICON_RESPONSE.copy()
        if enabled:
            response[int(Band.RED_EDGE) :] = 0.0
        self.set_response(response[None, :], ["mono"])

    def get_image(self) -> np.ndarray:
        """Read back the monochrome image.

        Returns:
            Response-weighted radiance in W / m^2 / sr (shape ``(height, width)``).
        """
        return self.get_signal()[..., 0]


class SWIRCamera(SpectralCamera):
    """Monochrome InGaAs short-wave infrared camera (Sony IMX990 style).

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees. Derived from the aspect ratio if not given.
        swir_only: Whether a long-pass filter restricts the response to the 1550 nm band. If false the camera
            also responds to visible and near-infrared light, as an unfiltered extended InGaAs sensor does.
        read_noise: Standard deviation of the additive noise, in signal units (W / m^2 / sr).
        shot_noise: Scale of the signal-dependent noise.
        update_rate_hz: Frame rate in Hz (``0`` renders on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        width: int = 320,
        height: int = 256,
        horizontal_fov_deg: float = 45.0,
        vertical_fov_deg: float | None = None,
        swir_only: bool = True,
        read_noise: float = 0.0,
        shot_noise: float = 0.0,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        response = _INGAAS_RESPONSE.copy()
        if swir_only:
            response[: int(Band.SWIR_1550)] = 0.0
        super().__init__(
            width=width,
            height=height,
            horizontal_fov_deg=horizontal_fov_deg,
            vertical_fov_deg=vertical_fov_deg,
            response=response[None, :],
            channel_names=["mono"],
            read_noise=read_noise,
            shot_noise=shot_noise,
            update_rate_hz=update_rate_hz,
            seed=seed,
        )

    def get_image(self) -> np.ndarray:
        """Read back the monochrome image.

        Returns:
            Response-weighted radiance in W / m^2 / sr (shape ``(height, width)``).
        """
        return self.get_signal()[..., 0]


class MultispectralCamera(SpectralCamera):
    """Five-band multispectral camera (MicaSense RedEdge style): blue, green, red, red edge, near infrared.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees. Derived from the aspect ratio if not given.
        read_noise: Standard deviation of the additive noise, in signal units (W / m^2 / sr).
        shot_noise: Scale of the signal-dependent noise.
        update_rate_hz: Frame rate in Hz (``0`` renders on every step).
        seed: Seed of the sensor noise.
    """

    BANDS: tuple[Band, ...] = (Band.VIS_B, Band.VIS_G, Band.VIS_R, Band.RED_EDGE, Band.NIR_850)
    """Spectral band observed by each channel."""

    def __init__(
        self,
        *,
        width: int = 320,
        height: int = 240,
        horizontal_fov_deg: float = 47.2,
        vertical_fov_deg: float | None = None,
        read_noise: float = 0.0,
        shot_noise: float = 0.0,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        response = np.zeros((len(self.BANDS), NUM_BANDS), dtype=np.float32)
        for channel, band in enumerate(self.BANDS):
            response[channel, int(band)] = 1.0
        super().__init__(
            width=width,
            height=height,
            horizontal_fov_deg=horizontal_fov_deg,
            vertical_fov_deg=vertical_fov_deg,
            response=response,
            channel_names=["blue", "green", "red", "red_edge", "nir"],
            read_noise=read_noise,
            shot_noise=shot_noise,
            update_rate_hz=update_rate_hz,
            seed=seed,
        )

    def compute_reflectance(self, band_irradiance: list | np.ndarray) -> np.ndarray:
        """Convert the radiance images to reflectance factor images given the downwelling irradiance.

        This is the calibration performed with a downwelling light sensor or a reflectance panel.

        Args:
            band_irradiance: Downwelling irradiance per spectral band in W / m^2 (shape ``(NUM_BANDS,)``).

        Returns:
            Reflectance factor per channel, ``pi * radiance / irradiance`` (shape ``(height, width, 5)``).
        """
        irradiance = np.asarray(band_irradiance, dtype=np.float64).reshape(NUM_BANDS)[[int(b) for b in self.BANDS]]
        return np.pi * self.get_signal() / np.maximum(irradiance, 1.0e-9)

    def compute_ndvi(self, band_irradiance: list | np.ndarray | None = None) -> np.ndarray:
        """Compute the normalized difference vegetation index image, ``(NIR - red) / (NIR + red)``.

        Args:
            band_irradiance: Downwelling irradiance per spectral band in W / m^2 (shape ``(NUM_BANDS,)``) used to
                convert radiance to reflectance. If not given, the index is computed from the raw radiance, which
                is only meaningful under an illuminant with equal red and near-infrared irradiance.

        Returns:
            NDVI in ``[-1, 1]`` (shape ``(height, width)``).
        """
        image = self.get_signal() if band_irradiance is None else self.compute_reflectance(band_irradiance)
        red = image[..., 2].astype(np.float64)
        nir = image[..., 4].astype(np.float64)
        return (nir - red) / np.maximum(nir + red, 1.0e-12)
