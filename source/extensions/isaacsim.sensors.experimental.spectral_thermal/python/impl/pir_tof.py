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

"""Passive infrared (PIR) motion sensor and low-cost multi-zone time-of-flight sensor."""

from __future__ import annotations

from typing import Self

import numpy as np
import warp as wp
from isaacsim.sensors.experimental.multiphysics_core import (
    NUM_BANDS,
    Band,
    WarpSceneCache,
    launch_spectral_camera,
    launch_time_of_flight,
    vec10,
)

from .sensor_model import SensorModel

__all__ = ["MultiZoneToFSensor", "PIRMotionSensor"]


@wp.kernel
def pir_update_kernel(
    signal: wp.array2d(dtype=wp.float32),
    width: int,
    count: int,
    high_pass: float,
    threshold: float,
    hold_time: float,
    elapsed: float,
    state: wp.array(dtype=wp.float32),
    out_level: wp.array(dtype=wp.float32),
    out_motion: wp.array(dtype=wp.int32),
):
    """Update a dual-element pyroelectric detector behind a multi-zone Fresnel lens.

    Zones alternate in polarity by column, so a uniform temperature change cancels and a warm body crossing the
    zones produces an alternating signal. ``state`` holds: previous differential signal, high-pass filter output,
    remaining hold time, and an initialization flag.
    """
    differential = float(0.0)
    for zone in range(count):
        column = zone % width
        sign = float(1.0)
        if column % 2 == 1:
            sign = -1.0
        differential = differential + sign * signal[zone, 0]
    differential = differential / float(count)
    if state[3] < 0.5:
        state[0] = differential
        state[1] = 0.0
        state[2] = 0.0
        state[3] = 1.0
    # First-order high-pass filter: the detector only responds to changes.
    filtered = high_pass * (state[1] + differential - state[0])
    state[0] = differential
    state[1] = filtered
    remaining = wp.max(state[2] - elapsed, 0.0)
    if wp.abs(filtered) >= threshold:
        remaining = hold_time
    state[2] = remaining
    out_level[0] = filtered
    if remaining > 0.0:
        out_motion[0] = 1
    else:
        out_motion[0] = 0


@wp.kernel
def tof_post_kernel(
    zone_range: wp.array(dtype=wp.float32),
    strength: wp.array(dtype=wp.float32),
    range_min: float,
    range_max: float,
    strength_min: float,
    noise_abs: float,
    noise_rel: float,
    seed: int,
    out_distance: wp.array(dtype=wp.float32),
    out_valid: wp.array(dtype=wp.int32),
):
    """Apply the validity limits and ranging noise of a time-of-flight zone."""
    tid = wp.tid()
    distance = zone_range[tid]
    valid = int(1)
    if distance < range_min or distance > range_max or strength[tid] < strength_min:
        valid = 0
    if valid == 1:
        state = wp.rand_init(seed, tid)
        distance = distance + (noise_abs + noise_rel * distance) * wp.randn(state)
        out_distance[tid] = wp.clamp(distance, range_min, range_max)
    else:
        out_distance[tid] = -1.0
    out_valid[tid] = valid


class PIRMotionSensor(SensorModel):
    """Passive infrared motion sensor (HC-SR501 style).

    The field of view is divided into Fresnel zones of alternating polarity that are rendered in the LWIR band.
    The differential signal is high-pass filtered; motion is reported when it exceeds the threshold, and the
    output stays high for the hold time.

    Args:
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees.
        zones: Number of Fresnel zones along the horizontal and vertical directions.
        threshold: Detection threshold on the filtered differential LWIR radiance in W / m^2 / sr.
        time_constant_s: Time constant of the high-pass filter in seconds.
        hold_time_s: Time for which the output stays high after the last trigger, in seconds.
        range_m: Maximum detection range in meters.
        update_rate_hz: Evaluation rate in Hz (``0`` evaluates on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        horizontal_fov_deg: float = 110.0,
        vertical_fov_deg: float = 70.0,
        zones: tuple[int, int] = (16, 4),
        threshold: float = 0.05,
        time_constant_s: float = 1.0,
        hold_time_s: float = 5.0,
        range_m: float = 7.0,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(update_rate_hz=update_rate_hz, seed=seed)
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.vertical_fov_deg = float(vertical_fov_deg)
        self.zones = (int(zones[0]), int(zones[1]))
        self.threshold = float(threshold)
        self.time_constant_s = float(time_constant_s)
        self.hold_time_s = float(hold_time_s)
        self.range_m = float(range_m)
        self._mask = np.zeros(NUM_BANDS, dtype=np.float32)
        self._mask[int(Band.LWIR)] = 1.0
        self._response: wp.array | None = None
        self._signal: wp.array | None = None
        self._range: wp.array | None = None
        self._object: wp.array | None = None
        self._state: wp.array | None = None
        self._level: wp.array | None = None
        self._motion: wp.array | None = None

    @classmethod
    def hc_sr501(cls, **kwargs: float) -> Self:
        """Create an HC-SR501 style PIR module (110 degree cone, 7 m range, 5 s hold time).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured sensor.
        """
        return cls(**{"horizontal_fov_deg": 110.0, "vertical_fov_deg": 70.0, "range_m": 7.0, "hold_time_s": 5.0,
                      **kwargs})  # fmt: skip

    def is_motion_detected(self) -> bool:
        """Read back the digital output of the sensor.

        Returns:
            Whether motion is detected (including the hold time).

        Raises:
            RuntimeError: If the sensor has not been stepped yet.
        """
        if self._motion is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")
        return bool(self._motion.numpy()[0])

    def get_level(self) -> float:
        """Read back the filtered differential signal of the pyroelectric detector.

        Returns:
            Filtered differential LWIR radiance in W / m^2 / sr.

        Raises:
            RuntimeError: If the sensor has not been stepped yet.
        """
        if self._level is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")
        return float(self._level.numpy()[0])

    def reset(self) -> None:
        super().reset()
        if self._state is not None:
            self._state.zero_()

    def _allocate(self, cache: WarpSceneCache) -> None:
        device = cache.device
        count = self.zones[0] * self.zones[1]
        self._response = wp.array(self._mask[None, :], dtype=vec10, device=device)
        self._signal = wp.zeros((count, 1), dtype=wp.float32, device=device)
        self._range = wp.zeros(count, dtype=wp.float32, device=device)
        self._object = wp.zeros(count, dtype=wp.int32, device=device)
        self._state = wp.zeros(4, dtype=wp.float32, device=device)
        self._level = wp.zeros(1, dtype=wp.float32, device=device)
        self._motion = wp.zeros(1, dtype=wp.int32, device=device)

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        width, height = self.zones
        launch_spectral_camera(
            cache,
            position=self._position,
            orientation=self._orientation,
            horizontal_fov_deg=self.horizontal_fov_deg,
            vertical_fov_deg=self.vertical_fov_deg,
            width=width,
            height=height,
            sensor_mask=self._mask,
            light_mask=self._mask,
            response=self._response,
            out_signal=self._signal,
            out_range=self._range,
            out_object=self._object,
            max_transparent_depth=0,
            far=self.range_m,
        )
        high_pass = self.time_constant_s / (self.time_constant_s + elapsed)
        wp.launch(
            pir_update_kernel,
            dim=1,
            inputs=[self._signal, width, width * height, high_pass, self.threshold, self.hold_time_s, elapsed],
            outputs=[self._state, self._level, self._motion],
            device=cache.device,
        )


class MultiZoneToFSensor(SensorModel):
    """Multi-zone direct time-of-flight ranging sensor (VL53L5CX style).

    Each zone reports the range of the first surface along its axis. A zone is invalid if the surface is out of
    range or if its Lambertian echo (``reflectance * cos(incidence) / range^2`` in the emitter band) is too weak,
    so dark or grazing targets are lost at shorter ranges than bright ones.

    Args:
        zones: Number of zones along the horizontal and vertical directions.
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees.
        range_min_m: Minimum measurable range in meters.
        range_max_m: Maximum measurable range in meters.
        max_range_reflectance: Reflectance of a target facing the sensor that is just detectable at the maximum
            range. It sets the minimum echo strength.
        noise_abs_m: Range-independent ranging noise (standard deviation) in meters.
        noise_rel: Ranging noise proportional to the range (standard deviation as a fraction of the range).
        band: Band of the emitter.
        update_rate_hz: Ranging rate in Hz (``0`` ranges on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        zones: tuple[int, int] = (8, 8),
        horizontal_fov_deg: float = 45.0,
        vertical_fov_deg: float = 45.0,
        range_min_m: float = 0.02,
        range_max_m: float = 4.0,
        max_range_reflectance: float = 0.5,
        noise_abs_m: float = 0.002,
        noise_rel: float = 0.01,
        band: Band | int = Band.NIR_940,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(update_rate_hz=update_rate_hz, seed=seed)
        self.zones = (int(zones[0]), int(zones[1]))
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.vertical_fov_deg = float(vertical_fov_deg)
        self.range_min_m = float(range_min_m)
        self.range_max_m = float(range_max_m)
        self.max_range_reflectance = float(max_range_reflectance)
        self.noise_abs_m = float(noise_abs_m)
        self.noise_rel = float(noise_rel)
        self.band = int(band)
        self._range: wp.array | None = None
        self._strength: wp.array | None = None
        self._distance: wp.array | None = None
        self._valid: wp.array | None = None

    @classmethod
    def vl53l5cx(cls, **kwargs: float) -> Self:
        """Create a VL53L5CX style sensor (8 x 8 zones, 45 degree square field of view, 4 m, 15 Hz).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured sensor.
        """
        return cls(**{"zones": (8, 8), "horizontal_fov_deg": 45.0, "vertical_fov_deg": 45.0, "range_max_m": 4.0,
                      "update_rate_hz": 15.0, **kwargs})  # fmt: skip

    def get_distances(self) -> np.ndarray:
        """Read back the measured range of each zone.

        Returns:
            Range in meters, ``-1`` for invalid zones (shape ``(rows, columns)``).

        Raises:
            RuntimeError: If the sensor has not been stepped yet.
        """
        if self._distance is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")
        return np.array(self._distance.numpy()).reshape(self.zones[1], self.zones[0])

    def get_valid(self) -> np.ndarray:
        """Read back the validity of each zone.

        Returns:
            Boolean validity (shape ``(rows, columns)``).

        Raises:
            RuntimeError: If the sensor has not been stepped yet.
        """
        if self._valid is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")
        return self._valid.numpy().reshape(self.zones[1], self.zones[0]).astype(bool)

    def _allocate(self, cache: WarpSceneCache) -> None:
        count = self.zones[0] * self.zones[1]
        self._range = wp.zeros(count, dtype=wp.float32, device=cache.device)
        self._strength = wp.zeros(count, dtype=wp.float32, device=cache.device)
        self._distance = wp.zeros(count, dtype=wp.float32, device=cache.device)
        self._valid = wp.zeros(count, dtype=wp.int32, device=cache.device)

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        width, height = self.zones
        launch_time_of_flight(
            cache,
            position=self._position,
            orientation=self._orientation,
            horizontal_fov_deg=self.horizontal_fov_deg,
            vertical_fov_deg=self.vertical_fov_deg,
            width=width,
            height=height,
            band=self.band,
            out_range=self._range,
            out_strength=self._strength,
            far=self.range_max_m * 1.5,
        )
        wp.launch(
            tof_post_kernel,
            dim=width * height,
            inputs=[self._range, self._strength, self.range_min_m, self.range_max_m,
                    self.max_range_reflectance / self.range_max_m**2, self.noise_abs_m, self.noise_rel,
                    self._next_seed()],
            outputs=[self._distance, self._valid],
            device=cache.device,
        )  # fmt: skip
