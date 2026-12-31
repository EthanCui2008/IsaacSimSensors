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

"""Point temperature sensors: thermistors, RTDs, and thermocouples.

The probe reads the ambient air temperature, or a mix of the air and surface temperatures when it touches a
surface, through a first-order (RC) thermal lag.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import warp as wp
from isaacsim.sensors.experimental.multiphysics_core import (
    AMBIENT_TEMPERATURE_K,
    WarpSceneCache,
    launch_contact_temperature,
)

from .sensor_model import SensorModel

__all__ = ["ThermistorSensor"]


@wp.kernel
def thermistor_update_kernel(
    contact_temperature: wp.array(dtype=wp.float32),
    ambient_temperature: float,
    contact_coupling: float,
    blend: float,
    noise: float,
    resolution: float,
    seed: int,
    state: wp.array(dtype=wp.float32),
    out_reading: wp.array(dtype=wp.float32),
    out_in_contact: wp.array(dtype=wp.int32),
):
    """Advance the first-order thermal lag of a probe and produce its noisy, quantized reading."""
    tid = wp.tid()
    target = ambient_temperature
    in_contact = int(0)
    if contact_temperature[tid] >= 0.0:
        target = contact_coupling * contact_temperature[tid] + (1.0 - contact_coupling) * ambient_temperature
        in_contact = 1
    value = state[tid]
    if value < 0.0:
        # First evaluation: the probe starts in equilibrium with the air.
        value = ambient_temperature
    value = value + blend * (target - value)
    state[tid] = value
    random_state = wp.rand_init(seed, tid)
    reading = value + noise * wp.randn(random_state)
    if resolution > 0.0:
        reading = wp.round(reading / resolution) * resolution
    out_reading[tid] = reading
    out_in_contact[tid] = in_contact


class ThermistorSensor(SensorModel):
    """Point temperature probe (thermistor, RTD, or thermocouple) with contact sensing and thermal lag.

    The probe tip is at the sensor position. When a surface lies within ``contact_distance_m`` of the tip, the
    probe is driven towards the surface temperature; otherwise it reads the ambient air temperature.

    Args:
        time_constant_s: Thermal time constant of the probe in seconds.
        contact_distance_m: Distance within which the tip is considered to touch a surface, in meters.
        contact_coupling: Fraction of the surface temperature seen by a touching probe (the remainder is the air
            temperature), in ``[0, 1]``.
        noise_k: Standard deviation of the reading noise in Kelvin.
        resolution_k: Quantization step of the reading in Kelvin (``0`` for no quantization).
        ambient_temperature_k: Air temperature in Kelvin.
        update_rate_hz: Output rate in Hz (``0`` measures on every step).
        seed: Seed of the sensor noise.
    """

    def __init__(
        self,
        *,
        time_constant_s: float = 5.0,
        contact_distance_m: float = 0.005,
        contact_coupling: float = 0.95,
        noise_k: float = 0.05,
        resolution_k: float = 0.0,
        ambient_temperature_k: float = AMBIENT_TEMPERATURE_K,
        update_rate_hz: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(update_rate_hz=update_rate_hz, seed=seed)
        self.time_constant_s = float(time_constant_s)
        self.contact_distance_m = float(contact_distance_m)
        self.contact_coupling = float(contact_coupling)
        self.noise_k = float(noise_k)
        self.resolution_k = float(resolution_k)
        self.ambient_temperature_k = float(ambient_temperature_k)
        self._positions: wp.array | None = None
        self._max_distance: wp.array | None = None
        self._contact_temperature: wp.array | None = None
        self._contact_distance: wp.array | None = None
        self._state: wp.array | None = None
        self._reading: wp.array | None = None
        self._in_contact: wp.array | None = None

    @classmethod
    def ds18b20(cls, **kwargs: float) -> Self:
        """Create a DS18B20 style digital probe (0.0625 K steps, slow response).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured sensor.
        """
        return cls(**{"time_constant_s": 8.0, "noise_k": 0.03, "resolution_k": 0.0625, "update_rate_hz": 1.3, **kwargs})

    @classmethod
    def pt100(cls, **kwargs: float) -> Self:
        """Create a PT100 style platinum RTD (low noise, moderate response).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured sensor.
        """
        return cls(**{"time_constant_s": 3.0, "noise_k": 0.02, "resolution_k": 0.01, **kwargs})

    @classmethod
    def k_type(cls, **kwargs: float) -> Self:
        """Create a K-type thermocouple with a 0.25 K converter (fast response, noisy).

        Args:
            **kwargs: Constructor arguments to override.

        Returns:
            Configured sensor.
        """
        return cls(**{"time_constant_s": 0.5, "noise_k": 0.5, "resolution_k": 0.25, **kwargs})

    def get_temperature(self) -> float:
        """Read back the measured temperature.

        Returns:
            Temperature in Kelvin.

        Raises:
            RuntimeError: If the sensor has not been stepped yet.
        """
        if self._reading is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")
        return float(self._reading.numpy()[0])

    def is_in_contact(self) -> bool:
        """Read back whether the probe tip touches a surface.

        Returns:
            Whether the probe is in contact.

        Raises:
            RuntimeError: If the sensor has not been stepped yet.
        """
        if self._in_contact is None or self._frame == 0:
            raise RuntimeError("The sensor has no data yet: call 'step' first")
        return bool(self._in_contact.numpy()[0])

    def reset(self) -> None:
        super().reset()
        if self._state is not None:
            self._state.fill_(-1.0)

    def _allocate(self, cache: WarpSceneCache) -> None:
        device = cache.device
        self._positions = wp.zeros(1, dtype=wp.vec3, device=device)
        self._max_distance = wp.zeros(1, dtype=wp.float32, device=device)
        self._contact_temperature = wp.zeros(1, dtype=wp.float32, device=device)
        self._contact_distance = wp.zeros(1, dtype=wp.float32, device=device)
        self._state = wp.full(1, -1.0, dtype=wp.float32, device=device)
        self._reading = wp.zeros(1, dtype=wp.float32, device=device)
        self._in_contact = wp.zeros(1, dtype=wp.int32, device=device)

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        self._positions.assign(np.asarray([self._position], dtype=np.float32))
        self._max_distance.fill_(self.contact_distance_m)
        launch_contact_temperature(
            cache,
            positions=self._positions,
            max_distance=self._max_distance,
            out_temperature=self._contact_temperature,
            out_distance=self._contact_distance,
        )
        blend = 1.0 - float(np.exp(-elapsed / max(self.time_constant_s, 1.0e-6)))
        wp.launch(
            thermistor_update_kernel,
            dim=1,
            inputs=[self._contact_temperature, self.ambient_temperature_k, self.contact_coupling, blend,
                    self.noise_k, self.resolution_k, self._next_seed()],
            outputs=[self._state, self._reading, self._in_contact],
            device=cache.device,
        )  # fmt: skip
