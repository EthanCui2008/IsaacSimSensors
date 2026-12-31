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

"""Base class of the Warp sensor models.

A sensor model owns its device buffers and computes its outputs from the shared scene cache. It only depends on
NumPy and Warp, so it runs without Kit. Inside Kit a model is bound to a USD prim and stepped once per physics
step by ``SensorRuntime``.
"""

from __future__ import annotations

import numpy as np
from isaacsim.sensors.experimental.multiphysics_core import WarpSceneCache, rotate_vectors

__all__ = ["SensorModel"]


class SensorModel:
    """Base class of the Warp sensor models.

    The sensor frame has ``+X`` forward, ``+Y`` left, and ``+Z`` up.

    Args:
        update_rate_hz: Output rate in Hz. The model is evaluated when at least one output period has elapsed
            since the last evaluation. ``0`` evaluates the model on every step.
        seed: Seed of the sensor noise.
    """

    def __init__(self, *, update_rate_hz: float = 0.0, seed: int = 0) -> None:
        self.update_rate_hz = float(update_rate_hz)
        self._seed = int(seed)
        self._position = np.zeros(3, dtype=np.float64)
        self._orientation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._time = 0.0
        self._time_since_update = float("inf")
        self._frame = 0
        self._device = None

    @property
    def position(self) -> np.ndarray:
        """World position of the sensor in meters (shape ``(3,)``)."""
        return self._position

    @property
    def orientation(self) -> np.ndarray:
        """World orientation of the sensor (shape ``(4,)``, quaternion ``wxyz``)."""
        return self._orientation

    @property
    def forward(self) -> np.ndarray:
        """Unit viewing direction of the sensor in the world frame (shape ``(3,)``)."""
        return rotate_vectors(self._orientation, np.array([1.0, 0.0, 0.0]))

    @property
    def time(self) -> float:
        """Simulation time accumulated by the sensor in seconds."""
        return self._time

    @property
    def frame(self) -> int:
        """Number of evaluations (output frames) produced so far."""
        return self._frame

    def set_pose(self, position: list | np.ndarray, orientation: list | np.ndarray | None = None) -> None:
        """Set the world pose of the sensor.

        Args:
            position: World position in meters (shape ``(3,)``).
            orientation: World orientation (shape ``(4,)``, quaternion ``wxyz``). Unchanged if not given.
        """
        self._position = np.asarray(position, dtype=np.float64).reshape(3)
        if orientation is not None:
            orientation = np.asarray(orientation, dtype=np.float64).reshape(4)
            self._orientation = orientation / np.linalg.norm(orientation)

    def look_at(self, position: list | np.ndarray, target: list | np.ndarray) -> None:
        """Place the sensor and point its ``+X`` axis at a target, keeping ``+Z`` as close to world up as possible.

        Args:
            position: World position in meters (shape ``(3,)``).
            target: World position to look at in meters (shape ``(3,)``).
        """
        position = np.asarray(position, dtype=np.float64).reshape(3)
        forward = np.asarray(target, dtype=np.float64).reshape(3) - position
        forward = forward / np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
        left = np.cross(up, forward)
        left = left / np.linalg.norm(left)
        up = np.cross(forward, left)
        rotation = np.stack([forward, left, up], axis=1)
        self.set_pose(position, _matrix_to_quaternion(rotation))

    def step(self, cache: WarpSceneCache, step_dt: float) -> bool:
        """Advance the sensor by one physics step and evaluate it if an output is due.

        The scene cache must already be synchronized (:py:meth:`WarpSceneCache.sync`). Outputs stay on the
        device; nothing is read back to the host until an output getter is called.

        Args:
            cache: Shared scene cache.
            step_dt: Physics step duration in seconds.

        Returns:
            Whether a new output was produced.
        """
        self._time += step_dt
        self._time_since_update += step_dt
        period = 1.0 / self.update_rate_hz if self.update_rate_hz > 0.0 else 0.0
        if self._time_since_update + 1.0e-9 < period:
            return False
        elapsed = step_dt if not np.isfinite(self._time_since_update) else self._time_since_update
        self._time_since_update = 0.0
        if self._device != cache.device:
            self._device = cache.device
            self._allocate(cache)
        self._evaluate(cache, max(elapsed, step_dt))
        self._frame += 1
        return True

    def reset(self) -> None:
        """Reset the internal state (filters, timers, noise sequence) of the sensor."""
        self._time = 0.0
        self._time_since_update = float("inf")
        self._frame = 0

    def _next_seed(self) -> int:
        """Get the noise seed of the current frame.

        Returns:
            Seed that changes on every evaluation.
        """
        return (self._seed * 7919 + self._frame * 104729 + 1) % 2147483647

    def _allocate(self, cache: WarpSceneCache) -> None:
        """Allocate the device buffers of the sensor.

        Args:
            cache: Shared scene cache (provides the device).
        """

    def _evaluate(self, cache: WarpSceneCache, elapsed: float) -> None:
        """Compute the outputs of the sensor.

        Args:
            cache: Shared scene cache.
            elapsed: Time since the previous evaluation in seconds.
        """
        raise NotImplementedError


def _matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a ``wxyz`` quaternion.

    Args:
        rotation: Rotation matrix (shape ``(3, 3)``).

    Returns:
        Quaternion ``wxyz`` (shape ``(4,)``).
    """
    trace = rotation[0, 0] + rotation[1, 1] + rotation[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        quaternion = [0.25 * s, (rotation[2, 1] - rotation[1, 2]) / s, (rotation[0, 2] - rotation[2, 0]) / s,
                      (rotation[1, 0] - rotation[0, 1]) / s]  # fmt: skip
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        quaternion = [(rotation[2, 1] - rotation[1, 2]) / s, 0.25 * s, (rotation[0, 1] + rotation[1, 0]) / s,
                      (rotation[0, 2] + rotation[2, 0]) / s]  # fmt: skip
    elif rotation[1, 1] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        quaternion = [(rotation[0, 2] - rotation[2, 0]) / s, (rotation[0, 1] + rotation[1, 0]) / s, 0.25 * s,
                      (rotation[1, 2] + rotation[2, 1]) / s]  # fmt: skip
    else:
        s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        quaternion = [(rotation[1, 0] - rotation[0, 1]) / s, (rotation[0, 2] + rotation[2, 0]) / s,
                      (rotation[1, 2] + rotation[2, 1]) / s, 0.25 * s]  # fmt: skip
    return np.asarray(quaternion, dtype=np.float64)
