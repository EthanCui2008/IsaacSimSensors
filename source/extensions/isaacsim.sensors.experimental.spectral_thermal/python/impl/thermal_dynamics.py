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

"""Lightweight heat transfer: a lumped-capacitance network and an optional coarse Warp diffusion grid.

No CFD is involved. Each tracked object is one thermal node (a lumped heat capacity) that exchanges heat with the
ambient air by convection and radiation, with other nodes through conductances, and that can generate heat. The
node temperatures are written back to the scene cache, where the thermal sensors see them.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from isaacsim.sensors.experimental.multiphysics_core import AMBIENT_TEMPERATURE_K, STEFAN_BOLTZMANN, WarpSceneCache

__all__ = ["HeatDiffusionGrid", "LumpedThermalSolver"]


class LumpedThermalSolver:
    """Lumped-capacitance thermal network over scene cache objects.

    Each step solves the implicit (backward Euler) energy balance of all nodes, with the radiative exchange
    linearized around the current temperatures, so the solver is stable for any step size.

    Args:
        ambient_temperature_k: Temperature of the ambient air and surroundings in Kelvin.
    """

    def __init__(self, ambient_temperature_k: float = AMBIENT_TEMPERATURE_K) -> None:
        self.ambient_temperature_k = float(ambient_temperature_k)
        self._object_ids: list[int] = []
        self._capacities: list[float] = []
        self._convections: list[float] = []
        self._radiative: list[float] = []
        self._heat_generation: list[float] = []
        self._temperatures: list[float] = []
        self._links: list[tuple[int, int, float]] = []

    @property
    def num_nodes(self) -> int:
        """Number of thermal nodes."""
        return len(self._object_ids)

    @property
    def temperatures(self) -> np.ndarray:
        """Copy of the node temperatures in Kelvin (shape ``(num_nodes,)``)."""
        return np.array(self._temperatures, dtype=np.float64)

    def add_node(
        self,
        object_id: int,
        *,
        heat_capacity_j_per_k: float,
        convection_w_per_k: float = 0.0,
        heat_generation_w: float = 0.0,
        radiative_area_m2: float = 0.0,
        emissivity: float = 0.9,
        temperature_k: float | None = None,
    ) -> int:
        """Add a thermal node attached to a scene cache object.

        Args:
            object_id: Scene cache object id whose temperature is driven by the node. A negative id creates a
                node that is not attached to any object (for example an internal heat source).
            heat_capacity_j_per_k: Lumped heat capacity (mass times specific heat) in J / K.
            convection_w_per_k: Convective conductance to the ambient air (``h * A``) in W / K.
            heat_generation_w: Internal heat generation in Watts.
            radiative_area_m2: Surface area that exchanges thermal radiation with the surroundings, in m^2.
            emissivity: Total hemispherical emissivity of the surface.
            temperature_k: Initial temperature in Kelvin. Defaults to the ambient temperature.

        Returns:
            Node index.

        Raises:
            ValueError: If the heat capacity is not positive.
        """
        if heat_capacity_j_per_k <= 0.0:
            raise ValueError("'heat_capacity_j_per_k' must be positive")
        self._object_ids.append(int(object_id))
        self._capacities.append(float(heat_capacity_j_per_k))
        self._convections.append(float(convection_w_per_k))
        self._radiative.append(float(radiative_area_m2) * float(emissivity) * STEFAN_BOLTZMANN)
        self._heat_generation.append(float(heat_generation_w))
        self._temperatures.append(self.ambient_temperature_k if temperature_k is None else float(temperature_k))
        return len(self._object_ids) - 1

    def add_node_from_material(
        self,
        cache: WarpSceneCache,
        object_id: int,
        *,
        volume_m3: float,
        area_m2: float,
        convection_coefficient: float = 10.0,
        heat_generation_w: float | None = None,
    ) -> int:
        """Add a thermal node whose properties derive from the material of a scene cache object.

        Args:
            cache: Scene cache holding the object.
            object_id: Scene cache object id.
            volume_m3: Volume of the object in m^3.
            area_m2: Exposed surface area of the object in m^2.
            convection_coefficient: Convective heat transfer coefficient in W / m^2 / K (about 5-25 in still air).
            heat_generation_w: Internal heat generation in Watts. Defaults to the value of the material.

        Returns:
            Node index.
        """
        material = cache.registry.get(int(cache.object_material_ids[object_id]))
        return self.add_node(
            object_id,
            heat_capacity_j_per_k=material.density * material.heat_capacity * volume_m3,
            convection_w_per_k=convection_coefficient * area_m2,
            heat_generation_w=material.heat_generation_w if heat_generation_w is None else heat_generation_w,
            radiative_area_m2=area_m2,
            emissivity=float(material.emissivity[-1]),
            temperature_k=float(cache.object_temperatures[object_id]),
        )

    def add_link(self, node_a: int, node_b: int, conductance_w_per_k: float) -> None:
        """Connect two nodes with a thermal conductance (for example a contact or a conduction path).

        Args:
            node_a: Index of the first node.
            node_b: Index of the second node.
            conductance_w_per_k: Thermal conductance in W / K.
        """
        self._links.append((int(node_a), int(node_b), float(conductance_w_per_k)))

    def set_heat_generation(self, node: int, heat_generation_w: float) -> None:
        """Set the internal heat generation of a node.

        Args:
            node: Node index.
            heat_generation_w: Internal heat generation in Watts.
        """
        self._heat_generation[node] = float(heat_generation_w)

    def set_temperature(self, node: int, temperature_k: float) -> None:
        """Set the temperature of a node.

        Args:
            node: Node index.
            temperature_k: Temperature in Kelvin.
        """
        self._temperatures[node] = float(temperature_k)

    def step(self, cache: WarpSceneCache | None, step_dt: float) -> np.ndarray:
        """Advance the network by one time step and write the node temperatures to the scene cache.

        Call it before :py:meth:`WarpSceneCache.sync` so that the sensors see the new temperatures.

        Args:
            cache: Scene cache to update, or ``None`` to only advance the network.
            step_dt: Time step in seconds.

        Returns:
            Node temperatures in Kelvin (shape ``(num_nodes,)``).
        """
        count = self.num_nodes
        if count == 0 or step_dt <= 0.0:
            return self.temperatures
        temperatures = np.array(self._temperatures, dtype=np.float64)
        capacity_rate = np.array(self._capacities, dtype=np.float64) / step_dt
        convection = np.array(self._convections, dtype=np.float64)
        radiative = np.array(self._radiative, dtype=np.float64)
        ambient = self.ambient_temperature_k
        # Linearized radiation: q = k (T^4 - Ta^4) ~= k (T + Ta) (T^2 + Ta^2) (T - Ta).
        radiation = radiative * (temperatures + ambient) * (temperatures**2 + ambient**2)
        to_ambient = convection + radiation
        matrix = np.diag(capacity_rate + to_ambient)
        for node_a, node_b, conductance in self._links:
            matrix[node_a, node_a] += conductance
            matrix[node_b, node_b] += conductance
            matrix[node_a, node_b] -= conductance
            matrix[node_b, node_a] -= conductance
        rhs = capacity_rate * temperatures + to_ambient * ambient + np.array(self._heat_generation, dtype=np.float64)
        temperatures = np.linalg.solve(matrix, rhs)
        self._temperatures = temperatures.tolist()
        if cache is not None:
            for object_id, temperature in zip(self._object_ids, self._temperatures):
                if object_id >= 0:
                    cache.set_object_temperature(object_id, temperature)
        return temperatures


@wp.kernel
def diffusion_step_kernel(
    temperature: wp.array3d(dtype=wp.float32),
    diffusivity: wp.array3d(dtype=wp.float32),
    source: wp.array3d(dtype=wp.float32),
    boundary_temperature: float,
    rate: float,
    dt: float,
    out_temperature: wp.array3d(dtype=wp.float32),
):
    """Advance one explicit finite-difference step of the heat equation with fixed-temperature boundaries."""
    i, j, k = wp.tid()
    size_i = temperature.shape[0]
    size_j = temperature.shape[1]
    size_k = temperature.shape[2]
    center = temperature[i, j, k]
    total = float(0.0)
    neighbor = boundary_temperature
    if i > 0:
        neighbor = temperature[i - 1, j, k]
    total = total + neighbor
    neighbor = boundary_temperature
    if i < size_i - 1:
        neighbor = temperature[i + 1, j, k]
    total = total + neighbor
    neighbor = boundary_temperature
    if j > 0:
        neighbor = temperature[i, j - 1, k]
    total = total + neighbor
    neighbor = boundary_temperature
    if j < size_j - 1:
        neighbor = temperature[i, j + 1, k]
    total = total + neighbor
    neighbor = boundary_temperature
    if k > 0:
        neighbor = temperature[i, j, k - 1]
    total = total + neighbor
    neighbor = boundary_temperature
    if k < size_k - 1:
        neighbor = temperature[i, j, k + 1]
    total = total + neighbor
    laplacian = total - 6.0 * center
    out_temperature[i, j, k] = center + rate * diffusivity[i, j, k] * laplacian + dt * source[i, j, k]


class HeatDiffusionGrid:
    """Coarse 3D heat diffusion grid on the device (explicit finite differences, fixed-temperature boundaries).

    Intended for slowly varying air or solid temperature fields sampled by point sensors. The grid is axis
    aligned; ``64^3`` cells cost well under a millisecond per step on a GPU.

    Args:
        origin: World position of the minimum corner of the grid in meters (shape ``(3,)``).
        cell_size_m: Edge length of a cell in meters.
        resolution: Number of cells along each axis.
        diffusivity_m2_per_s: Thermal diffusivity of every cell in m^2 / s (air is about ``2.2e-5``).
        ambient_temperature_k: Initial and boundary temperature in Kelvin.
        device: Warp device. Defaults to the preferred Warp device.
    """

    def __init__(
        self,
        *,
        origin: list | np.ndarray = (0.0, 0.0, 0.0),
        cell_size_m: float = 0.1,
        resolution: int | tuple[int, int, int] = 64,
        diffusivity_m2_per_s: float = 2.2e-5,
        ambient_temperature_k: float = AMBIENT_TEMPERATURE_K,
        device: str | wp.context.Device | None = None,
    ) -> None:
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.cell_size_m = float(cell_size_m)
        self.shape = (int(resolution),) * 3 if np.isscalar(resolution) else tuple(int(n) for n in resolution)
        self.ambient_temperature_k = float(ambient_temperature_k)
        self._device = wp.get_device(device) if device is not None else wp.get_preferred_device()
        self._temperature = wp.full(self.shape, self.ambient_temperature_k, dtype=wp.float32, device=self._device)
        self._scratch = wp.zeros(self.shape, dtype=wp.float32, device=self._device)
        self._diffusivity = wp.full(self.shape, float(diffusivity_m2_per_s), dtype=wp.float32, device=self._device)
        self._source = wp.zeros(self.shape, dtype=wp.float32, device=self._device)
        self._max_diffusivity = float(diffusivity_m2_per_s)

    @property
    def temperature(self) -> np.ndarray:
        """Copy of the temperature field in Kelvin (shape ``self.shape``)."""
        return np.array(self._temperature.numpy())

    def set_temperature(self, temperature_k: np.ndarray) -> None:
        """Set the temperature field.

        Args:
            temperature_k: Temperature of every cell in Kelvin (shape ``self.shape``).
        """
        self._temperature.assign(np.asarray(temperature_k, dtype=np.float32).reshape(self.shape))

    def set_diffusivity(self, diffusivity_m2_per_s: np.ndarray) -> None:
        """Set the thermal diffusivity field.

        Args:
            diffusivity_m2_per_s: Thermal diffusivity of every cell in m^2 / s (shape ``self.shape``).
        """
        diffusivity = np.asarray(diffusivity_m2_per_s, dtype=np.float32).reshape(self.shape)
        self._diffusivity.assign(diffusivity)
        self._max_diffusivity = float(diffusivity.max())

    def set_source(self, heating_rate_k_per_s: np.ndarray) -> None:
        """Set the volumetric heat source field.

        Args:
            heating_rate_k_per_s: Heating rate of every cell in K / s, that is the volumetric power divided by
                the volumetric heat capacity (shape ``self.shape``).
        """
        self._source.assign(np.asarray(heating_rate_k_per_s, dtype=np.float32).reshape(self.shape))

    def compute_cell_index(self, position: list | np.ndarray) -> tuple[int, int, int]:
        """Compute the index of the cell that contains a world position (clamped to the grid).

        Args:
            position: World position in meters (shape ``(3,)``).

        Returns:
            Cell index along each axis.
        """
        index = np.floor((np.asarray(position, dtype=np.float64) - self.origin) / self.cell_size_m).astype(int)
        return tuple(int(np.clip(index[axis], 0, self.shape[axis] - 1)) for axis in range(3))

    def sample(self, position: list | np.ndarray) -> float:
        """Read back the temperature of the cell that contains a world position.

        Args:
            position: World position in meters (shape ``(3,)``).

        Returns:
            Temperature in Kelvin.
        """
        return float(self._temperature.numpy()[self.compute_cell_index(position)])

    def step(self, step_dt: float) -> int:
        """Advance the temperature field, sub-stepping as needed for stability.

        Args:
            step_dt: Time step in seconds.

        Returns:
            Number of sub-steps performed.
        """
        if step_dt <= 0.0:
            return 0
        # Explicit stability limit in 3D: alpha * dt / dx^2 <= 1 / 6 (a safety margin is applied).
        limit = 0.9 * self.cell_size_m**2 / (6.0 * max(self._max_diffusivity, 1.0e-12))
        substeps = max(int(np.ceil(step_dt / limit)), 1)
        dt = step_dt / substeps
        rate = dt / self.cell_size_m**2
        for _ in range(substeps):
            wp.launch(
                diffusion_step_kernel,
                dim=self.shape,
                inputs=[self._temperature, self._diffusivity, self._source, self.ambient_temperature_k, rate, dt],
                outputs=[self._scratch],
                device=self._device,
            )
            self._temperature, self._scratch = self._scratch, self._temperature
        return substeps
