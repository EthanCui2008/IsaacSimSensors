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

"""Authoring wrappers for multi-band (non-visible-spectrum) lights.

A multi-band light is a standard ``UsdLux`` light prim with ``isaac:spectral:*`` attributes. The wrappers create
or wrap the light prims and keep the shared Warp scene cache up to date when the band power changes.
"""

from __future__ import annotations

from typing import Any

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import warp as wp
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.sensors.experimental.multiphysics_core import (
    LIGHT_ATTRIBUTE_NAMES,
    NUM_BANDS,
    _MultiSensorStepManager,
)

from .light_presets import (
    MultiBandLightSpec,
    author_multi_band_light,
    create_blackbody_heat_lamp_spec,
    create_ir_beacon_spec,
    create_nir_illuminator_spec,
    create_solar_spec,
    create_swir_illuminator_spec,
    create_uva_blacklight_spec,
    create_uvc_lamp_spec,
)

__all__ = [
    "BlackbodyHeatLamp",
    "IRBeaconEmitter",
    "MultiBandLight",
    "NIRIlluminatorLight",
    "SWIRIlluminatorLight",
    "SolarSpectralLight",
    "UVABlacklight",
    "UVCLampLight",
]


class MultiBandLight(XformPrim):
    """High level wrapper for creating/wrapping multi-band lights.

    .. note::

        This class creates or wraps (one of both) USD Light prims according to the following rules:

        * If the prim paths exist, a wrapper is placed over the USD Light prims. The multi-band attributes are
          (re)authored only if a specification is given.
        * If the prim paths do not exist, USD Light prims of the type given by the specification are created at
          each path and a wrapper is placed over them.

    Lights emit along their local ``-Z`` axis, as in USD.

    Args:
        paths: Single path or list of paths to existing or non-existing (one of both) USD prims.
            Can include regular expressions for matching multiple prims.
        spec: Light specification applied to all prims. Required to create new prims.
        positions: Positions in the world frame (shape ``(N, 3)``).
        translations: Translations in the local frame (shape ``(N, 3)``).
        orientations: Orientations in the world frame (shape ``(N, 4)``, quaternion ``wxyz``).
        scales: Scales to be applied to the prims (shape ``(N, 3)``).
        reset_xform_op_properties: Whether to reset the transformation operation attributes of the prims to a
            standard set.

    Raises:
        ValueError: If resulting paths are mixed (existing and non-existing prims) or invalid.

    Example:

    .. code-block:: python

        >>> from isaacsim.sensors.experimental.spectral_thermal import MultiBandLight, create_nir_illuminator_spec
        >>>
        >>> # given an empty USD stage with the /World Xform prim, create a covert 940 nm illuminator
        >>> light = MultiBandLight(
        ...     "/World/illuminator",
        ...     spec=create_nir_illuminator_spec(wavelength_nm=940, power_w=5.0),
        ...     positions=[0.0, 0.0, 2.0],
        ... )  # doctest: +NO_CHECK
    """

    def __init__(
        self,
        paths: str | list[str],
        *,
        spec: MultiBandLightSpec | None = None,
        positions: list | np.ndarray | wp.array | None = None,
        translations: list | np.ndarray | wp.array | None = None,
        orientations: list | np.ndarray | wp.array | None = None,
        scales: list | np.ndarray | wp.array | None = None,
        reset_xform_op_properties: bool = True,
    ) -> None:
        stage = stage_utils.get_current_stage(backend="usd")
        existent_paths, nonexistent_paths = self.resolve_paths(paths)
        if existent_paths:
            paths = existent_paths
        else:
            paths = nonexistent_paths
            if spec is None:
                spec = MultiBandLightSpec()
        if spec is not None:
            for path in paths:
                author_multi_band_light(stage, path, spec)
        super().__init__(
            paths,
            resolve_paths=False,
            positions=positions,
            translations=translations,
            orientations=orientations,
            scales=scales,
            reset_xform_op_properties=reset_xform_op_properties,
        )
        _MultiSensorStepManager.instance().request_rebuild()

    def set_band_powers(self, band_powers: list | np.ndarray, *, indices: list[int] | None = None) -> None:
        """Set the power per spectral band of the lights.

        The change is applied to the shared scene cache immediately when the lights are already in it.

        Args:
            band_powers: Band powers (shape ``(N, NUM_BANDS)``). Watts for point, spot, and area lights;
                irradiance in W / m^2 for distant and dome lights.
                If the input shape is smaller than expected, data will be broadcasted.
            indices: Indices of prims to process. If not defined, all wrapped prims are processed.
        """
        indices = list(range(len(self))) if indices is None else list(indices)
        band_powers = np.broadcast_to(np.asarray(band_powers, dtype=np.float32), (len(indices), NUM_BANDS))
        manager = _MultiSensorStepManager.instance()
        light_names = manager.cache.light_names
        for index, band_power in zip(indices, band_powers):
            prim = self.prims[index]
            prim.GetAttribute(LIGHT_ATTRIBUTE_NAMES["band_power"]).Set([float(value) for value in band_power])
            path = self.paths[index]
            if path in light_names:
                manager.cache.set_light_power(light_names.index(path), band_power)
            else:
                manager.request_rebuild()

    def get_band_powers(self, *, indices: list[int] | None = None) -> np.ndarray:
        """Get the power per spectral band of the lights.

        Args:
            indices: Indices of prims to process. If not defined, all wrapped prims are processed.

        Returns:
            Band powers (shape ``(N, NUM_BANDS)``).
        """
        indices = list(range(len(self))) if indices is None else list(indices)
        attribute_name = LIGHT_ATTRIBUTE_NAMES["band_power"]
        return np.array([self.prims[index].GetAttribute(attribute_name).Get() for index in indices], dtype=np.float32)

    def set_modulations(
        self,
        modulations_hz: float | list | np.ndarray,
        beacon_ids: int | list | np.ndarray | None = None,
        *,
        indices: list[int] | None = None,
    ) -> None:
        """Set the carrier frequency and, optionally, the digital beacon code of the lights.

        Args:
            modulations_hz: Carrier frequencies in Hz (shape ``(N,)``), ``0`` for unmodulated lights.
                If the input shape is smaller than expected, data will be broadcasted.
            beacon_ids: Digital beacon codes (shape ``(N,)``). Unchanged if not given.
            indices: Indices of prims to process. If not defined, all wrapped prims are processed.
        """
        indices = list(range(len(self))) if indices is None else list(indices)
        modulations_hz = np.broadcast_to(np.asarray(modulations_hz, dtype=np.float32), (len(indices),))
        if beacon_ids is not None:
            beacon_ids = np.broadcast_to(np.asarray(beacon_ids, dtype=np.int64), (len(indices),))
        for i, index in enumerate(indices):
            prim = self.prims[index]
            prim.GetAttribute(LIGHT_ATTRIBUTE_NAMES["modulation_hz"]).Set(float(modulations_hz[i]))
            if beacon_ids is not None:
                prim.GetAttribute(LIGHT_ATTRIBUTE_NAMES["beacon_id"]).Set(int(beacon_ids[i]))
        _MultiSensorStepManager.instance().request_rebuild()


class SolarSpectralLight(MultiBandLight):
    """Sunlight with a realistic AM1.5 spectrum from UV-A to LWIR (wraps a ``DistantLight``).

    Args:
        paths: Single path or list of paths to existing or non-existing (one of both) USD prims.
        irradiance_scale: Scale applied to the clear-sky sea-level band irradiance.
        **kwargs: Transform arguments forwarded to :class:`MultiBandLight`.
    """

    def __init__(self, paths: str | list[str], *, irradiance_scale: float = 1.0, **kwargs: Any) -> None:
        super().__init__(paths, spec=create_solar_spec(irradiance_scale), **kwargs)


class UVCLampLight(MultiBandLight):
    """254 nm germicidal lamp or arc source.

    Args:
        paths: Single path or list of paths to existing or non-existing (one of both) USD prims.
        power_w: Radiant UV-C power in Watts.
        **kwargs: Transform arguments forwarded to :class:`MultiBandLight`.
    """

    def __init__(self, paths: str | list[str], *, power_w: float = 10.0, **kwargs: Any) -> None:
        super().__init__(paths, spec=create_uvc_lamp_spec(power_w), **kwargs)


class UVABlacklight(MultiBandLight):
    """365 nm blacklight used to excite fluorescence.

    Args:
        paths: Single path or list of paths to existing or non-existing (one of both) USD prims.
        power_w: Radiant UV-A power in Watts.
        **kwargs: Transform arguments forwarded to :class:`MultiBandLight`.
    """

    def __init__(self, paths: str | list[str], *, power_w: float = 5.0, **kwargs: Any) -> None:
        super().__init__(paths, spec=create_uva_blacklight_spec(power_w), **kwargs)


class NIRIlluminatorLight(MultiBandLight):
    """Near-infrared (850 nm or 940 nm) night-vision illuminator spotlight.

    Args:
        paths: Single path or list of paths to existing or non-existing (one of both) USD prims.
        wavelength_nm: Emission wavelength, ``850`` or ``940``.
        power_w: Radiant power in Watts.
        cone_angle_deg: Half-angle of the beam in degrees.
        **kwargs: Transform arguments forwarded to :class:`MultiBandLight`.
    """

    def __init__(
        self,
        paths: str | list[str],
        *,
        wavelength_nm: int = 850,
        power_w: float = 2.0,
        cone_angle_deg: float = 30.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(paths, spec=create_nir_illuminator_spec(wavelength_nm, power_w, cone_angle_deg), **kwargs)


class IRBeaconEmitter(MultiBandLight):
    """Modulated 940 nm infrared beacon.

    Args:
        paths: Single path or list of paths to existing or non-existing (one of both) USD prims.
        beacon_id: Digital code transmitted by the beacon.
        power_w: Radiant power in Watts.
        modulation_hz: Carrier frequency in Hz.
        **kwargs: Transform arguments forwarded to :class:`MultiBandLight`.
    """

    def __init__(
        self,
        paths: str | list[str],
        *,
        beacon_id: int = 0,
        power_w: float = 0.1,
        modulation_hz: float = 38000.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(paths, spec=create_ir_beacon_spec(beacon_id, power_w, modulation_hz), **kwargs)


class SWIRIlluminatorLight(MultiBandLight):
    """1550 nm short-wave infrared illuminator spotlight.

    Args:
        paths: Single path or list of paths to existing or non-existing (one of both) USD prims.
        power_w: Radiant power in Watts.
        cone_angle_deg: Half-angle of the beam in degrees.
        **kwargs: Transform arguments forwarded to :class:`MultiBandLight`.
    """

    def __init__(
        self, paths: str | list[str], *, power_w: float = 1.0, cone_angle_deg: float = 30.0, **kwargs: Any
    ) -> None:
        super().__init__(paths, spec=create_swir_illuminator_spec(power_w, cone_angle_deg), **kwargs)


class BlackbodyHeatLamp(MultiBandLight):
    """Thermal radiator whose band power follows Planck's law.

    Args:
        paths: Single path or list of paths to existing or non-existing (one of both) USD prims.
        temperature_k: Temperature of the radiating element in Kelvin.
        area_m2: Radiating surface area in m^2.
        emissivity: Emissivity of the radiating element.
        **kwargs: Transform arguments forwarded to :class:`MultiBandLight`.
    """

    def __init__(
        self,
        paths: str | list[str],
        *,
        temperature_k: float = 1200.0,
        area_m2: float = 0.01,
        emissivity: float = 0.9,
        **kwargs: Any,
    ) -> None:
        super().__init__(paths, spec=create_blackbody_heat_lamp_spec(temperature_k, area_m2, emissivity), **kwargs)
