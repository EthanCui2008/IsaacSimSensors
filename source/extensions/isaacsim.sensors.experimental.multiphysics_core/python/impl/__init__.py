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

"""Shared core of the non-visual multi-sensor suites.

The spectral bands, material registry, Warp scene cache, and transport kernels only depend on NumPy and Warp, so
they can be imported and tested without Kit. The step manager and the extension entry point need Kit and are only
imported when it is available.
"""

from .bands import AMBIENT_TEMPERATURE_K as AMBIENT_TEMPERATURE_K
from .bands import BAND_NAMES as BAND_NAMES
from .bands import BAND_WAVELENGTHS_M as BAND_WAVELENGTHS_M
from .bands import NUM_BANDS as NUM_BANDS
from .bands import PLANCK_LUT_T_MAX_K as PLANCK_LUT_T_MAX_K
from .bands import PLANCK_LUT_T_STEP_K as PLANCK_LUT_T_STEP_K
from .bands import SOLAR_AM15_BAND_IRRADIANCE as SOLAR_AM15_BAND_IRRADIANCE
from .bands import STEFAN_BOLTZMANN as STEFAN_BOLTZMANN
from .bands import Band as Band
from .bands import compute_band_mask as compute_band_mask
from .bands import compute_blackbody_band_fractions as compute_blackbody_band_fractions
from .bands import compute_blackbody_band_power as compute_blackbody_band_power
from .bands import compute_planck_band_radiance as compute_planck_band_radiance
from .bands import compute_planck_lut as compute_planck_lut
from .bands import compute_temperature_from_lwir_radiance as compute_temperature_from_lwir_radiance
from .bands import planck_lwir_radiance as planck_lwir_radiance
from .material_registry import BASE_MATERIAL_NAMES as BASE_MATERIAL_NAMES
from .material_registry import NON_VISUAL_BASE_ATTRIBUTE as NON_VISUAL_BASE_ATTRIBUTE
from .material_registry import MaterialProperties as MaterialProperties
from .material_registry import MaterialRegistry as MaterialRegistry
from .material_registry import resolve_prim_material as resolve_prim_material
from .material_registry import write_material_overrides as write_material_overrides
from .spectral_transport import launch_contact_temperature as launch_contact_temperature
from .spectral_transport import launch_irradiance as launch_irradiance
from .spectral_transport import launch_light_irradiance as launch_light_irradiance
from .spectral_transport import launch_spectral_camera as launch_spectral_camera
from .spectral_transport import launch_time_of_flight as launch_time_of_flight
from .spectral_transport import to_wp_quat as to_wp_quat
from .usd_scene import LIGHT_ATTRIBUTE_NAMES as LIGHT_ATTRIBUTE_NAMES
from .usd_scene import SceneBinding as SceneBinding
from .usd_scene import populate_cache_from_stage as populate_cache_from_stage
from .warp_scene_cache import LightModel as LightModel
from .warp_scene_cache import SceneData as SceneData
from .warp_scene_cache import WarpSceneCache as WarpSceneCache
from .warp_scene_cache import rotate_vectors as rotate_vectors
from .warp_scene_cache import vec10 as vec10

try:
    import omni.ext  # noqa: F401
except ImportError:
    # Running outside of Kit (for example in standalone Warp unit tests).
    pass
else:
    from .extension import Extension as Extension
    from .step_manager import MultiSensorRuntime as MultiSensorRuntime
    from .step_manager import _MultiSensorStepManager as _MultiSensorStepManager
    from .step_manager import get_scene_cache as get_scene_cache
