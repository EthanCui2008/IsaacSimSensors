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

"""Multi-band lights and spectral, thermal, photodiode, PIR, and time-of-flight sensors.

The light specifications and the sensor models only depend on NumPy and Warp, so they can be imported and tested
without Kit. The USD authoring wrappers and the simulation runtimes need Kit and are only imported when it is
available.
"""

from .light_presets import MultiBandLightSpec as MultiBandLightSpec
from .light_presets import add_light_to_cache as add_light_to_cache
from .light_presets import author_multi_band_light as author_multi_band_light
from .light_presets import create_blackbody_heat_lamp_spec as create_blackbody_heat_lamp_spec
from .light_presets import create_ir_beacon_spec as create_ir_beacon_spec
from .light_presets import create_nir_illuminator_spec as create_nir_illuminator_spec
from .light_presets import create_solar_spec as create_solar_spec
from .light_presets import create_swir_illuminator_spec as create_swir_illuminator_spec
from .light_presets import create_uva_blacklight_spec as create_uva_blacklight_spec
from .light_presets import create_uvc_lamp_spec as create_uvc_lamp_spec
from .pir_tof import MultiZoneToFSensor as MultiZoneToFSensor
from .pir_tof import PIRMotionSensor as PIRMotionSensor
from .point_temperature import ThermistorSensor as ThermistorSensor
from .sensor_model import SensorModel as SensorModel
from .spectral_camera import MultispectralCamera as MultispectralCamera
from .spectral_camera import NIRCamera as NIRCamera
from .spectral_camera import SpectralCamera as SpectralCamera
from .spectral_camera import SWIRCamera as SWIRCamera
from .spectral_camera import ThermalCamera as ThermalCamera
from .spectral_photodiode import IRBeaconReceiver as IRBeaconReceiver
from .spectral_photodiode import SpectralColorSensor as SpectralColorSensor
from .spectral_photodiode import SpectralPhotodiode as SpectralPhotodiode
from .spectral_photodiode import UVSensor as UVSensor
from .thermal_dynamics import HeatDiffusionGrid as HeatDiffusionGrid
from .thermal_dynamics import LumpedThermalSolver as LumpedThermalSolver

try:
    import omni.ext  # noqa: F401
except ImportError:
    # Running outside of Kit (for example in standalone Warp unit tests).
    pass
else:
    from .extension import Extension as Extension
    from .multi_band_light import BlackbodyHeatLamp as BlackbodyHeatLamp
    from .multi_band_light import IRBeaconEmitter as IRBeaconEmitter
    from .multi_band_light import MultiBandLight as MultiBandLight
    from .multi_band_light import NIRIlluminatorLight as NIRIlluminatorLight
    from .multi_band_light import SolarSpectralLight as SolarSpectralLight
    from .multi_band_light import SWIRIlluminatorLight as SWIRIlluminatorLight
    from .multi_band_light import UVABlacklight as UVABlacklight
    from .multi_band_light import UVCLampLight as UVCLampLight
    from .sensor_runtime import SensorPrim as SensorPrim
    from .sensor_runtime import SensorRuntime as SensorRuntime
    from .sensor_runtime import ThermalDynamicsRuntime as ThermalDynamicsRuntime
