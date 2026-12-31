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

"""Omniverse extension entry point for the spectral and thermal sensors."""

from __future__ import annotations

import carb
import omni.ext

__all__ = ["Extension"]


class Extension(omni.ext.IExt):
    """Extension entry point.

    The sensors are driven by the step manager of ``isaacsim.sensors.experimental.multiphysics_core``, so the
    extension owns no simulation callbacks of its own.
    """

    def on_startup(self, ext_id: str) -> None:
        """Initialize the extension when it is loaded.

        Args:
            ext_id: Extension identifier provided by the extension manager.
        """
        carb.log_info(f"Starting up the {ext_id} extension")

    def on_shutdown(self) -> None:
        """Clean up resources when the extension is unloaded."""
        carb.log_info("Shutting down the isaacsim.sensors.experimental.spectral_thermal extension")
