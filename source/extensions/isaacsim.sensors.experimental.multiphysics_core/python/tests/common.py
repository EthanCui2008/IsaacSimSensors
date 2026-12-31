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

"""Shared helpers for the tests: standalone (no Kit) package bootstrap and procedural test geometry.

The ``test_warp_*.py`` tests only need NumPy and Warp. Inside Kit the extension packages are importable by name.
Outside of Kit, :py:func:`bootstrap_extensions` loads the packages straight from the source tree, so the same
tests run with ``python -m unittest discover -s <extension>/python/tests -p "test_warp_*.py"``.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

try:
    import omni.kit.test

    TestBase = omni.kit.test.AsyncTestCase
except ImportError:
    import logging

    TestBase = unittest.IsolatedAsyncioTestCase
    # The standalone asyncio test runner reports every slow (kernel compiling) test as a slow callback.
    logging.getLogger("asyncio").setLevel(logging.ERROR)

_NAMESPACE = "isaacsim.sensors.experimental"


def bootstrap_extensions(*short_names: str) -> None:
    """Make ``isaacsim.sensors.experimental.<short_name>`` importable when running outside of Kit.

    Does nothing for packages that are already importable (inside Kit).

    Args:
        *short_names: Last component of the extension names (for example ``"multiphysics_core"``).
    """
    extensions_dir = next(parent for parent in Path(__file__).resolve().parents if parent.name == "extensions")
    for short_name in short_names:
        name = f"{_NAMESPACE}.{short_name}"
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
            continue
        except ImportError:
            pass
        # Create the missing namespace packages.
        parts = name.split(".")
        for depth in range(1, len(parts)):
            parent_name = ".".join(parts[:depth])
            if parent_name not in sys.modules:
                try:
                    importlib.import_module(parent_name)
                except ImportError:
                    parent = types.ModuleType(parent_name)
                    parent.__path__ = []
                    sys.modules[parent_name] = parent
        package_dir = extensions_dir / name / "python"
        spec = importlib.util.spec_from_file_location(
            name, package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            # Do not leave a partially initialized package behind for the next test module.
            del sys.modules[name]
            raise


def create_box(
    size: tuple[float, float, float], center: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """Create an axis-aligned box mesh.

    Args:
        size: Edge lengths along X, Y, and Z in meters.
        center: Box center in meters.

    Returns:
        Vertices (shape ``(8, 3)``) and triangle indices (shape ``(12, 3)``).
    """
    half = np.asarray(size, dtype=np.float32) * 0.5
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float32)
    vertices = corners * half + np.asarray(center, dtype=np.float32)
    indices = np.array(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
        dtype=np.int32,
    )  # fmt: skip
    return vertices, indices


def create_quad(
    center: tuple[float, float, float], u_axis: tuple[float, float, float], v_axis: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Create a rectangle made of two triangles.

    Args:
        center: Rectangle center in meters.
        u_axis: Half-extent vector along the first edge direction.
        v_axis: Half-extent vector along the second edge direction.

    Returns:
        Vertices (shape ``(4, 3)``) and triangle indices (shape ``(2, 3)``).
    """
    center, u_axis, v_axis = (np.asarray(value, dtype=np.float32) for value in (center, u_axis, v_axis))
    vertices = np.stack([center - u_axis - v_axis, center + u_axis - v_axis, center + u_axis + v_axis,
                         center - u_axis + v_axis])  # fmt: skip
    return vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)


def create_terrain(resolution: int, size: float, height: float = 0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Create a square height-field mesh in the XY plane with ``2 * resolution^2`` triangles.

    Args:
        resolution: Number of cells per side.
        size: Side length in meters.
        height: Amplitude of the random height variation in meters.
        seed: Random seed of the height variation.

    Returns:
        Vertices (shape ``((resolution + 1)^2, 3)``) and triangle indices (shape ``(2 * resolution^2, 3)``).
    """
    coordinates = np.linspace(-size * 0.5, size * 0.5, resolution + 1, dtype=np.float32)
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    z = np.random.default_rng(seed).uniform(-height, height, size=x.shape).astype(np.float32)
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(resolution), np.arange(resolution), indexing="ij")
    a = (i * (resolution + 1) + j).reshape(-1)
    b = a + resolution + 1
    indices = np.concatenate([np.stack([a, b, b + 1], axis=-1), np.stack([a, b + 1, a + 1], axis=-1)])
    return vertices, indices.astype(np.int32)
