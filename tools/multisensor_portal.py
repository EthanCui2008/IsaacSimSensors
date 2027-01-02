#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live multi-band Warp GPU video-out portal for Isaac Sim Multi-Sensor extensions.

Streams a real-time 2x2 MJPEG composite over HTTP (LWIR Thermal Inferno + Kelvin HUD,
NIR-940 Night Vision, SWIR-1550 InGaAs, and Visible RGB / NDVI) directly from the
``multiphysics_core`` and ``spectral_thermal`` Warp GPU transport kernels, with live
browser controls for multi-band lights, IR-cut filter, camera orbit, and target heat.

Usage:
    PORTAL_TOKEN=secret PORTAL_PORT=8080 python3 tools/multisensor_portal.py
"""

from __future__ import annotations

import hmac
import io
import json
import math
import os
import secrets
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageDraw
import warp as wp


def _bootstrap_extensions() -> None:
    """Add the in-repo multiphysics_core and spectral_thermal extensions to sys.path."""
    repo_root = Path(__file__).resolve().parent.parent
    ext_root = repo_root / "source" / "extensions"
    import isaacsim.sensors.experimental as exp_pkg  # type: ignore[import-not-found]  # noqa: F401
    for name in ("multiphysics_core", "spectral_thermal"):
        ext_py = ext_root / f"isaacsim.sensors.experimental.{name}" / "python"
        if ext_py.is_dir():
            sub_dir = str(ext_py)
            if sub_dir not in sys.path:
                sys.path.insert(0, sub_dir)


def _ensure_namespace_packages() -> None:
    """Load in-repo extensions cleanly without Kit installed."""
    import importlib.util
    import types

    repo_root = Path(__file__).resolve().parent.parent
    ext_root = repo_root / "source" / "extensions"
    for pkg in ("isaacsim", "isaacsim.sensors", "isaacsim.sensors.experimental"):
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[pkg] = mod
            if "." in pkg:
                parent_name, child_name = pkg.rsplit(".", 1)
                setattr(sys.modules[parent_name], child_name, mod)
    for name in ("multiphysics_core", "spectral_thermal"):
        full = f"isaacsim.sensors.experimental.{name}"
        if full in sys.modules:
            continue
        init_py = ext_root / full / "python" / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            full, init_py, submodule_search_locations=[str(init_py.parent)]
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not locate extension package at {init_py}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        setattr(sys.modules["isaacsim.sensors.experimental"], name, mod)
        spec.loader.exec_module(mod)


_ensure_namespace_packages()

import isaacsim.sensors.experimental.multiphysics_core as core  # noqa: E402
import isaacsim.sensors.experimental.spectral_thermal as st  # noqa: E402
from isaacsim.sensors.experimental.multiphysics_core import (  # noqa: E402
    NUM_BANDS,
    SOLAR_AM15_BAND_IRRADIANCE,
    Band,
)

wp.config.quiet = True


# ---------------------------------------------------------------------------
# Lightweight geometry helpers (standalone, zero Kit dependency)
# ---------------------------------------------------------------------------

def _create_box(
    size: tuple[float, float, float],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    cx, cy, cz = center
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int32,
    )
    return verts, tris


def _create_quad(
    center: tuple[float, float, float],
    size_xy: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy = size_xy[0] * 0.5, size_xy[1] * 0.5
    verts = np.array(
        [
            [cx - hx, cy - hy, cz],
            [cx + hx, cy - hy, cz],
            [cx + hx, cy + hy, cz],
            [cx - hx, cy + hy, cz],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return verts, tris


# ---------------------------------------------------------------------------
# Fast colormaps (Inferno for LWIR thermal, RdYlGn for NDVI)
# ---------------------------------------------------------------------------

def _build_lut(anchors: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    pos = np.array([a[0] for a in anchors], dtype=np.float32)
    cols = np.array([a[1] for a in anchors], dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(xs, pos, cols[:, c]), 0, 255).astype(np.uint8)
    return lut


INFERNO_LUT = _build_lut(
    [
        (0.00, (0, 0, 4)),
        (0.14, (27, 12, 65)),
        (0.29, (74, 12, 107)),
        (0.43, (120, 28, 109)),
        (0.57, (165, 44, 96)),
        (0.71, (207, 68, 70)),
        (0.85, (237, 105, 37)),
        (0.94, (251, 155, 6)),
        (1.00, (252, 255, 164)),
    ]
)

NDVI_LUT = _build_lut(
    [
        (0.00, (35, 60, 150)),   # water / negative NDVI
        (0.45, (140, 105, 70)),  # soil / concrete / dead grass (~0)
        (0.60, (215, 200, 75)),  # sparse vegetation
        (0.78, (80, 185, 60)),   # healthy vegetation
        (1.00, (15, 115, 35)),   # dense chlorophyll
    ]
)


def _tonemap_gray(arr: np.ndarray, floor_scale: float = 0.05) -> np.ndarray:
    arr = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    hi = max(float(np.percentile(arr, 99.5)), floor_scale)
    norm = np.clip(arr / hi, 0.0, 1.0)
    gamma = np.power(norm, 1.0 / 2.2)
    u8 = (gamma * 255.0).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def _tonemap_rgb(sig: np.ndarray) -> np.ndarray:
    # MultispectralCamera channels: 0=B, 1=G, 2=R, 3=RedEdge, 4=NIR850
    rgb = np.stack([sig[..., 2], sig[..., 1], sig[..., 0]], axis=-1)
    rgb = np.maximum(np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    hi = max(float(np.percentile(rgb, 99.5)), 0.05)
    norm = np.clip(rgb / hi, 0.0, 1.0)
    gamma = np.power(norm, 1.0 / 2.2)
    return (gamma * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Multi-band Warp simulation engine
# ---------------------------------------------------------------------------

class MultiBandSimEngine:
    """Runs the 10-band Warp transport loop and produces 2x2 JPEG composites."""

    def __init__(self, width: int = 160, height: int = 120, target_fps: float = 20.0) -> None:
        self._lock = threading.Lock()
        self._w = width
        self._h = height
        self._target_fps = target_fps
        self._stop = threading.Event()

        # Interactive state
        self._state: dict[str, Any] = {
            "solar": True,
            "nir940": True,
            "swir1550": True,
            "uva": True,
            "uvc": True,
            "ir_cut": False,
            "heat_diffusion": True,
            "view_mode": "rgb",  # "rgb" | "ndvi"
            "auto_orbit": True,
            "yaw_deg": 0.0,
            "pitch_deg": -18.0,
            "distance_m": 6.5,
            "target_temp_k": 385.0,
        }

        # Telemetry
        self._telemetry: dict[str, Any] = {
            "device": "initializing",
            "step_ms": 0.0,
            "fps": 0.0,
            "triangles": 0,
            "t_min_k": 293.15,
            "t_max_k": 293.15,
            "t_center_k": 293.15,
            "t_glass_k": 295.0,
            "uvc_w_m2": 0.0,
            "frame_count": 0,
        }
        self._reset_heat_flag = False
        self._latest_jpeg: bytes = b""
        self._frame_cond = threading.Condition()

        self._build_scene()
        self._thread = threading.Thread(target=self._loop, name="warp-portal", daemon=True)
        self._thread.start()

    def _build_scene(self) -> None:
        self.cache = core.WarpSceneCache()
        self.cache.set_ambient(temperature_k=290.0)

        # Fluorescent material: UV-A (365 nm) -> bright VIS_G emission
        fluor_mat = self.cache.registry.add_variant(
            "paper",
            fluorescence_yield=0.85,
            fluorescence_src_band=int(Band.UV_A),
            fluorescence_dst_band=int(Band.VIS_G),
        )

        # Ground + material zones
        self.cache.add_mesh_raw(*_create_quad((0.0, 0.0, 0.0), (20.0, 20.0)), "dirt", temperature_k=291.0, name="ground")
        # Subdivided thermal floor tiles (12x12 = 144 tiles) driven by HeatDiffusionGrid for live thermal halo & footprints
        self._grid_nx, self._grid_ny, self._grid_nz = 16, 16, 6
        self._grid_cell_m = 0.45
        self._grid_origin = (-3.6, -3.2, 0.0)
        self._tile_objs: list[tuple[int, int, int, float]] = []
        for ix in range(self._grid_nx):
            for iy in range(self._grid_ny):
                tx = self._grid_origin[0] + (ix + 0.5) * self._grid_cell_m
                ty = self._grid_origin[1] + (iy + 0.5) * self._grid_cell_m
                # Assign material matching the underlying scene zone so RGB/NDVI/SWIR stay realistic
                if -3.4 <= tx <= -0.2 and -2.8 <= ty <= -0.2:
                    mat, base_t = "leaf_grass", 292.0
                elif 0.2 <= tx <= 3.4 and -2.8 <= ty <= -0.2:
                    mat, base_t = "dead_leaf_grass", 294.0
                elif -1.8 <= tx <= 1.8 and 0.7 <= ty <= 2.9:
                    mat, base_t = "water", 287.0
                else:
                    mat, base_t = "dirt", 291.0
                oid = self.cache.add_mesh_raw(
                    *_create_quad((tx, ty, 0.012), (self._grid_cell_m * 0.995, self._grid_cell_m * 0.995)),
                    mat,
                    temperature_k=base_t,
                    name=f"tile_{ix}_{iy}",
                )
                self._tile_objs.append((oid, ix, iy, base_t))

        # Concrete back wall + low-emissivity aluminum reflector panel (thermal mirror!)
        self.back_wall_obj = self.cache.add_mesh_raw(
            *_create_box((8.0, 0.25, 3.0), (0.0, 3.6, 1.5)), "concrete", temperature_k=293.0, name="back_wall"
        )
        self.mirror_obj = self.cache.add_mesh_raw(
            *_create_box((2.2, 0.08, 1.8), (2.2, 3.4, 1.1)), "aluminum", temperature_k=294.0, name="aluminum_mirror"
        )

        # Clear glass pane (transparent in VIS/NIR/SWIR, blocks LWIR & UV-C!)
        self.glass_obj = self.cache.add_mesh_raw(
            *_create_box((2.0, 0.05, 1.6), (-1.4, -0.1, 0.9)), "clear_glass", temperature_k=295.0, name="glass_pane"
        )

        # Fluorescent sign box (glows bright green under UV-A blacklight!)
        self.cache.add_mesh_raw(*_create_box((1.0, 0.25, 1.0), (-2.6, 1.8, 0.65)), fluor_mat, temperature_k=293.0, name="fluor_box")

        # Dynamic hot target behind glass + warm human-like figure
        self.hot_obj = self.cache.add_mesh_raw(
            *_create_box((0.7, 0.7, 0.9)),
            "iron",
            dynamic=True,
            temperature_k=self._state["target_temp_k"],
            position=[-1.4, 1.2, 0.6],
            name="hot_reactor",
        )
        self.person_obj = self.cache.add_mesh_raw(
            *_create_box((0.45, 0.35, 1.65)),
            "skin",
            dynamic=True,
            temperature_k=309.5,
            position=[1.3, 0.4, 0.85],
            name="person",
        )

        # Basic live heat diffusion:
        # 1) 3D Warp HeatDiffusionGrid drives floor thermal halo & moving person footprints
        self.heat_grid = st.HeatDiffusionGrid(
            origin=self._grid_origin,
            cell_size_m=self._grid_cell_m,
            resolution=(self._grid_nx, self._grid_ny, self._grid_nz),
            diffusivity_m2_per_s=0.06,  # Effective convective+conductive spread visible in real time
            ambient_temperature_k=291.0,
            device=self.cache.device,
        )
        self._heat_source_np = np.zeros((self._grid_nx, self._grid_ny, self._grid_nz), dtype=np.float32)

        # 2) LumpedThermalSolver couples hot_reactor -> nearby glass_pane & back_wall
        self.thermal_net = st.LumpedThermalSolver(ambient_temperature_k=292.0)
        self._node_reactor = self.thermal_net.add_node(
            self.hot_obj,
            heat_capacity_j_per_k=250.0,
            convection_w_per_k=8.0,
            radiative_area_m2=2.5,
            emissivity=0.75,
            temperature_k=self._state["target_temp_k"],
        )
        self._node_glass = self.thermal_net.add_node(
            self.glass_obj,
            heat_capacity_j_per_k=140.0,
            convection_w_per_k=12.0,
            radiative_area_m2=3.2,
            emissivity=0.92,
            temperature_k=295.0,
        )
        self._node_wall = self.thermal_net.add_node(
            self.back_wall_obj,
            heat_capacity_j_per_k=600.0,
            convection_w_per_k=18.0,
            radiative_area_m2=12.0,
            emissivity=0.90,
            temperature_k=293.0,
        )
        self.thermal_net.add_link(self._node_reactor, self._node_glass, conductance_w_per_k=14.0)
        self.thermal_net.add_link(self._node_reactor, self._node_wall, conductance_w_per_k=10.0)

        # Multi-band lights
        self._light_specs = {
            "solar": st.create_solar_spec(irradiance_scale=1.0),
            "nir940": st.create_nir_illuminator_spec(940, power_w=25.0, cone_angle_deg=55.0),
            "swir1550": st.create_swir_illuminator_spec(power_w=30.0, cone_angle_deg=60.0),
            "uva": st.create_uva_blacklight_spec(power_w=35.0, visible_leak=0.015),
            "uvc": st.create_uvc_lamp_spec(power_w=15.0),
        }
        self._light_ids: dict[str, int] = {
            "solar": st.add_light_to_cache(
                self.cache, self._light_specs["solar"], direction=[0.35, 0.25, -1.0], name="solar"
            ),
            "nir940": st.add_light_to_cache(
                self.cache, self._light_specs["nir940"], position=[0.0, -4.0, 2.8], direction=[0.0, 1.0, -0.45], name="nir940"
            ),
            "swir1550": st.add_light_to_cache(
                self.cache, self._light_specs["swir1550"], position=[1.5, -3.5, 2.8], direction=[-0.2, 1.0, -0.5], name="swir1550"
            ),
            "uva": st.add_light_to_cache(
                self.cache, self._light_specs["uva"], position=[-2.4, -0.5, 2.2], name="uva"
            ),
            "uvc": st.add_light_to_cache(
                self.cache, self._light_specs["uvc"], position=[-1.4, 1.5, 1.6], name="uvc"
            ),
        }

        # Sensors (all share one WarpSceneCache!)
        self.thermal_cam = st.ThermalCamera.flir_lepton(
            width=self._w, height=self._h, horizontal_fov_deg=57.0, update_rate_hz=0.0
        )
        self.nir_cam = st.NIRCamera(
            width=self._w, height=self._h, horizontal_fov_deg=57.0, ir_cut_enabled=False, update_rate_hz=0.0
        )
        self.swir_cam = st.SWIRCamera(
            width=self._w, height=self._h, horizontal_fov_deg=57.0, swir_only=True, update_rate_hz=0.0
        )
        self.multi_cam = st.MultispectralCamera(
            width=self._w, height=self._h, horizontal_fov_deg=57.0, update_rate_hz=0.0
        )
        self.uvc_sensor = st.UVSensor.uvtron()
        self.cameras = [self.thermal_cam, self.nir_cam, self.swir_cam, self.multi_cam]

        self.cache.sync()
        self._telemetry["device"] = str(self.cache.device)
        self._telemetry["triangles"] = int(self.cache.num_triangles)

    def get_state_and_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {"state": dict(self._state), "telemetry": dict(self._telemetry)}

    def update_state(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key in ("solar", "nir940", "swir1550", "uva", "uvc", "ir_cut", "heat_diffusion", "auto_orbit"):
                if key in patch:
                    self._state[key] = bool(patch[key])
            if patch.get("reset_heat"):
                self._reset_heat_flag = True
            if "view_mode" in patch and patch["view_mode"] in ("rgb", "ndvi"):
                self._state["view_mode"] = str(patch["view_mode"])
            if "yaw_deg" in patch:
                self._state["yaw_deg"] = float(np.clip(float(patch["yaw_deg"]), -180.0, 180.0))
            if "pitch_deg" in patch:
                self._state["pitch_deg"] = float(np.clip(float(patch["pitch_deg"]), -45.0, 10.0))
            if "distance_m" in patch:
                self._state["distance_m"] = float(np.clip(float(patch["distance_m"]), 3.0, 14.0))
            if "target_temp_k" in patch:
                self._state["target_temp_k"] = float(np.clip(float(patch["target_temp_k"]), 275.0, 600.0))
            return dict(self._state)

    def get_frame(self, timeout: float = 1.0) -> bytes:
        with self._frame_cond:
            if not self._latest_jpeg:
                self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _compose_quad(
        self,
        lwir_k: np.ndarray,
        nir_img: np.ndarray,
        swir_img: np.ndarray,
        multi_sig: np.ndarray,
        state: dict[str, Any],
        step_ms: float,
        fps: float,
        uvc_w_m2: float,
    ) -> tuple[bytes, float, float, float]:
        # 1) LWIR Thermal Inferno colormap
        t_min = float(np.min(lwir_k))
        t_max = float(np.max(lwir_k))
        t_center = float(lwir_k[lwir_k.shape[0] // 2, lwir_k.shape[1] // 2])
        lo = min(285.0, t_min)
        hi = max(t_max, lo + 15.0)
        idx = np.clip(((lwir_k - lo) / (hi - lo)) * 255.0, 0, 255).astype(np.uint8)
        lwir_rgb = INFERNO_LUT[idx]

        # 2) NIR-940
        nir_rgb = _tonemap_gray(nir_img, floor_scale=0.02)

        # 3) SWIR-1550
        swir_rgb = _tonemap_gray(swir_img, floor_scale=0.02)

        # 4) Visible RGB or NDVI
        if state["view_mode"] == "ndvi":
            ndvi = self.multi_cam.compute_ndvi(SOLAR_AM15_BAND_IRRADIANCE)
            n_idx = np.clip(((ndvi + 1.0) * 0.5) * 255.0, 0, 255).astype(np.uint8)
            fourth_rgb = NDVI_LUT[n_idx]
            fourth_label = "NDVI (-1..+1) | Green=Live Grass"
        else:
            fourth_rgb = _tonemap_rgb(multi_sig)
            fourth_label = "VISIBLE RGB | UV-A Fluor Box Left"

        pw, ph = 320, 240
        canvas = Image.new("RGB", (pw * 2, ph * 2), (10, 12, 16))
        tiles = [
            (lwir_rgb, 0, 0, f"LWIR THERMAL (8-14um) | {t_min:.1f}..{t_max:.1f}K"),
            (nir_rgb, pw, 0, f"NIR-940 NIGHT VISION | IR-CUT: {'ON' if state['ir_cut'] else 'OFF'}"),
            (swir_rgb, 0, ph, "SWIR-1550 InGaAs | Dark=Water Pool"),
            (fourth_rgb, pw, ph, fourth_label),
        ]
        draw = ImageDraw.Draw(canvas)
        for arr, ox, oy, label in tiles:
            tile_img = Image.fromarray(arr, mode="RGB").resize((pw, ph), Image.Resampling.BILINEAR)
            canvas.paste(tile_img, (ox, oy))
            draw.rectangle([ox, oy, ox + pw, oy + 20], fill=(12, 14, 20))
            draw.text((ox + 6, oy + 5), label, fill=(235, 242, 255))

        # Thermal crosshair & center readout
        cx, cy = pw // 2, ph // 2
        draw.line([(cx - 8, cy), (cx + 8, cy)], fill=(255, 255, 255), width=1)
        draw.line([(cx, cy - 8), (cx, cy + 8)], fill=(255, 255, 255), width=1)
        draw.rectangle([4, ph - 22, 215, ph - 4], fill=(12, 14, 20))
        draw.text(
            (8, ph - 18),
            f"CTR: {t_center:.1f}K ({t_center - 273.15:.1f}C)",
            fill=(255, 210, 110),
        )

        # Divider lines + bottom HUD bar
        draw.line([(pw, 0), (pw, ph * 2)], fill=(45, 55, 72), width=2)
        draw.line([(0, ph), (pw * 2, ph)], fill=(45, 55, 72), width=2)
        hud = f"GPU: {self.cache.device} | Warp: {step_ms:.2f} ms/step | {fps:.1f} FPS | UV-C: {uvc_w_m2:.3f} W/m2"
        draw.rectangle([0, ph * 2 - 20, pw * 2, ph * 2], fill=(10, 12, 18))
        draw.text((8, ph * 2 - 15), hud, fill=(130, 235, 190))

        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=82)
        return buf.getvalue(), t_min, t_max, t_center

    def _loop(self) -> None:
        zeros = np.zeros(NUM_BANDS, dtype=np.float32)
        t0 = time.perf_counter()
        last_frame_t = t0
        ema_fps = self._target_fps
        frame_num = 0
        min_period = 1.0 / max(self._target_fps, 1.0)

        while not self._stop.is_set():
            loop_start = time.perf_counter()
            sim_t = loop_start - t0

            with self._lock:
                state = dict(self._state)
                if state["auto_orbit"]:
                    yaw = 48.0 * math.sin(sim_t * 0.35)
                    self._state["yaw_deg"] = yaw
                    state["yaw_deg"] = yaw

            # Update lights
            for name, lid in self._light_ids.items():
                power = self._light_specs[name].band_power if state[name] else zeros
                self.cache.set_light_power(lid, power)

            # Gently animate moving person
            px = 1.3 + 0.55 * math.sin(sim_t * 0.8)
            py = 0.4 + 0.45 * math.cos(sim_t * 0.8)
            self.cache.set_object_pose(self.person_obj, [px, py, 0.85], [1.0, 0.0, 0.0, 0.0])

            # Step basic heat diffusion (HeatDiffusionGrid floor halo + LumpedThermalSolver glass/wall warming)
            with self._lock:
                do_reset = self._reset_heat_flag
                self._reset_heat_flag = False
            if do_reset:
                self.heat_grid.set_temperature(
                    np.full((self._grid_nx, self._grid_ny, self._grid_nz), 291.0, dtype=np.float32)
                )
                self.thermal_net.set_temperature(self._node_glass, 295.0)
                self.thermal_net.set_temperature(self._node_wall, 293.0)

            if state["heat_diffusion"]:
                # Clamp reactor node to user target temp & advance coupled glass/wall network
                self.thermal_net.set_temperature(self._node_reactor, state["target_temp_k"])
                net_temps = self.thermal_net.step(self.cache, 0.25)
                self.cache.set_object_temperature(self.hot_obj, state["target_temp_k"])
                glass_temp_k = float(net_temps[self._node_glass])

                # Inject heat source at reactor (-1.4, 1.2) and moving person (px, py) into 3D diffusion grid
                self._heat_source_np.fill(0.0)
                rx, ry, _ = self.heat_grid.compute_cell_index([-1.4, 1.2, 0.1])
                reactor_delta = max(0.0, state["target_temp_k"] - 291.0)
                self._heat_source_np[max(0, rx - 1) : rx + 2, max(0, ry - 1) : ry + 2, 0:2] = reactor_delta * 0.35
                p_ix, p_iy, _ = self.heat_grid.compute_cell_index([px, py, 0.1])
                self._heat_source_np[p_ix, p_iy, 0] += 8.0
                self.heat_grid.set_source(self._heat_source_np)
                self.heat_grid.step(0.18)

                # Read grid once: mild ambient relaxation prevents unbounded heating under constant source
                grid_full = 291.0 + 0.985 * (self.heat_grid.temperature - 291.0)
                self.heat_grid.set_temperature(grid_full)
                grid_slice = grid_full[:, :, 0]
                for oid, ix, iy, base_t in self._tile_objs:
                    delta_t = float(grid_slice[ix, iy]) - 291.0
                    self.cache.set_object_temperature(oid, min(base_t + delta_t, state["target_temp_k"]))
            else:
                self.cache.set_object_temperature(self.hot_obj, state["target_temp_k"])
                self.cache.set_object_temperature(self.glass_obj, 295.0)
                self.cache.set_object_temperature(self.back_wall_obj, 293.0)
                glass_temp_k = 295.0
                for oid, _ix, _iy, base_t in self._tile_objs:
                    self.cache.set_object_temperature(oid, base_t)

            # Camera rig orbit
            yaw_rad = math.radians(state["yaw_deg"])
            pitch_rad = math.radians(state["pitch_deg"])
            dist = state["distance_m"]
            target = [0.0, 1.0, 0.8]
            horiz = dist * math.cos(pitch_rad)
            eye = [
                target[0] + horiz * math.sin(yaw_rad),
                target[1] - horiz * math.cos(yaw_rad),
                max(0.4, target[2] - dist * math.sin(pitch_rad)),
            ]
            self.nir_cam.set_ir_cut(state["ir_cut"])
            for cam in self.cameras:
                cam.look_at(eye, target)
            self.uvc_sensor.look_at(eye, target)

            # Timed GPU step
            wp.synchronize_device(self.cache.device)
            gpu_start = time.perf_counter()
            self.cache.sync()
            dt = 1.0 / 60.0
            for cam in self.cameras:
                cam.step(self.cache, dt)
            self.uvc_sensor.step(self.cache, dt)
            wp.synchronize_device(self.cache.device)
            step_ms = (time.perf_counter() - gpu_start) * 1.0e3

            lwir_k = self.thermal_cam.get_temperature()
            nir_img = self.nir_cam.get_image()
            swir_img = self.swir_cam.get_image()
            multi_sig = self.multi_cam.get_signal()
            uvc_val = float(self.uvc_sensor.get_irradiance()[int(Band.UV_C)])

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - last_frame_t, 1e-4)
            ema_fps = 0.85 * ema_fps + 0.15 * inst_fps
            last_frame_t = now
            frame_num += 1

            jpeg, t_min, t_max, t_center = self._compose_quad(
                lwir_k, nir_img, swir_img, multi_sig, state, step_ms, ema_fps, uvc_val
            )
            with self._lock:
                self._telemetry.update(
                    {
                        "step_ms": round(step_ms, 3),
                        "fps": round(ema_fps, 1),
                        "t_min_k": round(t_min, 2),
                        "t_max_k": round(t_max, 2),
                        "t_center_k": round(t_center, 2),
                        "t_glass_k": round(glass_temp_k, 2),
                        "uvc_w_m2": round(uvc_val, 4),
                        "frame_count": frame_num,
                    }
                )
            with self._frame_cond:
                self._latest_jpeg = jpeg
                self._frame_cond.notify_all()

            sleep_s = min_period - (time.perf_counter() - loop_start)
            if sleep_s > 0.001:
                self._stop.wait(sleep_s)


# ---------------------------------------------------------------------------
# Token-protected HTTP server + interactive HTML UI
# ---------------------------------------------------------------------------

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Isaac Sim Multi-Band Sensor Portal</title>
<style>
  :root { color-scheme: dark; --bg:#0b0f17; --card:#131a26; --border:#243047; --accent:#38bdf8; --text:#e2e8f0; --muted:#94a3b8; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:12px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }
  header h1 { margin:0; font-size:16px; letter-spacing:0.3px; }
  .pill { background:#182436; border:1px solid var(--border); border-radius:999px; padding:4px 10px; font-size:12px; color:#7dd3fc; font-family:ui-monospace,monospace; }
  main { display:grid; grid-template-columns:minmax(320px, 1fr) 310px; gap:16px; padding:16px 20px; max-width:1360px; margin:0 auto; }
  @media (max-width:960px) { main { grid-template-columns:1fr; } }
  .viewport { background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; }
  .viewport img { width:100%; height:auto; display:block; background:#05070b; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; display:flex; flex-direction:column; gap:14px; }
  .section h2 { margin:0 0 8px 0; font-size:12px; text-transform:uppercase; letter-spacing:0.8px; color:var(--muted); }
  .grid-btns { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  button.toggle { background:#1a2333; color:var(--text); border:1px solid var(--border); border-radius:7px; padding:8px 10px; font-size:12px; cursor:pointer; text-align:left; transition:all .12s; }
  button.toggle.on { background:#14364e; border-color:var(--accent); color:#e0f2fe; font-weight:600; }
  .slider-row { display:flex; flex-direction:column; gap:3px; margin-bottom:8px; font-size:12px; }
  .slider-row .lbl { display:flex; justify-content:space-between; color:var(--muted); }
  input[type=range] { width:100%; accent-color:var(--accent); }
  .stats { display:grid; grid-template-columns:1fr 1fr; gap:6px; font-family:ui-monospace,monospace; font-size:11px; }
  .stat { background:#0e141f; border:1px solid var(--border); border-radius:6px; padding:6px 8px; }
  .stat span { display:block; color:var(--muted); font-size:10px; }
  .note { font-size:11px; color:var(--muted); line-height:1.45; }
</style>
</head>
<body>
<header>
  <h1>Isaac Sim Multi-Band Warp Sensor Portal</h1>
  <div id="gpu-pill" class="pill">Connecting...</div>
</header>
<main>
  <div class="viewport">
    <img id="stream" src="/stream.mjpg?token=__TOKEN__" alt="Live 2x2 Multi-Band Stream" />
  </div>
  <div class="panel">
    <div class="section">
      <h2>Multi-Band Lights</h2>
      <div class="grid-btns">
        <button class="toggle" data-key="solar">Solar AM1.5</button>
        <button class="toggle" data-key="nir940">NIR-940 Spot</button>
        <button class="toggle" data-key="swir1550">SWIR-1550</button>
        <button class="toggle" data-key="uva">UV-A 365nm</button>
        <button class="toggle" data-key="uvc">UV-C 254nm</button>
        <button class="toggle" data-key="ir_cut">IR-Cut Filter</button>
      </div>
    </div>
    <div class="section">
      <h2>Viewport &amp; Thermal Physics</h2>
      <div class="grid-btns" style="margin-bottom:10px;">
        <button class="toggle" id="btn-mode">Mode: RGB</button>
        <button class="toggle" data-key="auto_orbit">Auto-Orbit</button>
        <button class="toggle" data-key="heat_diffusion">Heat Diffusion</button>
        <button class="toggle" id="btn-reset-heat">Reset Heat</button>
      </div>
      <div class="slider-row">
        <div class="lbl"><span>Hot Target Temp</span><strong id="val-temp">385 K</strong></div>
        <input type="range" id="sl-temp" min="280" max="520" step="1" value="385" />
      </div>
      <div class="slider-row">
        <div class="lbl"><span>Camera Yaw</span><strong id="val-yaw">0°</strong></div>
        <input type="range" id="sl-yaw" min="-180" max="180" step="1" value="0" />
      </div>
      <div class="slider-row">
        <div class="lbl"><span>Camera Pitch</span><strong id="val-pitch">-18°</strong></div>
        <input type="range" id="sl-pitch" min="-40" max="5" step="1" value="-18" />
      </div>
      <div class="slider-row">
        <div class="lbl"><span>Distance</span><strong id="val-dist">6.5 m</strong></div>
        <input type="range" id="sl-dist" min="3.5" max="12" step="0.2" value="6.5" />
      </div>
    </div>
    <div class="section">
      <h2>Live GPU Telemetry</h2>
      <div class="stats">
        <div class="stat"><span>Warp Step</span><strong id="st-ms">--</strong></div>
        <div class="stat"><span>Stream FPS</span><strong id="st-fps">--</strong></div>
        <div class="stat"><span>LWIR Center</span><strong id="st-ctr">--</strong></div>
        <div class="stat"><span>LWIR Range</span><strong id="st-rng">--</strong></div>
        <div class="stat"><span>Glass Pane T</span><strong id="st-glass">--</strong></div>
        <div class="stat"><span>UV-C Sensor</span><strong id="st-uvc">--</strong></div>
      </div>
    </div>
    <div class="note">
      <strong>Try this:</strong> Turn <em>Solar</em> OFF &rarr; scene goes dark in RGB while <em>NIR-940</em> stays bright (toggle <em>IR-Cut</em> to block it), <em>UV-A</em> makes the left fluorescent box glow green, <em>LWIR</em> is blocked by the glass pane in front of the hot reactor, and <em>SWIR-1550</em> turns the water pool black.
    </div>
  </div>
</main>
<script>
const TOKEN = "__TOKEN__";
let curState = {};

async function postControl(patch) {
  const res = await fetch("/api/control?token=" + encodeURIComponent(TOKEN), {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(patch),
  });
  if (res.ok) {
    curState = await res.json();
    renderControls();
  }
}

function renderControls() {
  document.querySelectorAll("button.toggle[data-key]").forEach(btn => {
    const k = btn.dataset.key;
    btn.classList.toggle("on", !!curState[k]);
  });
  const modeBtn = document.getElementById("btn-mode");
  const isNdvi = curState.view_mode === "ndvi";
  modeBtn.textContent = isNdvi ? "Mode: NDVI" : "Mode: RGB";
  modeBtn.classList.toggle("on", isNdvi);

  if (curState.target_temp_k !== undefined) {
    document.getElementById("sl-temp").value = curState.target_temp_k;
    document.getElementById("val-temp").textContent = Math.round(curState.target_temp_k) + " K (" + Math.round(curState.target_temp_k - 273.15) + "°C)";
  }
  if (curState.yaw_deg !== undefined) {
    document.getElementById("sl-yaw").value = Math.round(curState.yaw_deg);
    document.getElementById("val-yaw").textContent = Math.round(curState.yaw_deg) + "°";
  }
  if (curState.pitch_deg !== undefined) {
    document.getElementById("sl-pitch").value = Math.round(curState.pitch_deg);
    document.getElementById("val-pitch").textContent = Math.round(curState.pitch_deg) + "°";
  }
  if (curState.distance_m !== undefined) {
    document.getElementById("sl-dist").value = curState.distance_m;
    document.getElementById("val-dist").textContent = Number(curState.distance_m).toFixed(1) + " m";
  }
}

document.querySelectorAll("button.toggle[data-key]").forEach(btn => {
  btn.addEventListener("click", () => {
    const k = btn.dataset.key;
    postControl({[k]: !curState[k]});
  });
});

document.getElementById("btn-mode").addEventListener("click", () => {
  postControl({view_mode: curState.view_mode === "ndvi" ? "rgb" : "ndvi"});
});

document.getElementById("btn-reset-heat").addEventListener("click", () => {
  postControl({reset_heat: true});
});

document.getElementById("sl-temp").addEventListener("input", e => postControl({target_temp_k: Number(e.target.value)}));
document.getElementById("sl-yaw").addEventListener("input", e => postControl({auto_orbit: false, yaw_deg: Number(e.target.value)}));
document.getElementById("sl-pitch").addEventListener("input", e => postControl({pitch_deg: Number(e.target.value)}));
document.getElementById("sl-dist").addEventListener("input", e => postControl({distance_m: Number(e.target.value)}));

async function poll() {
  try {
    const res = await fetch("/api/state?token=" + encodeURIComponent(TOKEN));
    if (!res.ok) return;
    const data = await res.json();
    curState = data.state;
    renderControls();
    const t = data.telemetry;
    document.getElementById("gpu-pill").textContent = t.device + " · " + t.step_ms.toFixed(2) + " ms/step";
    document.getElementById("st-ms").textContent = t.step_ms.toFixed(3) + " ms";
    document.getElementById("st-fps").textContent = t.fps.toFixed(1) + " FPS";
    document.getElementById("st-ctr").textContent = t.t_center_k.toFixed(1) + " K";
    document.getElementById("st-rng").textContent = t.t_min_k.toFixed(0) + "-" + t.t_max_k.toFixed(0) + " K";
    document.getElementById("st-glass").textContent = t.t_glass_k.toFixed(1) + " K";
    document.getElementById("st-uvc").textContent = t.uvc_w_m2.toFixed(4) + " W/m²";
  } catch (err) {}
}
poll();
setInterval(poll, 500);
</script>
</body>
</html>
"""


def make_handler(engine: MultiBandSimEngine, token: str) -> type[BaseHTTPRequestHandler]:
    html_bytes = INDEX_HTML.replace("__TOKEN__", token).encode("utf-8")

    class PortalHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _authorized(self, query: dict[str, list[str]]) -> bool:
            got = query.get("token", [""])[0]
            if not got:
                got = self.headers.get("X-Portal-Token", "")
            return hmac.compare_digest(got, token)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if parsed.path == "/health":
                snap = engine.get_state_and_telemetry()["telemetry"]
                self._send_json({"ok": True, "device": snap["device"], "frames": snap["frame_count"]})
                return
            if not self._authorized(query):
                self._send_json({"error": "unauthorized: pass ?token=..."}, status=HTTPStatus.UNAUTHORIZED)
                return
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if parsed.path == "/api/state":
                self._send_json(engine.get_state_and_telemetry())
                return
            if parsed.path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                try:
                    while True:
                        frame = engine.get_frame(timeout=1.0)
                        if not frame:
                            continue
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(frame)).encode("ascii")
                            + b"\r\n\r\n"
                            + frame
                            + b"\r\n"
                        )
                        self.wfile.flush()
                        time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError):
                    return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if not self._authorized(query):
                self._send_json({"error": "unauthorized"}, status=HTTPStatus.UNAUTHORIZED)
                return
            if parsed.path == "/api/control":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 16384))
                try:
                    patch = json.loads(raw.decode("utf-8")) if raw else {}
                except json.JSONDecodeError:
                    self._send_json({"error": "invalid json"}, status=HTTPStatus.BAD_REQUEST)
                    return
                updated = engine.update_state(patch)
                self._send_json(updated)
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    return PortalHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    host = os.environ.get("PORTAL_HOST", "0.0.0.0")
    port = int(os.environ.get("PORTAL_PORT", "8080"))
    token = os.environ.get("PORTAL_TOKEN") or secrets.token_urlsafe(18)

    engine = MultiBandSimEngine(width=160, height=120, target_fps=20.0)
    # Wait for first GPU frame before declaring ready
    engine.get_frame(timeout=30.0)
    server = ReusableThreadingHTTPServer((host, port), make_handler(engine, token))
    print(f"Multisensor portal listening on {host}:{port} (device={engine.cache.device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        server.server_close()


if __name__ == "__main__":
    main()
