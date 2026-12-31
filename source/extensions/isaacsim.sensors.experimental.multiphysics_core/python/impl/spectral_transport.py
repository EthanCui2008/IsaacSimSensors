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

"""Unified 10-band spectral and thermal radiative transport on the Warp scene cache.

One set of Warp functions evaluates, for all bands at once:

- primary visibility against the merged static BVH and the dynamic meshes,
- per-band pass-through of transparent surfaces (for example glass passes visible and near-infrared light but
  stops UV-C and LWIR),
- band-masked direct illumination from the multi-band lights with per-band shadow transmittance,
- fluorescence (irradiance in an excitation band re-emitted in another band),
- thermal self-emission from the Planck look-up table, and
- one specular bounce so that smooth, low-emissivity surfaces mirror their thermal surroundings.

Sensor conventions: the sensor frame has ``+X`` forward, ``+Y`` left, and ``+Z`` up. Orientations are ``wxyz``
quaternions. Radiance is band-integrated, in W / m^2 / sr; irradiance is in W / m^2.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .bands import NUM_BANDS
from .warp_scene_cache import SceneData, WarpSceneCache, vec10

__all__ = [
    "launch_contact_temperature",
    "launch_irradiance",
    "launch_light_irradiance",
    "launch_spectral_camera",
    "launch_time_of_flight",
    "to_wp_quat",
]

RAY_EPSILON = 1.0e-4
MAX_SHADOW_SURFACES = 4
PI = 3.14159265358979
GOLDEN_ANGLE = 2.39996322972865

LIGHT_POINT = wp.constant(0)
LIGHT_SPOT = wp.constant(1)
LIGHT_AREA = wp.constant(2)
LIGHT_DISTANT = wp.constant(3)


@wp.struct
class SurfaceHit:
    """Closest surface hit of a ray."""

    hit: wp.int32
    t: wp.float32
    position: wp.vec3
    normal: wp.vec3
    object_id: wp.int32


@wp.func
def max_component(v: vec10) -> float:
    """Return the largest component of a band vector."""
    result = v[0]
    for i in range(1, NUM_BANDS):
        result = wp.max(result, v[i])
    return result


@wp.func
def trace_ray(scene: SceneData, origin: wp.vec3, direction: wp.vec3, max_t: float) -> SurfaceHit:
    """Find the closest hit of a ray against the static BVH and all dynamic meshes.

    The returned normal is the unit geometric normal flipped to face the ray origin.
    """
    hit = SurfaceHit()
    hit.hit = 0
    hit.t = max_t
    hit.object_id = -1
    normal = wp.vec3(0.0, 0.0, 1.0)
    if scene.has_static_mesh == 1:
        query = wp.mesh_query_ray(scene.static_mesh, origin, direction, max_t)
        if query.result:
            hit.hit = 1
            hit.t = query.t
            normal = query.normal
            hit.object_id = scene.static_face_object[query.face]
    for i in range(scene.num_dynamic):
        inverse = scene.dynamic_inv_xform[i]
        local_origin = wp.transform_point(inverse, origin)
        local_direction = wp.transform_vector(inverse, direction)
        dynamic_query = wp.mesh_query_ray(scene.dynamic_mesh[i], local_origin, local_direction, hit.t)
        if dynamic_query.result:
            hit.hit = 1
            hit.t = dynamic_query.t
            normal = wp.transform_vector(scene.dynamic_xform[i], dynamic_query.normal)
            hit.object_id = scene.dynamic_object[i]
    if hit.hit == 1:
        normal = wp.normalize(normal)
        if wp.dot(normal, direction) > 0.0:
            normal = -normal
        hit.normal = normal
        hit.position = origin + direction * hit.t
    return hit


@wp.func
def lookup_planck(scene: SceneData, temperature: float) -> vec10:
    """Return the blackbody band radiance at a temperature by linear interpolation of the look-up table."""
    x = wp.clamp(temperature * scene.planck_inv_step, 0.0, float(scene.planck_lut_size - 1) - 1.0e-3)
    i = int(x)
    f = x - float(i)
    return scene.planck_lut[i] * (1.0 - f) + scene.planck_lut[i + 1] * f


@wp.func
def compute_shadow_transmittance(
    scene: SceneData, origin: wp.vec3, direction: wp.vec3, max_t: float, active: vec10
) -> vec10:
    """Return the per-band transmittance of the surfaces crossed between a point and a light.

    Tracing stops as soon as no active band is transmitted any more.
    """
    transmittance = vec10(1.0)
    start = origin
    remaining = max_t
    for _ in range(MAX_SHADOW_SURFACES):
        hit = trace_ray(scene, start, direction, remaining)
        if hit.hit == 0:
            return transmittance
        material = scene.object_material[hit.object_id]
        transmittance = wp.cw_mul(transmittance, scene.mat_transmittance[material])
        if max_component(wp.cw_mul(transmittance, active)) < 1.0e-3:
            return vec10(0.0)
        start = start + direction * (hit.t + RAY_EPSILON)
        remaining = remaining - hit.t - RAY_EPSILON
        if remaining <= 0.0:
            return transmittance
    return vec10(0.0)


@wp.func
def compute_light_irradiance(scene: SceneData, light: int, point: wp.vec3, light_mask: vec10):
    """Return the irradiance of a light on a surface facing it, and the unit direction towards the light.

    Lights without power in the masked bands are culled before any shadow ray is traced.
    """
    to_light = wp.vec3(0.0, 0.0, 1.0)
    power = wp.cw_mul(scene.light_power[light], light_mask)
    if max_component(power) <= 0.0:
        return vec10(0.0), to_light
    model = scene.light_model[light]
    axis = scene.light_direction[light]
    distance = float(1.0e6)
    geometry = float(1.0)
    if model == LIGHT_DISTANT:
        to_light = -axis
    else:
        offset = scene.light_position[light] - point
        distance = wp.length(offset)
        if distance < 1.0e-6:
            return vec10(0.0), to_light
        to_light = offset / distance
        inverse_square = 1.0 / wp.max(distance * distance, 1.0e-6)
        cos_axis = wp.dot(-to_light, axis)
        if model == LIGHT_POINT:
            geometry = inverse_square / (4.0 * PI)
        elif model == LIGHT_SPOT:
            cos_cone = scene.light_cos_cone[light]
            if cos_axis <= cos_cone:
                return vec10(0.0), to_light
            cos_inner = cos_cone + (1.0 - cos_cone) * scene.light_softness[light]
            falloff = float(1.0)
            if cos_axis < cos_inner:
                falloff = wp.smoothstep(cos_cone, cos_inner, cos_axis)
            geometry = falloff * inverse_square / (2.0 * PI * (1.0 - cos_cone))
        else:
            if cos_axis <= 0.0:
                return vec10(0.0), to_light
            geometry = cos_axis * inverse_square / PI
    start = point + to_light * RAY_EPSILON
    transmittance = compute_shadow_transmittance(scene, start, to_light, distance - 2.0 * RAY_EPSILON, power)
    return wp.cw_mul(power, transmittance) * geometry, to_light


@wp.func
def shade_direct(
    scene: SceneData,
    point: wp.vec3,
    normal: wp.vec3,
    mirror_direction: wp.vec3,
    material: int,
    specular_fraction: float,
    light_mask: vec10,
) -> vec10:
    """Return the radiance leaving a surface due to direct illumination by the multi-band lights.

    Includes the diffuse term, a normalized Phong highlight for smooth surfaces, and fluorescence.
    """
    radiance = vec10(0.0)
    reflectance = scene.mat_reflectance[material]
    roughness = scene.mat_roughness[material]
    fluorescence_yield = scene.mat_fluorescence_yield[material]
    alpha = wp.max(roughness * roughness, 0.03)
    shininess = 2.0 / (alpha * alpha) - 2.0
    for light in range(scene.num_lights):
        facing_irradiance, to_light = compute_light_irradiance(scene, light, point, light_mask)
        cos_incidence = wp.dot(normal, to_light)
        if cos_incidence > 0.0:
            irradiance = facing_irradiance * cos_incidence
            radiance = radiance + wp.cw_mul(reflectance, irradiance) * ((1.0 - specular_fraction) / PI)
            if specular_fraction > 0.01:
                cos_mirror = wp.max(wp.dot(mirror_direction, to_light), 0.0)
                lobe = (shininess + 2.0) / (2.0 * PI) * wp.pow(cos_mirror, shininess)
                radiance = radiance + wp.cw_mul(reflectance, irradiance) * (specular_fraction * lobe)
            if fluorescence_yield > 0.0:
                source = scene.mat_fluorescence_src[material]
                destination = scene.mat_fluorescence_dst[material]
                radiance[destination] = radiance[destination] + fluorescence_yield * irradiance[source] / PI
    return radiance


@wp.func
def shade_surface(
    scene: SceneData,
    hit: SurfaceHit,
    view_direction: wp.vec3,
    sensor_mask: vec10,
    light_mask: vec10,
    trace_reflection: int,
    far: float,
) -> vec10:
    """Return the radiance leaving a surface hit towards the ray origin.

    Sums thermal emission, diffusely reflected ambient radiance, direct illumination, and the specular
    reflection of the surroundings. If ``trace_reflection`` is set, the specular reflection is evaluated by
    tracing one mirror ray; otherwise the ambient radiance is mirrored.
    """
    material = scene.object_material[hit.object_id]
    reflectance = scene.mat_reflectance[material]
    roughness = scene.mat_roughness[material]
    specular_fraction = (1.0 - roughness) * (1.0 - roughness)
    point = hit.position + hit.normal * RAY_EPSILON
    mirror_direction = view_direction - hit.normal * (2.0 * wp.dot(view_direction, hit.normal))

    emitted = lookup_planck(scene, scene.object_temperature[hit.object_id])
    radiance = wp.cw_mul(scene.mat_emissivity[material], emitted)
    radiance = radiance + wp.cw_mul(reflectance, scene.ambient_radiance) * (1.0 - specular_fraction)
    radiance = radiance + shade_direct(
        scene, point, hit.normal, mirror_direction, material, specular_fraction, light_mask
    )

    if specular_fraction > 0.01:
        specular_weight = reflectance * specular_fraction
        mirrored = scene.ambient_radiance
        if trace_reflection == 1 and max_component(wp.cw_mul(specular_weight, sensor_mask)) > 0.02:
            bounce = trace_ray(scene, point, mirror_direction, far)
            if bounce.hit == 1:
                bounce_material = scene.object_material[bounce.object_id]
                bounce_point = bounce.position + bounce.normal * RAY_EPSILON
                bounce_emitted = lookup_planck(scene, scene.object_temperature[bounce.object_id])
                mirrored = wp.cw_mul(scene.mat_emissivity[bounce_material], bounce_emitted)
                mirrored = mirrored + wp.cw_mul(scene.mat_reflectance[bounce_material], scene.ambient_radiance)
                mirrored = mirrored + shade_direct(
                    scene, bounce_point, bounce.normal, mirror_direction, bounce_material, 0.0, light_mask
                )
        radiance = radiance + wp.cw_mul(specular_weight, mirrored)
    return radiance


@wp.func
def trace_radiance(
    scene: SceneData,
    origin: wp.vec3,
    direction: wp.vec3,
    sensor_mask: vec10,
    light_mask: vec10,
    max_transparent_depth: int,
    far: float,
):
    """Return the band radiance arriving along a ray, the range of the first hit, and the first object hit.

    Transparent surfaces are stepped through (up to ``max_transparent_depth`` of them) while the throughput
    is attenuated per band. The range is ``-1`` and the object id is ``-1`` if the ray leaves the scene.
    """
    radiance = vec10(0.0)
    throughput = sensor_mask
    start = origin
    first_range = float(-1.0)
    first_object = int(-1)
    for depth in range(max_transparent_depth + 1):
        hit = trace_ray(scene, start, direction, far)
        if hit.hit == 0:
            radiance = radiance + wp.cw_mul(throughput, scene.ambient_radiance)
            break
        if depth == 0:
            first_range = hit.t
            first_object = hit.object_id
        trace_reflection = int(0)
        if depth == 0:
            trace_reflection = 1
        surface = shade_surface(scene, hit, direction, sensor_mask, light_mask, trace_reflection, far)
        radiance = radiance + wp.cw_mul(throughput, surface)
        material = scene.object_material[hit.object_id]
        throughput = wp.cw_mul(throughput, scene.mat_transmittance[material])
        if max_component(throughput) < 0.01:
            break
        start = hit.position + direction * RAY_EPSILON
    return radiance, first_range, first_object


@wp.kernel
def spectral_camera_kernel(
    scene: SceneData,
    position: wp.vec3,
    orientation: wp.quat,
    tan_half_fov: wp.vec2,
    width: int,
    height: int,
    sensor_mask: vec10,
    light_mask: vec10,
    max_transparent_depth: int,
    far: float,
    response: wp.array(dtype=vec10),
    out_signal: wp.array2d(dtype=wp.float32),
    out_range: wp.array(dtype=wp.float32),
    out_object: wp.array(dtype=wp.int32),
):
    """Render one pixel of a pinhole spectral camera and apply the per-channel spectral responses."""
    tid = wp.tid()
    column = tid % width
    row = tid // width
    u = (float(column) + 0.5) / float(width) * 2.0 - 1.0
    v = 1.0 - (float(row) + 0.5) / float(height) * 2.0
    local = wp.normalize(wp.vec3(1.0, -u * tan_half_fov[0], v * tan_half_fov[1]))
    direction = wp.quat_rotate(orientation, local)
    radiance, first_range, first_object = trace_radiance(
        scene, position, direction, sensor_mask, light_mask, max_transparent_depth, far
    )
    for channel in range(response.shape[0]):
        out_signal[tid, channel] = wp.dot(response[channel], radiance)
    out_range[tid] = first_range
    out_object[tid] = first_object


@wp.kernel
def irradiance_kernel(
    scene: SceneData,
    positions: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    cos_half_fov: wp.array(dtype=wp.float32),
    sensor_masks: wp.array(dtype=vec10),
    light_masks: wp.array(dtype=vec10),
    num_samples: int,
    max_transparent_depth: int,
    far: float,
    out_irradiance: wp.array(dtype=vec10),
):
    """Measure the cosine-weighted band irradiance on flat detectors with a conical field of view.

    The direct contribution of each light is evaluated analytically with one shadow ray. Light arriving from
    the scene (reflections, thermal emission, ambient) is integrated with ``num_samples`` rays over the cone.
    """
    tid = wp.tid()
    position = positions[tid]
    normal = normals[tid]
    cos_limit = cos_half_fov[tid]
    sensor_mask = sensor_masks[tid]
    irradiance = vec10(0.0)

    for light in range(scene.num_lights):
        facing_irradiance, to_light = compute_light_irradiance(scene, light, position, sensor_mask)
        cos_incidence = wp.dot(normal, to_light)
        if cos_incidence > cos_limit and cos_incidence > 0.0:
            irradiance = irradiance + facing_irradiance * cos_incidence

    if num_samples > 0:
        tangent = wp.normalize(wp.cross(normal, wp.vec3(0.0, 0.0, 1.0)))
        if wp.abs(normal[2]) > 0.99:
            tangent = wp.vec3(1.0, 0.0, 0.0)
        bitangent = wp.cross(normal, tangent)
        cap = 1.0 - wp.max(cos_limit, 0.0)
        weight = 2.0 * PI * cap / float(num_samples)
        for sample in range(num_samples):
            cos_theta = 1.0 - (float(sample) + 0.5) / float(num_samples) * cap
            sin_theta = wp.sqrt(wp.max(1.0 - cos_theta * cos_theta, 0.0))
            phi = float(sample) * GOLDEN_ANGLE
            direction = (
                normal * cos_theta + tangent * (sin_theta * wp.cos(phi)) + bitangent * (sin_theta * wp.sin(phi))
            )
            radiance, _range, _object = trace_radiance(
                scene, position, direction, sensor_mask, light_masks[tid], max_transparent_depth, far
            )
            irradiance = irradiance + radiance * (cos_theta * weight)
    out_irradiance[tid] = wp.cw_mul(irradiance, sensor_mask)


@wp.kernel
def light_irradiance_kernel(
    scene: SceneData,
    positions: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    cos_half_fov: wp.array(dtype=wp.float32),
    sensor_masks: wp.array(dtype=vec10),
    out_irradiance: wp.array2d(dtype=wp.float32),
):
    """Measure the direct in-band irradiance of each individual light on each detector (for beacon decoding)."""
    sensor, light = wp.tid()
    facing_irradiance, to_light = compute_light_irradiance(scene, light, positions[sensor], sensor_masks[sensor])
    cos_incidence = wp.dot(normals[sensor], to_light)
    value = float(0.0)
    if cos_incidence > cos_half_fov[sensor] and cos_incidence > 0.0:
        for band in range(NUM_BANDS):
            value = value + facing_irradiance[band] * cos_incidence
    out_irradiance[sensor, light] = value


@wp.kernel
def time_of_flight_kernel(
    scene: SceneData,
    position: wp.vec3,
    orientation: wp.quat,
    tan_half_fov: wp.vec2,
    width: int,
    height: int,
    band: int,
    far: float,
    out_range: wp.array(dtype=wp.float32),
    out_strength: wp.array(dtype=wp.float32),
):
    """Trace one zone of an active time-of-flight sensor.

    The return strength is the Lambertian echo ``reflectance * cos(incidence) / range^2`` in the emitter band.
    """
    tid = wp.tid()
    column = tid % width
    row = tid // width
    u = (float(column) + 0.5) / float(width) * 2.0 - 1.0
    v = 1.0 - (float(row) + 0.5) / float(height) * 2.0
    local = wp.normalize(wp.vec3(1.0, -u * tan_half_fov[0], v * tan_half_fov[1]))
    direction = wp.quat_rotate(orientation, local)
    hit = trace_ray(scene, position, direction, far)
    if hit.hit == 1:
        material = scene.object_material[hit.object_id]
        cos_incidence = wp.max(-wp.dot(hit.normal, direction), 0.0)
        out_range[tid] = hit.t
        out_strength[tid] = scene.mat_reflectance[material][band] * cos_incidence / wp.max(hit.t * hit.t, 1.0e-6)
    else:
        out_range[tid] = -1.0
        out_strength[tid] = 0.0


@wp.kernel
def contact_temperature_kernel(
    scene: SceneData,
    positions: wp.array(dtype=wp.vec3),
    max_distance: wp.array(dtype=wp.float32),
    out_temperature: wp.array(dtype=wp.float32),
    out_distance: wp.array(dtype=wp.float32),
):
    """Find the temperature of the closest surface within reach of each probe (``-1`` if nothing is in reach)."""
    tid = wp.tid()
    position = positions[tid]
    best_distance = max_distance[tid]
    best_object = int(-1)
    if scene.has_static_mesh == 1:
        query = wp.mesh_query_point(scene.static_mesh, position, best_distance)
        if query.result:
            closest = wp.mesh_eval_position(scene.static_mesh, query.face, query.u, query.v)
            distance = wp.length(closest - position)
            if distance <= best_distance:
                best_distance = distance
                best_object = scene.static_face_object[query.face]
    for i in range(scene.num_dynamic):
        local_position = wp.transform_point(scene.dynamic_inv_xform[i], position)
        dynamic_query = wp.mesh_query_point(scene.dynamic_mesh[i], local_position, best_distance)
        if dynamic_query.result:
            closest = wp.mesh_eval_position(scene.dynamic_mesh[i], dynamic_query.face, dynamic_query.u, dynamic_query.v)
            distance = wp.length(closest - local_position)
            if distance <= best_distance:
                best_distance = distance
                best_object = scene.dynamic_object[i]
    if best_object >= 0:
        out_temperature[tid] = scene.object_temperature[best_object]
        out_distance[tid] = best_distance
    else:
        out_temperature[tid] = -1.0
        out_distance[tid] = -1.0


def to_wp_quat(orientation: list | np.ndarray) -> wp.quat:
    """Convert a ``wxyz`` quaternion to a Warp (``xyzw``) quaternion.

    Args:
        orientation: Quaternion ``wxyz`` (shape ``(4,)``).

    Returns:
        Normalized Warp quaternion.
    """
    w, x, y, z = (float(value) for value in np.asarray(orientation, dtype=np.float64).reshape(4))
    norm = float(np.sqrt(w * w + x * x + y * y + z * z)) or 1.0
    return wp.quat(x / norm, y / norm, z / norm, w / norm)


def _compute_tan_half_fov(horizontal_fov_deg: float, vertical_fov_deg: float) -> wp.vec2:
    """Compute the tangents of the half fields of view.

    Args:
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees.

    Returns:
        Tangents of the horizontal and vertical half angles.
    """
    return wp.vec2(
        float(np.tan(np.radians(horizontal_fov_deg) * 0.5)), float(np.tan(np.radians(vertical_fov_deg) * 0.5))
    )


def launch_spectral_camera(
    cache: WarpSceneCache,
    *,
    position: list | np.ndarray,
    orientation: list | np.ndarray,
    horizontal_fov_deg: float,
    vertical_fov_deg: float,
    width: int,
    height: int,
    sensor_mask: np.ndarray,
    light_mask: np.ndarray,
    response: wp.array,
    out_signal: wp.array,
    out_range: wp.array,
    out_object: wp.array,
    max_transparent_depth: int = 2,
    far: float = 1.0e4,
) -> None:
    """Render a pinhole spectral camera into device arrays (no host read-back).

    Args:
        cache: Scene cache (already synchronized with :py:meth:`WarpSceneCache.sync`).
        position: Camera position in meters (shape ``(3,)``).
        orientation: Camera orientation (shape ``(4,)``, quaternion ``wxyz``, ``+X`` forward and ``+Z`` up).
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees.
        width: Image width in pixels.
        height: Image height in pixels.
        sensor_mask: 0/1 mask of the observed bands (shape ``(NUM_BANDS,)``).
        light_mask: 0/1 mask of the bands in which lights are evaluated (see
            :py:meth:`WarpSceneCache.compute_light_mask`).
        response: Spectral response of each output channel (``vec10`` array of shape ``(C,)``).
        out_signal: Output signal per pixel and channel (shape ``(width * height, C)``), in W / m^2 / sr.
        out_range: Output range of the first surface along each pixel ray in meters, ``-1`` on a miss
            (shape ``(width * height,)``).
        out_object: Output object id of the first surface, ``-1`` on a miss (shape ``(width * height,)``).
        max_transparent_depth: Maximum number of transparent surfaces a ray passes through.
        far: Maximum ray length in meters.
    """
    wp.launch(
        spectral_camera_kernel,
        dim=width * height,
        inputs=[
            cache.data,
            wp.vec3(*[float(value) for value in position]),
            to_wp_quat(orientation),
            _compute_tan_half_fov(horizontal_fov_deg, vertical_fov_deg),
            width,
            height,
            vec10(*[float(value) for value in sensor_mask]),
            vec10(*[float(value) for value in light_mask]),
            max_transparent_depth,
            far,
            response,
        ],
        outputs=[out_signal, out_range, out_object],
        device=cache.device,
    )


def launch_irradiance(
    cache: WarpSceneCache,
    *,
    positions: wp.array,
    normals: wp.array,
    cos_half_fov: wp.array,
    sensor_masks: wp.array,
    light_masks: wp.array,
    out_irradiance: wp.array,
    num_samples: int = 16,
    max_transparent_depth: int = 2,
    far: float = 1.0e4,
) -> None:
    """Measure the band irradiance on a batch of flat detectors into a device array.

    Args:
        cache: Scene cache (already synchronized).
        positions: Detector positions in meters (``vec3`` array of shape ``(N,)``).
        normals: Unit detector normals (``vec3`` array of shape ``(N,)``).
        cos_half_fov: Cosine of the half field of view of each detector (shape ``(N,)``).
        sensor_masks: 0/1 mask of the bands observed by each detector (``vec10`` array of shape ``(N,)``).
        light_masks: 0/1 mask of the bands in which lights are evaluated for scene reflections
            (``vec10`` array of shape ``(N,)``).
        out_irradiance: Output band irradiance in W / m^2 (``vec10`` array of shape ``(N,)``).
        num_samples: Number of rays used to integrate the light arriving from the scene (``0`` to measure
            only the direct light of the emitters).
        max_transparent_depth: Maximum number of transparent surfaces a ray passes through.
        far: Maximum ray length in meters.
    """
    wp.launch(
        irradiance_kernel,
        dim=positions.shape[0],
        inputs=[cache.data, positions, normals, cos_half_fov, sensor_masks, light_masks, num_samples,
                max_transparent_depth, far],
        outputs=[out_irradiance],
        device=cache.device,
    )  # fmt: skip


def launch_light_irradiance(
    cache: WarpSceneCache,
    *,
    positions: wp.array,
    normals: wp.array,
    cos_half_fov: wp.array,
    sensor_masks: wp.array,
    out_irradiance: wp.array,
) -> None:
    """Measure the direct in-band irradiance of every light on every detector into a device array.

    Args:
        cache: Scene cache (already synchronized).
        positions: Detector positions in meters (``vec3`` array of shape ``(N,)``).
        normals: Unit detector normals (``vec3`` array of shape ``(N,)``).
        cos_half_fov: Cosine of the half field of view of each detector (shape ``(N,)``).
        sensor_masks: 0/1 mask of the bands observed by each detector (``vec10`` array of shape ``(N,)``).
        out_irradiance: Output irradiance in W / m^2 summed over the observed bands
            (shape ``(N, cache.num_lights)``).
    """
    if cache.num_lights == 0:
        return
    wp.launch(
        light_irradiance_kernel,
        dim=(positions.shape[0], cache.num_lights),
        inputs=[cache.data, positions, normals, cos_half_fov, sensor_masks],
        outputs=[out_irradiance],
        device=cache.device,
    )


def launch_time_of_flight(
    cache: WarpSceneCache,
    *,
    position: list | np.ndarray,
    orientation: list | np.ndarray,
    horizontal_fov_deg: float,
    vertical_fov_deg: float,
    width: int,
    height: int,
    band: int,
    out_range: wp.array,
    out_strength: wp.array,
    far: float = 100.0,
) -> None:
    """Trace the zones of an active time-of-flight sensor into device arrays.

    Args:
        cache: Scene cache (already synchronized).
        position: Sensor position in meters (shape ``(3,)``).
        orientation: Sensor orientation (shape ``(4,)``, quaternion ``wxyz``, ``+X`` forward and ``+Z`` up).
        horizontal_fov_deg: Horizontal field of view in degrees.
        vertical_fov_deg: Vertical field of view in degrees.
        width: Number of zone columns.
        height: Number of zone rows.
        band: Band index of the emitter.
        out_range: Output range per zone in meters, ``-1`` on a miss (shape ``(width * height,)``).
        out_strength: Output echo strength per zone, ``reflectance * cos(incidence) / range^2``
            (shape ``(width * height,)``).
        far: Maximum ray length in meters.
    """
    wp.launch(
        time_of_flight_kernel,
        dim=width * height,
        inputs=[
            cache.data,
            wp.vec3(*[float(value) for value in position]),
            to_wp_quat(orientation),
            _compute_tan_half_fov(horizontal_fov_deg, vertical_fov_deg),
            width,
            height,
            int(band),
            far,
        ],
        outputs=[out_range, out_strength],
        device=cache.device,
    )


def launch_contact_temperature(
    cache: WarpSceneCache,
    *,
    positions: wp.array,
    max_distance: wp.array,
    out_temperature: wp.array,
    out_distance: wp.array,
) -> None:
    """Find the temperature of the closest surface within reach of each probe into device arrays.

    Args:
        cache: Scene cache (already synchronized).
        positions: Probe positions in meters (``vec3`` array of shape ``(N,)``).
        max_distance: Reach of each probe in meters (shape ``(N,)``).
        out_temperature: Output surface temperature in Kelvin, ``-1`` if no surface is in reach (shape ``(N,)``).
        out_distance: Output distance to the closest surface in meters, ``-1`` if none (shape ``(N,)``).
    """
    wp.launch(
        contact_temperature_kernel,
        dim=positions.shape[0],
        inputs=[cache.data, positions, max_distance],
        outputs=[out_temperature, out_distance],
        device=cache.device,
    )
