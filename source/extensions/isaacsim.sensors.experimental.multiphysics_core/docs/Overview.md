# Overview

The isaacsim.sensors.experimental.multiphysics_core extension provides the shared foundation for the experimental non-visual sensor suites: a Warp scene cache that mirrors USD geometry into ray-traceable BVHs, a material property registry keyed by SimReady non-visual material tokens, a 10-band spectral and thermal radiative transport engine, and a per-step manager that drives all registered sensors once per physics step. It is aimed at developers of sensor models that must run at the physics rate without creating RTX render products.

## Key Components

### Spectral bands

All radiometric quantities are carried as 10 fixed bands ({class}`Band <isaacsim.sensors.experimental.multiphysics_core.Band>`): UV-C, UV-A, visible blue/green/red, red edge, NIR 850 nm, NIR 940 nm, SWIR 1550 nm, and LWIR (8-14 um). Thermal emission uses a Planck band-radiance lookup table ({func}`compute_planck_lut <isaacsim.sensors.experimental.multiphysics_core.compute_planck_lut>`), and emissivity follows Kirchhoff's law (`1 - reflectance - transmittance`) unless a material overrides it.

### Material registry

{class}`MaterialRegistry <isaacsim.sensors.experimental.multiphysics_core.MaterialRegistry>` holds one {class}`MaterialProperties <isaacsim.sensors.experimental.multiphysics_core.MaterialProperties>` row per SimReady non-visual base material (the material id equals the row of the base material in `isaacsim.core.experimental.materials`). Rows carry per-band reflectance, transmittance and emissivity, roughness, fluorescence, thermal properties, and the acoustic, RF, and radiological properties used by the other sensor suites.

Prims select a material with the `omni:simready:nonvisual:base` token of their bound material and can override individual properties with `isaac:spectral:*`, `isaac:thermal:*`, `isaac:acoustic:*`, and `isaac:rf:*` attributes ({func}`write_material_overrides <isaacsim.sensors.experimental.multiphysics_core.write_material_overrides>`).

### Scene cache

{class}`WarpSceneCache <isaacsim.sensors.experimental.multiphysics_core.WarpSceneCache>` stores the scene on the Warp device: static geometry is merged into one BVH, each dynamic (rigid body) mesh keeps its own local-frame BVH and is moved by updating a transform, and lights are stored as a table of per-band powers. The cache is filled from USD with {func}`populate_cache_from_stage <isaacsim.sensors.experimental.multiphysics_core.populate_cache_from_stage>`, or directly with `add_mesh_raw` and `add_light_raw`. All lengths are in meters.

Only lights with the `isaac:spectral:bandPower` attribute take part in the transport. Geometry subsets are not split: a mesh uses the material bound to the mesh prim.

### Transport engine

The `launch_*` functions run the Warp kernels over a scene cache: {func}`launch_spectral_camera <isaacsim.sensors.experimental.multiphysics_core.launch_spectral_camera>` (images), {func}`launch_irradiance <isaacsim.sensors.experimental.multiphysics_core.launch_irradiance>` (photodiodes), {func}`launch_time_of_flight <isaacsim.sensors.experimental.multiphysics_core.launch_time_of_flight>`, and {func}`launch_contact_temperature <isaacsim.sensors.experimental.multiphysics_core.launch_contact_temperature>`. The model includes per-band transmission through thin surfaces (applied once per surface crossing), diffuse and glossy reflection, one mirror bounce, fluorescence, thermal emission, and an ambient term. Lights without power in the bands of a sensor are skipped before any shadow ray is traced.

### Step manager

Inside Kit, sensors subclass {class}`MultiSensorRuntime <isaacsim.sensors.experimental.multiphysics_core.MultiSensorRuntime>`. A singleton manager rebuilds the scene cache when the simulation starts, then after each physics step reads the poses of the dynamic bodies, lights, and sensor prims in batches, synchronizes the cache once, and steps every runtime. No USD attribute is read per step by the sensors.

### Settings

- `/exts/isaacsim.sensors.experimental.multiphysics_core/pose_backend`: backend used to read world poses each step (`usd`, `usdrt`, `fabric`, or empty for the current default).
- `/exts/isaacsim.sensors.experimental.multiphysics_core/device`: Warp device of the scene cache (empty for the default device).

## Example

The scene cache and the transport engine only need NumPy and Warp, so they can be used and tested without Kit:

```python
import numpy as np
import warp as wp
from isaacsim.sensors.experimental.multiphysics_core import Band, WarpSceneCache, launch_irradiance

cache = WarpSceneCache()
# a 2 m x 2 m glass pane 1 m in front of the origin (vertices in meters)
vertices = np.array([[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]], dtype=np.float32)
indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
cache.add_mesh_raw(vertices, indices, "clear_glass")
# a 10 W UV-C point source behind the glass
power = np.zeros(10, dtype=np.float32)
power[Band.UV_C] = 10.0
cache.add_light_raw(power, position=[2.0, 0.0, 0.0])
cache.sync()
```

## Tests

Files named `test_warp_*.py` are standalone tests of the physics that run without Kit:

```bash
python -m unittest discover -s source/extensions/isaacsim.sensors.experimental.multiphysics_core/python/tests -p "test_warp_*.py"
```
