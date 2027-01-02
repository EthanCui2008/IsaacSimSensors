# Claude Code Handoff: Multi-Band Light & Non-Visual Sensor Suite for Isaac Sim

> **Repo:** `isaac-sim/IsaacSim` (cloned at `VERSION: 6.3.0-rc.22`, shallow clone with LFS smudge skipped)
> **First step for Claude:** Also read [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), [`.cursor/rules/extension_structure.mdc`](.cursor/rules/extension_structure.mdc), and [`.cursor/rules/usd_prefer_experimental_api.mdc`](.cursor/rules/usd_prefer_experimental_api.mdc) before authoring code.

---

## 1. Mission & Scope (Read Carefully)

Build a modular, GPU-accelerated suite of **off-the-shelf environmental, spectral, thermal, acoustic, RF, and hazmat sensors** PLUS **multi-band (non-visible-spectrum) light emitters** for NVIDIA Isaac Sim.

**Operating assumption:** Visual rendering is tuned down (low-res viewport, Path Tracing off, or headless), freeing substantial GPU CUDA/Warp compute for physics/ray/field sensor kernels. Every sensor MUST stay fast (target **< 1–2 ms total GPU time** for an entire multi-sensor rig) and MUST NOT regress simulation frame rate.

### Explicitly OUT OF SCOPE (Killed — Physical AI / Manipulation / Proprioception)
Do **NOT** implement the following PhysAI-centric sensors (deliberately cut to keep scope focused on environmental/spectral/field sensing):
- ~~Visuotactile optical cameras (GelSight Mini, DIGIT, TacTip)~~
- ~~Tactile taxel arrays / electronic skin (XELA uSkin, Tekscan, FSR matrices)~~
- ~~6-axis Force/Torque wrist sensors & load cells (ATI, Robotiq)~~
- ~~Actuator electrical telemetry (motor current, encoder quantization/backlash, BMS)~~
- ~~Contact/piezo manipulation slip-texture microphones~~
- ~~Event cameras (DVS) & downward drone optical-flow chips (PMW3901)~~

### Explicitly IN SCOPE (4 Sensor Suites + 1 Shared Core)

1. **`isaacsim.sensors.experimental.multiphysics_core`** *(Foundation — build first)*
   - Shared **NVIDIA Warp GPU Scene Cache** (`WarpSceneCache`) — syncs USD mesh geometry into `wp.Mesh` BVHs and transforms **once per step** for all custom sensors.
   - Shared **Material Property Registry** — maps Isaac Sim's existing 48 SimReady `NonVisualMaterial` base tokens (`base.csv`) to default spectral, thermal, acoustic, RF, and radiation properties, with per-prim USD attribute overrides.
   - Shared **10-Band Spectral Light & Radiative Transport Engine** (Warp GPU) — powers multi-band lights, UV/NIR/SWIR/multispectral sensors, and LWIR thermal imaging in one unified pass.
   - Shared **`_MultiSensorStepManager`** hooking into `SimulationManager.register_callback(..., SimulationEvent.PHYSICS_POST_STEP)`.

2. **`isaacsim.sensors.experimental.spectral_thermal`** *(Multi-Band Lights + Spectral + Thermal)*
   - **Multi-Band Light Emitters** (USD attribute API on standard `UsdLux` `SphereLight`, `RectLight`, `DiskLight`, `CylinderLight`, `DistantLight`, `DomeLight` + spotlight `ShapingAPI`): UV-C, UV-A/B, Visible (B/G/R), RedEdge, NIR-850, NIR-940, SWIR-1550, MWIR/LWIR Blackbody.
   - **Fluorescence material coupling** (e.g., UV-A excitation → Visible emission).
   - **Point Temperature / Contact Thermistor / RTD / Thermocouple** (DS18B20, PT100, K-type) + lumped-capacitance / optional coarse 64³ Warp heat diffusion.
   - **IR Spot Thermometer & Low-Res Thermal Arrays** (MLX90614, AMG8833 8×8, MLX90640 32×24).
   - **LWIR Radiometric Thermal Camera** (FLIR Lepton 160×120, FLIR Boson 640×512) with emissivity, metallic IR reflections, NETD noise, and FFC shutter-freeze simulation.
   - **UV Photodiode / UV Index / UV-C Flame & Arc Detector** (GUVA-S12SD, VEML6075, Hamamatsu UVTron).
   - **Ambient Lux / PAR / 11-Channel Spectral Photodiode** (BH1750, VEML7700, AS7341).
   - **NIR Beacon Receiver & Night-Vision / SWIR / Multispectral Camera** (TSOP38238, 850/940nm camera w/ IR-cut toggle, MicaSense RedEdge NDVI, Sony IMX990 SWIR).
   - **PIR Motion Sensor** (HC-SR501) & **Low-Cost Multi-Zone ToF** (VL53L5CX 8×8).

3. **`isaacsim.sensors.experimental.acoustic`** *(Passive Sound & Ambient Acoustics)*
   - *(Note: Isaac Sim's existing `isaacsim.sensors.experimental.rtx.Acoustic` is active ultrasonic USS ranging—NOT passive microphones or room audio.)*
   - **Acoustic Emitters** attached to USD prims (continuous loops, tonal alarms, speech/noise spectra, machinery hum) + **PhysX collision-impulse triggered impact sounds**.
   - **Passive Microphones & Multi-Mic Arrays** (MEMS mics, ReSpeaker 4/6-mic arrays, Binaural) with polar directivity (omni/cardioid), distance attenuation, Doppler shift, TDOA (Time Difference of Arrival), sparse Warp BVH early reflections (64–256 rays/source), and lightweight synthetic late reverb (FDN/Schroeder).
   - **Outputs:** Band-energy/SPL, mel-spectrogram frames, TDOA vectors, and optional chunked PCM audio buffers (DSP off main Kit thread).
   - *(Optional module)* **Underwater Imaging / Multibeam Sonar** (Ping360 / Oculus fan-beam Warp raycast + Lambertian backscatter + Rayleigh speckle).

4. **`isaacsim.sensors.experimental.rf_nav`** *(RF, Wireless & Environmental Positioning)*
   - **GNSS / GPS / RTK** (u-blox ZED-F9P, NEO-M9N): virtual 16–24 satellite sky constellation + upward Warp LOS raycasts for urban-canyon occlusion, multipath bias, GDOP, and RTK Fix/Float/Single degradation.
   - **3-Axis Magnetometer** (BMM150, HMC5883L): Earth B-field + analytical magnetic dipoles on tagged ferromagnetic/motor prims + 3×3 hard-iron/soft-iron calibration distortion.
   - **UWB Ranging / RTLS** (Qorvo DW1000 / DWM3000): anchor-to-tag ToF with NLOS positive range bias from raycast wall penetration.
   - **Wi-Fi RSSI / BLE / LoRa / UHF RFID & NFC Readers**: log-distance path loss + multi-wall ray attenuation (dB per material) + Rayleigh/Rician fading + RFID/NFC range/cone/occlusion tags.
   - **Barometric Altimeter, Pitot Airspeed & Ultrasonic Anemometer** (BMP390, MS4525DO, FT742): hypsometric altitude + Ornstein-Uhlenbeck drift + ground-effect noise + wind field with Dryden turbulence.
   - **Inductive / Capacitive / Hall / Metal Detectors**: material-selective short-range proximity (`1/r³` magnetic, `1/r⁶` eddy-current).

5. **`isaacsim.sensors.experimental.env_hazmat`** *(Gas, Radiation & Weather)*
   - **Gas / VOC / CO2 / Smoke / e-Nose** (Sensirion SGP40, SCD41, MQ-series, PID): Gaussian plume (outdoor) + **Lagrangian particle puffs (2k–10k puffs in Warp)** or **coarse 64³ Warp advection-diffusion voxel grid** with obstacle masking + asymmetric sensor rise/recovery hysteresis (`tau_rise` vs `tau_fall`).
   - **Ionizing Radiation / Geiger-Müller & Gamma Spectrometer**: raycast from tagged radioactive source prims to detector, accumulate per-material path thicknesses, apply Beer-Lambert attenuation `I = (I_0 / r²) * exp(-Σ μ_i d_i)` + Poisson click sampling.
   - **Humidity, Soil Moisture & Optical Raindrop Sensors** (BME680, SHT40): 3D analytical / 2D terrain texture lookup + 1st-order response lag.

---

## 2. Best Integration Strategy with Isaac Sim 6.3

### Why Modular Kit Extensions (NOT Multiple Divergent Forks)
Do **not** fork `isaac-sim/IsaacSim` separately for each sensor or modify core C++ extensions (`isaacsim.sensors.experimental.physics`, `isaacsim.sensors.experimental.rtx`, `omni.sensors.*`).

Instead:
1. **Author pure-Python + NVIDIA Warp extensions** under `source/extensions/isaacsim.sensors.experimental.<name>/`.
   - `omni.warp.core` is **already** bundled in [`source/apps/isaacsim.exp.base.kit`](source/apps/isaacsim.exp.base.kit#L132) and used natively across `isaacsim.core.experimental.*` and `isaacsim.sensors.experimental.physics`.
   - Pure-Python + Warp extensions require **zero C++ compilation** (see [`source/extensions/isaacsim.core.experimental.materials/premake5.lua`](source/extensions/isaacsim.core.experimental.materials/premake5.lua) — just 32 lines of Lua symlinking `python/impl` and `python/tests`).
   - They work **both** inside this source checkout (`include_extensions()` in [`premake5.lua`](premake5.lua#L362) auto-discovers them) **and** as standalone drop-in extensions loaded via `--ext-folder` on any prebuilt Isaac Sim 6.x binary/pip install.
2. **Create a dedicated app experience file** `source/apps/isaacsim.exp.multisensor.kit` that inherits `isaacsim.exp.base.kit`, enables the new extensions, and applies a **"visuals-tuned-down" render profile** (see Section 6) so upstream `.kit` files stay untouched.
3. **Keep upstream merges effortless:** All new code lives in new extension directories + one `.kit` file. Zero edits to existing NVIDIA C++ plugins.

### Verified Codebase Patterns to Mirror (Inspected in `6.3.0-rc.22`)

| Pattern | Canonical Reference in This Repo | How to Follow It |
| :--- | :--- | :--- |
| **Authoring vs. Runtime Split** | [`source/extensions/isaacsim.sensors.experimental.physics/python/impl/_sensor_base.py`](source/extensions/isaacsim.sensors.experimental.physics/python/impl/_sensor_base.py) | Authoring class subclasses `XformPrim` (owns USD prim & attributes). Runtime class owns GPU buffers & step-manager registration. |
| **Simulation Step Lifecycle** | [`source/extensions/isaacsim.sensors.experimental.physics/python/impl/common.py`](source/extensions/isaacsim.sensors.experimental.physics/python/impl/common.py#L271-L340) | Mirror `_SensorStepManager`: singleton `WeakSet` registered with `SimulationManager.register_callback(..., event=SimulationEvent.PHYSICS_POST_STEP)` and `SIMULATION_STOPPED`. |
| **Light Wrapper Pattern** | [`source/extensions/isaacsim.core.experimental.objects/python/impl/lights/light.py`](source/extensions/isaacsim.core.experimental.objects/python/impl/lights/light.py) | Wrap or extend `UsdLux.Light` prims (`SphereLight`, `RectLight`, `DiskLight`, `CylinderLight`, `DistantLight`, `DomeLight`) using `XformPrim` + `isaac:spectral:*` USD attributes. |
| **Non-Visual Material Tags** | [`source/extensions/isaacsim.core.experimental.materials/python/impl/non_visual_material.py`](source/extensions/isaacsim.core.experimental.materials/python/impl/non_visual_material.py) and [`base.csv`](source/extensions/isaacsim.core.experimental.materials/data/specifications/base.csv) | Read existing `omni:simready:nonvisual:base` tokens (48 materials: `aluminum`, `clear_glass`, `leaf_grass`, `skin`, `water`, `concrete`, etc.) to populate physical defaults automatically! |
| **Extension Layout & Premake** | [`.cursor/rules/extension_structure.mdc`](.cursor/rules/extension_structure.mdc) & [`source/extensions/isaacsim.core.experimental.materials/premake5.lua`](source/extensions/isaacsim.core.experimental.materials/premake5.lua) | Include `config/extension.toml`, `data/{icon,preview}.png`, `docs/{CHANGELOG,Overview,api.rst}`, `premake5.lua`, `python/{__init__.py,impl/,tests/}`. |
| **Logging & Profiling** | [`AGENTS.md`](AGENTS.md) | Use `carb.log_info`/`warn`/`error` (never `print`/`logging`) and `carb.profiler.profile`. Never depend on deprecated `isaacsim.common`. |
| **Testing** | [`.cursor/rules/test_instructions.mdc`](.cursor/rules/test_instructions.mdc) | Write **two test layers**: (1) pure-Python + Warp physics unit tests runnable standalone with `pytest`/`unittest` (no Kit boot needed for fast iteration), and (2) `omni.kit.test.AsyncTestCase` integration tests in `python/tests/test_*.py`. |

---

## 3. Core Architecture: Unified 10-Band Spectral + Warp Scene Cache

### 3.1 Fixed Spectral Band Representation (`NUM_BANDS = 10`)
Represent every spectral light, material reflectance/transmittance/emissivity, and optical/thermal sensor with a contiguous `wp.vec` / `float32[10]` array:

| Index | Band Name | Wavelength | Key Physical Behaviors & Real-World Hardware |
| :---: | :--- | :--- | :--- |
| `0` | `UV_C` | 200–280 nm | Germicidal lamps, arc/flame detectors (UVTron); **blocked by glass** (`T ≈ 0`) |
| `1` | `UV_A` | 315–400 nm | Blacklights, solar UV index (VEML6075), triggers fluorescence |
| `2` | `VIS_B` | 450–495 nm | Visible Blue; RGB/lux/PAR sensors |
| `3` | `VIS_G` | 495–570 nm | Visible Green; vegetation reflectance peak |
| `4` | `VIS_R` | 620–700 nm | Visible Red; chlorophyll absorption (NDVI red band) |
| `5` | `RED_EDGE` | 700–740 nm | Vegetation stress band (MicaSense RedEdge) |
| `6` | `NIR_850` | 820–880 nm | Night-vision IR illuminators, NDVI NIR peak (`leaf_grass` jumps to `R ≈ 0.50`) |
| `7` | `NIR_940` | 910–970 nm | Covert IR illuminators, IR remote beacons (TSOP38238), ToF (VL53L5CX); passes dark acrylic |
| `8` | `SWIR_1550` | 1400–1700 nm | InGaAs SWIR cameras (IMX990); **water strongly absorbs** (`R ≈ 0.02`), penetrates light smoke |
| `9` | `LWIR` | 8–14 µm | Thermal imaging (FLIR Lepton/Boson, MLX90640); **glass is opaque & reflective** (`T ≈ 0`), metals have low emissivity (`ε ≈ 0.05–0.15`) and act as thermal mirrors |

### 3.2 Multi-Band Light USD Attributes (Zero Breaking Changes to `UsdLux`)
Any existing `UsdLux` light (`SphereLight`, `RectLight`, `DiskLight`, `CylinderLight`, `DistantLight`, `DomeLight`) can become a multi-band light by authoring custom attributes (via our `MultiBandLight` wrapper class):

```usda
# Example: 940 nm covert IR illuminator (invisible in RGB, bright in NIR-940)
def DiskLight "IR_Illuminator" (
    prepend apiSchemas = ["ShapingAPI"]
) {
    float inputs:intensity = 0.0                     # Invisible to RGB viewport
    float inputs:shaping:cone:angle = 35.0
    float inputs:shaping:cone:softness = 0.2
    float[] isaac:spectral:bandPower = [0, 0, 0, 0, 0, 0, 0, 12.0, 0, 0]  # Watts per band
    token isaac:spectral:lightModel = "spot"         # point | spot | area | distant | dome
    float isaac:spectral:modulationHz = 38000.0      # Optional carrier freq (e.g. 38 kHz IR beacon)
    uint isaac:spectral:beaconId = 42                # Optional digital beacon code
}
```

**Built-in Light Presets to ship in `spectral_thermal`:**
- `SolarSpectralLight` (wraps `DistantLight`, realistic AM1.5 solar spectrum across UV-A → LWIR)
- `UVCLampLight` (254 nm germicidal / arc source)
- `UVABlacklight` (365 nm fluorescence exciter)
- `NIRIlluminatorLight` (850 nm or 940 nm spotlight, zero visible leakage or subtle red glow)
- `IRBeaconEmitter` (modulated 38 kHz 940 nm beacon)
- `SWIRIlluminatorLight` (1550 nm spotlight)
- `BlackbodyHeatLamp` (computes band power from Kelvin temperature via Planck integral)

### 3.3 Material Spectral & Multiphysics USD Attributes + SimReady Auto-Fallback
When `WarpSceneCache` scans the stage on simulation start:
1. Check if prim or its bound `UsdShade.Material` has explicit overrides:
   - `float[10] isaac:spectral:reflectance`
   - `float[10] isaac:spectral:transmittance`
   - `float[10] isaac:spectral:emissivity` (default: `1 - R - T` by Kirchhoff's law)
   - `float isaac:spectral:roughness` (controls specular vs diffuse IR/spectral bounce)
   - `float isaac:spectral:fluorescenceYield` + `int srcBand` + `int dstBand` (e.g., UV-A → VIS_G)
   - `float isaac:thermal:temperatureK` (default 293.15 K ambient; `skin` defaults to 307.15 K)
   - `float isaac:thermal:conductivity`, `heatCapacity`, `heatGenerationW`
   - `float isaac:acoustic:absorption`, `transmissionLossDb`, `scattering`
   - `float isaac:rf:attenuationDbPerMeter`, `wallLossDb`, `isFerrous`, `conductivityS`
   - `float isaac:radiation:linearAttenuationMu` (cm⁻¹ for gamma), `activityBq` (if source)
2. **If not explicitly set**, read `omni:simready:nonvisual:base` (via `NonVisualMaterial` from `isaacsim.core.experimental.materials`) and pull physically realistic defaults from a JSON/Python LUT covering all **48 materials in `base.csv`**.
3. Pack all per-mesh / per-material properties into **contiguous GPU `wp.array` buffers** indexed by `mesh_id`. **NEVER call `prim.GetAttribute(...).Get()` inside `on_physics_step`.**

### 3.4 Shared `WarpSceneCache` Data Flow
```
On SIMULATION_STARTED / stage rebuild:
  USD Stage ──► Extract meshes (triangulated) ──► wp.Mesh BVH (GPU)
            ──► Material LUT + overrides      ──► wp.array(material_table) (GPU)
            ──► Multi-band lights & emitters  ──► wp.array(light_table) (GPU)

On PHYSICS_POST_STEP (once per tick, shared across ALL sensors):
  1. Update dynamic mesh transforms (Fabric/usdrt or XformPrim world poses)
     - Static environment meshes live in ONE combined static wp.Mesh BVH (zero per-step refit!)
     - Dynamic meshes live in a small dynamic list / refit only moved meshes
  2. Update dynamic light/emitter/sensor poses (single batched upload)
  3. Step lightweight field solvers (lumped heat ODE, gas puffs / 64³ grid, wind field)
  4. Dispatch each enabled sensor's Warp kernel in parallel (thermal cam, spectral cam,
     photodiodes, acoustic early reflections, GNSS sky rays, UWB/Wi-Fi walls, radiation rays)
```

> **Static vs. Dynamic BVH Split (Critical Optimization):** Put all static scene geometry (walls, terrain, furniture, buildings) into **one merged static `wp.Mesh`** built once at stage load. Only refit/transform the small set of moving rigid bodies/articulations per step. Raytracing a static merged BVH in Warp is **orders of magnitude faster** than iterating over 500 separate meshes!

### 3.5 Unified Spectral Ray Kernel (How Thermal + Multi-Band Cameras Stay < 0.5 ms)
For each pixel ray `(origin, dir)` of a spectral/thermal camera (or photodiode cone sample):
1. Trace primary ray against Static BVH + Dynamic meshes → hit `(t, normal, mesh_id, mat_id)`.
2. If hit material has `T[b] > 0.01` for active bands (e.g., `clear_glass` in VIS/NIR, or acrylic in NIR-940), step through up to `max_trans_depth = 2` transparent surfaces while attenuating by `T[b]`. *(Crucially, LWIR has `T[LWIR] = 0` on glass, so LWIR stops at glass and reflects!)*
3. Evaluate **direct illumination** from all active multi-band lights:
   - Compute light direction, distance falloff, spotlight cone attenuation.
   - Cast 1 shadow ray per relevant light (skip lights with `0` power in the sensor's active band mask!).
   - Accumulate diffuse `R[b] * L_light[b] * max(0, dot(N, L)) / π` + GGX/Phong specular + optional fluorescence (`yield * absorbed_src_band` added to `dst_band`).
4. Evaluate **thermal self-emission** (for LWIR / MWIR bands):
   - `L_emit = ε[LWIR] * B_band(T_surface)` (fast rational/LUT approximation to band-integrated Planck function).
   - For low-emissivity shiny surfaces (`ε < 0.5`, e.g. aluminum/glass), trace **1 reflected ray** and add `(1 - ε) * L_reflected_LWIR` so thermal cameras see realistic heat reflections!
5. Apply **sensor-specific spectral response curve** `S[10]` (dot product with 10-band radiance) + sensor noise model (NETD Gaussian + FPN + shutter freeze for FLIR; shot noise + IR-cut filter toggle for NIR; SNR for photodiodes).

---

## 4. Non-Negotiable Performance Guardrails

Claude MUST enforce these five rules across all extensions:
1. **ZERO extra RTX `RenderProduct` viewports** for thermal, spectral, ToF, lux, or sonar sensors. Always use `WarpSceneCache` BVH raycasting on GPU.
2. **ZERO USD stage attribute reads inside `on_physics_step`**. All USD schemas are parsed on load / explicit dirty callback into contiguous `wp.array` / `np.ndarray` buffers.
3. **ZERO full 3D Navier-Stokes CFD or FDTD wave solvers.**
   - Gas/smoke = Gaussian plume + Lagrangian particle puffs (≤ 10k puffs in Warp) OR 64³ coarse Warp advection-diffusion grid.
   - Heat transfer = per-object lumped capacitance ODE OR 64³ coarse Warp diffusion grid.
   - Sound = sparse Warp BVH early reflections (64–256 rays/source) + synthetic FDN late reverb.
4. **Offload 48 kHz audio waveform synthesis from the main Kit thread.** Physics step computes path delays/gains/filters at 60–120 Hz; optional PCM convolution runs in a worker thread or batched GPU kernel.
5. **Band-masked light culling:** If a sensor only observes band `9` (`LWIR`), skip shadow rays to lights with zero `LWIR` power; if a UV-C photodiode only observes band `0`, only trace shadow rays to UV-C emitters.

---

## 5. Phased Implementation Plan for Claude

Execute in strict phase order. Verify all unit tests pass before starting the next phase.

### Phase 0 — Workspace & Extension Scaffolding
1. Create extension directories under `source/extensions/`:
   - `isaacsim.sensors.experimental.multiphysics_core`
   - `isaacsim.sensors.experimental.spectral_thermal`
   - `isaacsim.sensors.experimental.acoustic`
   - `isaacsim.sensors.experimental.rf_nav`
   - `isaacsim.sensors.experimental.env_hazmat`
2. For each extension, create compliant skeleton per [`.cursor/rules/extension_structure.mdc`](.cursor/rules/extension_structure.mdc):
   - `config/extension.toml` (declare `"omni.warp.core" = {}`, `"isaacsim.core.experimental.prims" = {}`, `"isaacsim.core.experimental.materials" = {}`, `"isaacsim.core.experimental.objects" = {}`, `"isaacsim.core.simulation_manager" = {}`)
   - `premake5.lua` (mirror `isaacsim.core.experimental.materials/premake5.lua`)
   - `data/icon.png`, `data/preview.png` (copy placeholders from an existing sensor extension)
   - `docs/Overview.md`, `docs/CHANGELOG.md`, `docs/api.rst`
   - `python/__init__.py`, `python/impl/{__init__.py,extension.py}`, `python/tests/__init__.py`
3. Create `source/apps/isaacsim.exp.multisensor.kit` inheriting `isaacsim.exp.base.kit`, enabling the 5 new extensions and setting the low-visuals render config (Section 6).

### Phase 1 — `multiphysics_core` + `spectral_thermal` (MVP Priority #1)
1. **`multiphysics_core`**:
   - `bands.py`: 10-band constants, band-integrated Planck blackbody LUT/function (`planck_lwir_radiance(T_kelvin)`), standard solar/LED/blackbody spectral presets.
   - `material_registry.py`: 48-entry physical property LUT matching `base.csv` + USD override parser (`isaac:spectral:*`, `isaac:thermal:*`, `isaac:acoustic:*`, `isaac:rf:*`, `isaac:radiation:*`).
   - `warp_scene_cache.py`: Static merged `wp.Mesh` + dynamic transform table + light table + single per-step sync. Design with a clean Python geometry-injection hook (`add_mesh_raw(vertices, indices, mat_id)`) so **pure-Warp unit tests can run without booting Kit!**
   - `step_manager.py`: `_MultiSensorStepManager` mirroring `isaacsim.sensors.experimental.physics/python/impl/common.py`.
   - `spectral_transport.py`: Unified 10-band Warp raytracer kernel (primary hit, transparency pass-through, band-masked shadow rays, fluorescence, Planck emission + 1-bounce IR reflection).
2. **`spectral_thermal`**:
   - `multi_band_light.py`: Authoring wrapper (`MultiBandLight` + presets: `SolarSpectralLight`, `UVCLampLight`, `UVABlacklight`, `NIRIlluminatorLight`, `IRBeaconEmitter`, `SWIRIlluminatorLight`, `BlackbodyHeatLamp`).
   - `thermal_dynamics.py`: Lumped-capacitance ODE solver per tagged prim (+ optional 64³ Warp 3D heat diffusion grid).
   - `point_temperature.py`: `ThermistorSensor` (ambient + conductive contact + RC lag).
   - `spectral_photodiode.py`: `UVSensor` (GUVA/UVTron), `SpectralColorSensor` (AS7341/BH1750), `IRBeaconReceiver` (TSOP38238 w/ carrier freq match).
   - `spectral_camera.py`: `ThermalCamera` (FLIR Lepton/Boson, MLX90640, MLX90614), `NIRCamera` (850/940nm w/ IR-cut toggle), `SWIRCamera`, `MultispectralCamera` (RedEdge NDVI).
   - `pir_tof.py`: `PIRMotionSensor` (HC-SR501), `MultiZoneToFSensor` (VL53L5CX 8×8).
3. **Phase 1 Acceptance Tests:**
   - **Glass physics test:** Place `clear_glass` pane between a 400 K cube + UV-C lamp + 940 nm IR lamp and cameras. Assert: Visible/NIR cameras see through glass; LWIR thermal camera is blocked by glass and sees reflection; UV-C photodiode behind glass reads ~0.
   - **NDVI test:** `leaf_grass` vs `dead_leaf_grass` under `SolarSpectralLight` produces realistic positive NDVI (> 0.5) vs near-zero NDVI.
   - **Fluorescence test:** Fluorescent surface under `UVABlacklight` emits visible green; reads 0 visible under ambient dark without UV-A.
   - **Perf benchmark:** 160×120 FLIR Lepton + 32×24 MLX90640 + 4 photodiodes + 4 multi-band lights on a 50k-triangle static scene runs in **< 1.0 ms/step** on GPU.

### Phase 2 — `acoustic` (Passive Sound & Mic Arrays)
1. `acoustic_emitter.py`: `AcousticEmitter` authoring prim (`isaac:acoustic:soundPowerDb`, `spectrumBands`, `audioClipPath`, `directivity`) + collision-impulse trigger adapter reading PhysX contact events.
2. `acoustic_transport.py`: Warp GPU sparse raytracer (64–256 rays/emitter) computing direct path + 1–3 bounce early reflections (attenuation, occlusion, path delay, Doppler shift, wall absorption from `material_registry`).
3. `microphone_sensor.py`: `MicrophoneSensor` & `MicrophoneArraySensor` (ReSpeaker 4/6-mic, Binaural) outputting:
   - Per-mic SPL / octave-band energies (`[125, 250, 500, 1k, 2k, 4k, 8k Hz]`)
   - Ground-truth & noisy TDOA / DOA (for sound localization algorithms)
   - Optional async PCM waveform mixer + Schroeder/FDN late reverb in background thread.
4. *(Optional)* `imaging_sonar.py`: Warp fan-beam multibeam sonar with Lambertian backscatter & Rayleigh speckle.
5. **Phase 2 Acceptance Tests:**
   - Inverse-square attenuation (`-6 dB` per distance doubling) in free field.
   - Occlusion drop behind a `concrete` wall vs open doorway.
   - 4-mic circular array TDOA recovers azimuth of an alarm source within `< 5°`.

### Phase 3 — `rf_nav` (GNSS, Magnetometer, UWB, Wi-Fi/BLE/RFID, Baro/Wind)
1. `gnss_sensor.py`: `GNSSSensor` (u-blox ZED-F9P) — virtual constellation + Warp sky-ray occlusion + urban canyon multipath bias + HDOP/PDOP + RTK status.
2. `magnetometer_sensor.py`: `MagnetometerSensor` (BMM150) — Earth B-field + tagged ferromagnetic/current dipole perturbations + hard/soft-iron matrix.
3. `uwb_sensor.py`: `UWBRangingSensor` (DW1000/DWM3000) — anchor/tag raycast + material NLOS positive delay bias.
4. `rf_wireless.py`: `WiFiRSSISensor`, `BLEBeaconSensor`, `RFIDReaderSensor` (UHF/NFC) — log-distance + multi-wall ray count attenuation + fading.
5. `baro_wind.py`: `BarometerSensor` (BMP390), `PitotAirspeedSensor`, `AnemometerSensor` + shared `WindField` (analytical + Dryden turbulence).
6. `metal_detector.py`: `InductiveProximitySensor` / `MetalDetectorSensor` (material-selective `1/r⁶` eddy-current).
7. **Phase 3 Acceptance Tests:**
   - GNSS transitions from `RTK_FIX` outdoors to degraded `FLOAT`/high-HDOP inside a concrete canyon/tunnel.
   - UWB reports positive range bias when a concrete wall is inserted between anchor and tag.
   - Magnetometer heading deflects predictably near a `steel` dipole prim.

### Phase 4 — `env_hazmat` (Gas Plumes, Radiation, Humidity/Rain)
1. `gas_field.py`: `GasPlumeField` (analytical Gaussian plume + Warp Lagrangian puff advection up to 10k puffs + optional 64³ Warp advection-diffusion grid with static BVH obstacle mask).
2. `gas_sensor.py`: `GasSensor` (SGP40 VOC, SCD41 CO2, MQ-series) with realistic asymmetric rise/fall time constants (`tau_rise`, `tau_fall`) and saturation.
3. `radiation_sensor.py`: `RadiationSource` + `GeigerSensor` / `GammaSpectrometerSensor` — Warp ray thickness integration through multiple materials + Beer-Lambert attenuation + Poisson counts.
4. `weather_sensor.py`: `HumiditySensor`, `SoilMoistureSensor`, `RainSensor`.
5. **Phase 4 Acceptance Tests:**
   - Lead/concrete shield slab between `RadiationSource` and `GeigerSensor` reduces mean count rate according to `exp(-μ d)`.
   - Downwind `GasSensor` detects rising concentration with realistic lag while upwind sensor reads baseline.

### Phase 5 — ROS 2 / OmniGraph Bridges & Full-Rig Benchmark
- Add optional OmniGraph nodes / ROS 2 topic publishers (`sensor_msgs/Image`, `sensor_msgs/Temperature`, `sensor_msgs/MagneticField`, `sensor_msgs/NavSatFix`, `sensor_msgs/FluidPressure`, `audio_common_msgs/AudioData`) in lightweight companion modules.
- Run full benchmark suite with **all 4 suites active simultaneously** under the tuned-down visuals `.kit` profile and record per-sensor GPU timings via `carb.profiler`.

---

## 6. Tuned-Down Visuals Profile (`isaacsim.exp.multisensor.kit`)

Include these settings in `source/apps/isaacsim.exp.multisensor.kit` so visuals stay lightweight while Warp sensors run at full speed:
```toml
[package]
title = "Isaac Sim Multi-Sensor (Low-Visuals Performance Profile)"
version = "0.1.0"

[dependencies]
"isaacsim.exp.base" = {}
"isaacsim.sensors.experimental.multiphysics_core" = {}
"isaacsim.sensors.experimental.spectral_thermal" = {}
"isaacsim.sensors.experimental.acoustic" = {}
"isaacsim.sensors.experimental.rf_nav" = {}
"isaacsim.sensors.experimental.env_hazmat" = {}

[settings]
# Tune down RTX visuals to maximize GPU headroom for Warp sensor kernels
rtx.rendermode = "RayTracedLighting"
rtx.pathtracing.enabled = false
rtx.reflections.enabled = false
rtx.translucency.enabled = false
rtx.indirectDiffuse.enabled = false
rtx.directLighting.sampledLighting.enabled = false
rtx.post.aa.op = 0
rtx.post.dlss.execMode = 0
app.renderer.resolution.width = 640
app.renderer.resolution.height = 360
```

---

## 7. Quick-Start Commands for Claude

```powershell
# Repo location
cd C:\Users\orcac\.gemini\antigravity\scratch\IsaacSim

# Verify Python/Warp standalone unit tests (fast inner loop, no Kit build required)
python -m unittest discover -s source/extensions/isaacsim.sensors.experimental.multiphysics_core/python/tests -p "test_warp_*.py"

# Build (Windows, only needed if adding C++ or generating Kit test runners)
.\build.bat --release

# Run Kit extension tests (after build)
cd _build\windows-x86_64\release
.\tests\tests-isaacsim.sensors.experimental.multiphysics_core.bat
.\tests\tests-isaacsim.sensors.experimental.spectral_thermal.bat
```

### Suggested Opening Prompt for Claude Code
> Read `CLAUDE_HANDOFF_MULTISENSOR.md` and `AGENTS.md`. Start with **Phase 0** and **Phase 1** (`isaacsim.sensors.experimental.multiphysics_core` + `isaacsim.sensors.experimental.spectral_thermal` including multi-band lights and the 10-band Warp spectral/thermal transport engine). Build standalone Warp unit tests first so we can verify glass LWIR/UV-C blocking, NDVI vegetation, fluorescence, and GPU timing before running full Kit integration tests.

---

## 8. Runpod Cloud GPU & Live Browser Video-Out Portal

Both Antigravity and Claude Code have the **Runpod MCP server** (`https://mcp.runpod.io/`) and Runpod skills installed.

### Verified Runpod Target Config (Attach Existing Free 100 GB Global Volume)
- **Repo / Branch:** `https://github.com/EthanCui2008/IsaacSimSensors` (`multisensor-phase1`)
- **Existing Global Volume:** `dusty_rose_bat` (`id: cmyaxsq5r000007if94fjf2iw`) → mount at `/workspace` via `mounts.global` (**do NOT** pass `templateId` or `mounts.persistent` alongside `mounts.global`, or `create-pod` returns `400`).
- **Base Image (from `list-public-templates` → `runpod-torch-v280`):** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`
- **GPU Constraint:** `minCudaVersion: "12.8"`, `count: 1`. Always confirm live stock/rate via `list-gpu-types` (`include: ["AVAILABILITY"]`, `product: ["POD"]`) before creating. Good targets: `NVIDIA RTX 4000 Ada Generation` (20 GB VRAM, 54 GB RAM, 16 vCPU), `NVIDIA RTX PRO 4500 Blackwell` (32 GB VRAM, 62 GB RAM, 28 vCPU), or `NVIDIA GeForce RTX 4090` (24 GB VRAM, 41 GB RAM).
- **Container Disk:** `60` GB (keep `PM_PACKAGES_ROOT`, `PIP_CACHE_DIR`, and `/tmp` on container disk so `/workspace` stays well under the free 100 GB global volume cap).
- **Exposed Ports:** `["8888/http", "8080/http"]` + `startJupyter: true` (add `"22/tcp"` + `startSsh: true` only after an SSH key is registered via `update-ssh-keys`).

### Live Browser Video-Out Portal (`8080/http` → `https://<podId>-8080.proxy.runpod.net`)
Runpod Pods are containers (no Docker-in-Docker and tricky UDP 47998 NAT for raw Isaac Sim WebRTC). Instead, serve a **lightweight HTTP video-out portal** on `0.0.0.0:8080` so the user can watch live sensor streams straight in Chrome over Runpod's built-in HTTPS proxy:

1. **Add a standalone portal script** (e.g., `tools/multisensor_portal.py`, pure Python stdlib `http.server` + `Pillow`/`numpy` — zero heavy deps, works both standalone on Warp AND inside Kit):
   - Binds `0.0.0.0:8080` (configurable via `PORTAL_PORT`).
   - Protects access with a shared token env var `PORTAL_TOKEN` (`?token=...` or HTTP Basic Auth) because `*.proxy.runpod.net` URLs are public by default.
   - Streams a **live MJPEG (`multipart/x-mixed-replace`) 2×2 multi-band viewport** at 15–30 FPS showing:
     - **LWIR Thermal** (FLIR Inferno colormap + min/max/center Kelvin HUD)
     - **NIR-940** (grayscale night-vision view)
     - **SWIR-1550** (moisture/material view)
     - **Visible RGB / NDVI** toggle
   - Provides simple HTML controls on `/` to toggle **multi-band lights** (`UV-C`, `UV-A`, `NIR-940`, `Solar`), orbit/pan camera pose, and adjust target temperature in real time, plus live GPU step time (`ms/step`) overlay.
2. **JupyterLab backup (`8888/http` → `https://<podId>-8888.proxy.runpod.net`):** Instant browser access to saved `.png` / `.mp4` renders and a web terminal.
3. **Always verify the portal bound to `0.0.0.0:8080`** (via `stream-pod-logs` or `exec-pod`) before handing the `https://<podId>-8080.proxy.runpod.net/?token=...` URL to the user.

---

## 9. Next Handoff for Claude Code: Bug Fixes + Steps B–C (Kit Build & Integration Tests)

### Current Verified State (Post Step A on RTX 4090)
- **Branch:** `origin/multisensor-phase1` (`https://github.com/EthanCui2008/IsaacSimSensors`)
- **Step A CUDA Results (`NVIDIA GeForce RTX 4090`, Warp `1.20.1`, CUDA `13.2`):**
  - `isaacsim.sensors.experimental.multiphysics_core`: **40 / 40 PASSED**
  - `isaacsim.sensors.experimental.spectral_thermal`: **38 / 39 PASSED** (all physics & acceptance tests passed)
  - `test_warp_perf_benchmark.py`: **FAILED** — median **`1.742 ms`** vs `1.00 ms` CUDA budget (mean `1.742 ms`, min `1.711 ms`, 49,976 tris, 4 lights, 6 sensors).
- **Live Portal:** `tools/multisensor_portal.py` verified on `0.0.0.0:8080` (`cuda:0`, 20 FPS, token-protected), with basic live heat diffusion (`LumpedThermalSolver` + `HeatDiffusionGrid` floor halo & footprints).
- **Runpod Pod:** `3a5p4h4dn5x1jb` (`isaacsim-multisensor-4090`, `EU-RO-1`, global volume `dusty_rose_bat` / `cmyaxsq5r000007if94fjf2iw` at `/workspace`) was **STOPPED** to pause billing.

### Required Fixes Before / Alongside Steps B–C
1. **Fix `HeatDiffusionGrid.sample()` GPU→CPU full-grid copy bug** (`source/extensions/isaacsim.sensors.experimental.spectral_thermal/python/impl/thermal_dynamics.py`, line 331):
   - Currently does `float(self._temperature.numpy()[self.compute_cell_index(position)])`, copying the entire `64³` (`1 MiB`) GPU array to CPU on every single-point thermistor read.
   - **Fix:** Copy only the single target voxel (e.g., 1-element Warp slice/kernel or `wp.copy` into a 1-float staging buffer) — add a unit test confirming single-point sampling matches grid values without full-grid transfer.
2. **Optimize Phase 1 CUDA Benchmark (`1.742 ms` → `< 1.00 ms`)**:
   - Profile `test_warp_perf_benchmark.py` on CUDA before changing code (likely causes: per-sensor Python `wp.launch` overhead, `WarpSceneCache.sync()` Python light loop, or uncaptured kernel sequence — consider `wp.ScopedCapture` / CUDA graphs).
   - **Do NOT loosen `BUDGET_MS = 1.0`.**
3. **Heat Diffusion Future Backlog (do NOT block B–C on these):**
   - Optional spatial `HeatDiffusionGrid` sampling at ray hit points in `spectral_transport.py` (for smooth thermal gradients across a single wall/floor mesh).
   - Upward buoyancy advection (`u·∇T`) in `HeatDiffusionGrid` (share advection-diffusion kernel with Phase 4 gas plumes).
   - Automatic object-to-object radiant & contact coupling in `LumpedThermalSolver`.

### Steps B–C Execution Plan (Kit Build + Kit Integration Tests)
1. **Start or provision a cloud GPU Pod** (always check live stock, quote hourly rate, set a `stopAt` cap, and get user go-ahead first):
   - Either resume stopped Pod `3a5p4h4dn5x1jb` via `pod-action({"action": "start", "stopAt": "<UTC>"})` or deploy fresh per Section 8 (preferring `NVIDIA RTX 4000 Ada Generation` if back in stock, else `RTX PRO 4500` / `RTX 4090` / `L40S`).
   - **Global volume git note:** `/workspace` is FUSE-backed and rejects `chmod` on `.git/config.lock`. Keep git metadata on the 60 GB container disk via `--separate-git-dir=/root/IsaacSimSensors.git`, and keep `PM_PACKAGES_ROOT`, `PIP_CACHE_DIR`, and `/tmp` on `/root/.cache/...`.
2. **Step B — Build Isaac Sim with the 5 new extensions:**
   - Install `build-essential git-lfs gcc-11 g++-11` and set `gcc-11`/`g++-11` via `update-alternatives` (GCC 11 is mandatory).
   - Ask the user for explicit NVIDIA EULA acceptance before first `./build.sh --release --no-docker` (do not silently create `.eula_accepted`).
   - Confirm `_build/linux-x86_64/release/exts` includes all 5 `isaacsim.sensors.experimental.*` extensions and `_build/linux-x86_64/release/tests/tests-isaacsim.sensors.experimental.{multiphysics_core,spectral_thermal}.sh` were generated.
3. **Step C — Run & Fix Kit Integration Tests:**
   - Run `./tests/tests-isaacsim.sensors.experimental.multiphysics_core.sh` and `./tests/tests-isaacsim.sensors.experimental.spectral_thermal.sh` from `_build/linux-x86_64/release`.
   - Watch for the high-probability issues noted in `GEMINI_HANDOFF_MULTISENSOR.md` Section 6: Fabric/usdrt pose reads in `_MultiSensorStepManager._read_world_poses`, `SimulationManager` callback signatures, `impl/__init__.py` Kit-only imports, and test geometry/orientation assumptions.
   - Verify no per-step USD attribute reads occur in the chosen pose backend.
4. **Wrap-up:**
   - Run `./format_code.sh`, commit and push verified fixes to `origin/multisensor-phase1`, **stop the Pod** (`pod-action: stop`) so GPU billing ends, and report: GPU model, new benchmark `ms/step`, both `tests-*.sh` pass counts, and every fix made.

### Suggested Opening Prompt for Claude Code (Steps B–C)
> Read `CLAUDE_HANDOFF_MULTISENSOR.md` (Section 9) and `GEMINI_HANDOFF_MULTISENSOR.md` (Sections 5–6). First fix the `HeatDiffusionGrid.sample()` full-grid copy bug in `thermal_dynamics.py` locally and verify the standalone Warp tests. Then help me resume/start a Runpod GPU pod (with a `stopAt` cap and my go-ahead on price + EULA), optimize the CUDA benchmark below `1.00 ms`, and execute **Steps B and C** (Isaac Sim build + Kit integration tests for `multiphysics_core` and `spectral_thermal`). Stop the pod when done.
