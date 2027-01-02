# Handoff: multi-sensor Phase 0 + 1 — build and verify on a cloud GPU machine

Audience: an agent (Antigravity / Gemini) continuing this work in an online Linux environment with an NVIDIA GPU.
Read `AGENTS.md` and `CLAUDE_HANDOFF_MULTISENSOR.md` (the original spec) first. This file only covers the current
state and how to build, run, and verify it.

## 1. State of the work

Base: Isaac Sim `6.3.0-rc.22`, branch `release/6.3`, upstream `https://github.com/isaac-sim/IsaacSim.git`.

Everything is **new, untracked files**. No existing file was modified and nothing is committed.

| Path | Content | Status |
| --- | --- | --- |
| `source/extensions/isaacsim.sensors.experimental.multiphysics_core/` | 10 spectral bands, material registry, Warp scene cache, transport kernels, USD scene population, step manager | Physics verified standalone on CPU; step manager never run |
| `source/extensions/isaacsim.sensors.experimental.spectral_thermal/` | Multi-band lights, cameras, photodiodes, thermistor, PIR, ToF, heat solvers, Kit runtimes | Models verified standalone on CPU; Kit classes never run |
| `source/extensions/isaacsim.sensors.experimental.{acoustic,rf_nav,env_hazmat}/` | Log-only stubs (Phases 2-4) | Scaffold only |
| `source/apps/isaacsim.exp.multisensor.kit` | App that inherits `isaacsim.exp.base` with low-visuals RTX settings | Never launched |

Verified so far (Windows laptop, Intel graphics, Warp on CPU, no Kit):

- `multiphysics_core`: 40 standalone tests pass.
- `spectral_thermal`: 39 standalone tests pass, including the glass, NDVI, and fluorescence acceptance tests.
- Benchmark rig: about 46 ms per step on CPU. The 1.0 ms budget is asserted only on CUDA, so it has never been checked.

Not verified at all (this is the job for the cloud machine):

1. The build: premake pickup of the five extensions, their `extension.toml` files, and the `.kit` app.
2. Kit-only modules: `multiphysics_core/python/impl/{extension,step_manager}.py` and
   `spectral_thermal/python/impl/{extension,multi_band_light,sensor_runtime}.py`. They have never been imported.
3. Kit integration tests: `multiphysics_core/python/tests/test_step_manager.py` and
   `spectral_thermal/python/tests/test_spectral_thermal_sensors.py`. Only syntax-checked. Expect to fix things.
4. GPU timing of the benchmark (< 1.0 ms per step on CUDA).

## 2. Getting the files onto the cloud machine

The files exist only in the local working tree, and `origin` is the upstream NVIDIA repository (no push access).
Pick one:

- **Fork and push** (preferred): on the local machine, create a branch, commit the untracked paths from the table
  above plus the two handoff documents, and push to a personal fork. Clone that fork in the cloud.
- **Archive**: on the local machine, from the repository root:

  ```bash
  tar czf multisensor.tgz CLAUDE_HANDOFF_MULTISENSOR.md GEMINI_HANDOFF_MULTISENSOR.md \
      source/apps/isaacsim.exp.multisensor.kit \
      source/extensions/isaacsim.sensors.experimental.{multiphysics_core,spectral_thermal,acoustic,rf_nav,env_hazmat}
  ```

  In the cloud, clone upstream at `release/6.3` and extract the archive in the repository root.

Committing and pushing need the user's go-ahead; do not do it unasked.

## 3. Cloud machine requirements

- Ubuntu 24.04 (or 26.04), x86_64.
- NVIDIA GPU with a current driver. Any CUDA GPU is enough for step A. Kit needs an RTX-class card
  (A10G, L4, L40S, A40, RTX 4080 or better); check that `nvidia-smi` works.
- For a full source build: about 100 GB free disk, 32 GB RAM or more, internet access for packman dependencies.
- No display is needed; everything below runs headless.

## 4. Step A — standalone Warp tests on the GPU (no build, about 5 minutes)

This is the fastest way to get the missing GPU number. It needs only Python 3.10+ and a CUDA driver.

```bash
cd <repo root>
python3 -m venv ~/.venv-warp
~/.venv-warp/bin/pip install warp-lang numpy usd-core

for ext in multiphysics_core spectral_thermal; do
  ~/.venv-warp/bin/python -m unittest discover \
      -s source/extensions/isaacsim.sensors.experimental.$ext/python/tests -p "test_warp_*.py"
done
```

Expected: 40 and 39 tests pass. The Warp banner must list a `cuda:0` device. The first run compiles the kernels
for CUDA and takes a few minutes.

The benchmark alone:

```bash
~/.venv-warp/bin/python -m unittest discover \
    -s source/extensions/isaacsim.sensors.experimental.spectral_thermal/python/tests -p "test_warp_perf_benchmark.py"
```

It prints `Multi-sensor rig on 'cuda:0': ... median X ms per step` and fails if the median is 1.0 ms or more.
The budget can be changed for diagnosis with `ISAACSIM_MULTISENSOR_BUDGET_MS`.

If it misses the budget, likely causes in order: Python launch overhead of the several `wp.launch` calls per
sensor (record them once with `wp.launch(..., record_cmd=True)` and replay), the per-light Python loop in
`WarpSceneCache.sync()`, and the two `wp.Mesh` refits. Measure before changing anything; do not loosen the
assertion.

## 5. Step B — build Isaac Sim with the new extensions

A build is required even though the extensions are pure Python: premake links new extensions into
`_build/.../exts` and generates their test launchers.

```bash
sudo apt-get update
sudo apt-get install -y build-essential git-lfs gcc-11 g++-11
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-11 200
sudo update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-11 200

cd <repo root>
git lfs install && git lfs pull
./build.sh --release --no-docker
```

- GCC/G++ 11 is mandatory; newer versions are not supported.
- The first build asks to accept the NVIDIA license terms interactively and stores the answer in
  `.eula_accepted`. That acceptance is the user's decision: ask the user, do not create the file yourself.
- See `.cursor/rules/build_instructions.mdc` for other options.

After the build, check that the extensions were picked up:

```bash
ls _build/linux-x86_64/release/exts | grep sensors.experimental
ls _build/linux-x86_64/release/tests | grep -E "multiphysics_core|spectral_thermal"
```

If they are missing, compare each new `premake5.lua` with
`source/extensions/isaacsim.core.experimental.materials/premake5.lua`, which they mirror.

Alternative without a source build: use an Isaac Sim 6.x binary install or the NGC container, and add
`--ext-folder <repo root>/source/extensions` when launching Kit. The generated `tests-*.sh` launchers do not exist
in that case, and the version must match 6.3 closely enough for the `isaacsim.core.experimental.*` APIs used.

## 6. Step C — Kit tests

```bash
cd _build/linux-x86_64/release
./tests/tests-isaacsim.sensors.experimental.multiphysics_core.sh
./tests/tests-isaacsim.sensors.experimental.spectral_thermal.sh

# one test only
./tests/tests-isaacsim.sensors.experimental.spectral_thermal.sh -f "test_glass_blocks_lwir_and_uvc"
```

Each launcher runs both the Kit integration tests and the `test_warp_*.py` files inside Kit. Details are in
`.cursor/rules/test_instructions.mdc`.

Things most likely to need fixing, since none of this has run:

- **Pose reads with Fabric.** `_MultiSensorStepManager._read_world_poses` uses `XformPrim.get_world_poses()`.
  The test settings enable the Fabric scene delegate, so the default backend may return stale poses for bodies
  moved by PhysX. If `test_lifecycle_and_scene_population` fails on the falling-body height, set
  `/exts/isaacsim.sensors.experimental.multiphysics_core/pose_backend` to `fabric` or `usdrt`, then make the
  working value the default in `multiphysics_core/config/extension.toml`. Also confirm the chosen path does no USD
  attribute reads per step (a guardrail in the original spec).
- **Callback signatures.** `step_manager.py` registers `PHYSICS_POST_STEP`, `SIMULATION_STARTED`, and
  `SIMULATION_STOPPED` callbacks copied from the pattern in
  `isaacsim.sensors.experimental.physics/python/impl/common.py`. Compare against it if a callback never fires.
- **Imports.** `impl/__init__.py` in both extensions imports the Kit-only modules only when `import omni.ext`
  succeeds; a typo there shows up as a missing name such as `MultiBandLight`.
- **Test assumptions.** The Kit tests assume `Cube` prims become 12-triangle meshes in the cache, that an app
  update advances one physics step, and specific light and sensor orientations (lights emit along local -Z;
  sensors look along +X). Fix the test if the assumption is wrong, fix the code if the physics is wrong.

## 7. Step D — run the app

```bash
cd _build/linux-x86_64/release
./kit/kit apps/isaacsim.exp.multisensor.kit --no-window
```

If `apps/isaacsim.exp.multisensor.kit` is not in the build output, pass the source path
`<repo root>/source/apps/isaacsim.exp.multisensor.kit`, and check how the other apps in `source/apps` are
deployed. Look in the log for the startup messages of the five extensions and for any error from them.

To drive it interactively from a cloud machine, see the `isaac-sim-web-viewer` and `isaac-sim-headless-deployment`
skills under `skills/`.

A minimal script to run in the app (Script Editor or `--exec`), after creating some geometry:

```python
import omni.timeline
from isaacsim.sensors.experimental.spectral_thermal import NIRIlluminatorLight, SensorPrim, SensorRuntime, ThermalCamera

light = NIRIlluminatorLight("/World/illuminator", wavelength_nm=940, power_w=5.0, positions=[0.0, 0.0, 2.0])
camera = SensorRuntime(SensorPrim.create("/World/thermal_camera", positions=[0.0, 0.0, 0.5]), ThermalCamera.flir_lepton())
omni.timeline.get_timeline_interface().play()
# after a few frames:
print(camera.model.get_temperature().mean())  # Kelvin
```

Keep a reference to every `SensorRuntime`: the step manager holds them weakly.

## 8. Rules that still apply

From `CLAUDE_HANDOFF_MULTISENSOR.md`:

- No extra RTX render products; no USD attribute reads in the per-step path; no CFD or FDTD.
- Pure Python + Warp; do not edit existing NVIDIA extensions; no dependency on `isaacsim.common`.
- `carb.log_*` instead of `print` or `logging` in extension code.
- Keep the physics importable with only NumPy and Warp so the `test_warp_*.py` layer keeps running without Kit.
- Run `./format_code.sh` before committing; a few test lines are longer than 120 characters.

Behaviours that are intended, not bugs:

- Only lights with the `isaac:spectral:bandPower` attribute take part in the transport.
- Transmittance is applied once per surface crossing, so a pane modelled as a thin box attenuates twice.
- Geometry subsets are not split; a mesh uses the material bound to the mesh prim.
- The benchmark asserts its budget only on CUDA.

## 9. Definition of done for this handoff

1. Step A passes on `cuda:0` and the benchmark median is reported (pass or fail against 1.0 ms).
2. The build succeeds with the five extensions and the app.
3. Both `tests-*.sh` launchers pass, with every fix listed.
4. The app starts without errors from the new extensions.
5. A short report to the user: the GPU model, the measured step time, what was changed and why, and anything
   still failing. Phases 2-5 (acoustic, RF/navigation, hazmat, ROS bridges) start only after that, on request.

## 10. Runpod Pod Spec & Live Video-Out Portal (`8080/http` + `8888/http`)

The user's Runpod account is connected via MCP (`runpod`) with a prepaid balance and an existing free 100 GB global volume:

- **Git fork & branch:** `https://github.com/EthanCui2008/IsaacSimSensors` (`multisensor-phase1`)
- **Global volume:** `dusty_rose_bat` (`volumeId: "cmyaxsq5r000007if94fjf2iw"`), mounted at `/workspace` via `mounts.global`.
  - **Important:** Do NOT pass `templateId` or `mounts.persistent` alongside `mounts.global` (`create-pod` rejects combining persistent + global with HTTP 400). Pass `image` directly instead.
- **Image (verified from `list-public-templates` → `runpod-torch-v280`):**
  `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`
- **Pod config:** `disk: 60`, `gpu: { id: "<verified-in-stock-id>", count: 1, minCudaVersion: "12.8" }`, `ports: ["8888/http", "8080/http"]`, `startJupyter: true`.
- **Keep `/workspace` under 100 GB free tier:** Keep `PM_PACKAGES_ROOT`, `PIP_CACHE_DIR`, and `/tmp` on the 60 GB container disk (`/root/.cache/...`), putting only the repo and `_build` on `/workspace`.
- **Remote execution:** Use `exec-pod` to clone `multisensor-phase1` into `/workspace/IsaacSimSensors` and run Steps A–D directly.

### Live Browser Video-Out Portal (`https://<podId>-8080.proxy.runpod.net`)
Because Runpod Pods run inside containers without Docker-in-Docker (making raw UDP 47998 Isaac Sim WebRTC unreliable), expose **browser video out** over Runpod's built-in HTTPS proxy:

1. **Port `8080/http` — Live Multi-Band Video Portal (`tools/multisensor_portal.py`):**
   - Pure-Python HTTP server binding `0.0.0.0:8080` (stdlib `http.server` + `Pillow`/`numpy`) streaming a **live 2×2 MJPEG feed** (`LWIR Thermal` Inferno colormap + Kelvin readout, `NIR-940`, `SWIR-1550`, `RGB / NDVI`) straight from the Warp GPU transport loop (or Kit sensor frames) with live HTML controls (toggle UV-C / UV-A / NIR-940 / Solar lights, camera orbit, object temperature) and live `ms/step` FPS stats.
   - Protect with a token (`PORTAL_TOKEN` env var checked on `?token=...`) since `*.proxy.runpod.net` endpoints are publicly reachable by default.
   - Confirm `0.0.0.0:8080` is listening before handing back `https://<podId>-8080.proxy.runpod.net/?token=<token>`.
2. **Port `8888/http` — JupyterLab (`https://<podId>-8888.proxy.runpod.net`):** Built into the PyTorch image for viewing saved `.png`/`.mp4` outputs and using a web terminal.
