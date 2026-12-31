# Overview

The isaacsim.sensors.experimental.spectral_thermal extension provides multi-band (UV-C to LWIR) light emitters and Warp-based spectral, thermal, photodiode, PIR, and time-of-flight sensor models, together with lumped and grid heat transfer solvers. The sensors run at the physics rate on the scene cache of `isaacsim.sensors.experimental.multiphysics_core` and do not create RTX render products.

## Key Components

### Multi-band lights

{class}`MultiBandLight <isaacsim.sensors.experimental.spectral_thermal.MultiBandLight>` creates or wraps USD light prims and authors their radiant power in each of the 10 spectral bands (`isaac:spectral:bandPower`). The visible intensity of new prims is zero, so they do not change RGB renders. Presets: {class}`SolarSpectralLight <isaacsim.sensors.experimental.spectral_thermal.SolarSpectralLight>`, {class}`UVCLampLight <isaacsim.sensors.experimental.spectral_thermal.UVCLampLight>`, {class}`UVABlacklight <isaacsim.sensors.experimental.spectral_thermal.UVABlacklight>`, {class}`NIRIlluminatorLight <isaacsim.sensors.experimental.spectral_thermal.NIRIlluminatorLight>`, {class}`IRBeaconEmitter <isaacsim.sensors.experimental.spectral_thermal.IRBeaconEmitter>`, {class}`SWIRIlluminatorLight <isaacsim.sensors.experimental.spectral_thermal.SWIRIlluminatorLight>`, and {class}`BlackbodyHeatLamp <isaacsim.sensors.experimental.spectral_thermal.BlackbodyHeatLamp>`. The same spectra are available without Kit as {class}`MultiBandLightSpec <isaacsim.sensors.experimental.spectral_thermal.MultiBandLightSpec>` objects (`create_*_spec` functions).

### Sensor models

Sensor models are plain Python objects that are stepped against a scene cache:

- Cameras: {class}`SpectralCamera <isaacsim.sensors.experimental.spectral_thermal.SpectralCamera>`, {class}`ThermalCamera <isaacsim.sensors.experimental.spectral_thermal.ThermalCamera>` (radiometric LWIR with NETD, fixed-pattern noise, and flat-field correction; FLIR Lepton/Boson, MLX90640, AMG8833, and MLX90614 presets), {class}`NIRCamera <isaacsim.sensors.experimental.spectral_thermal.NIRCamera>` (switchable IR-cut filter), {class}`SWIRCamera <isaacsim.sensors.experimental.spectral_thermal.SWIRCamera>`, and {class}`MultispectralCamera <isaacsim.sensors.experimental.spectral_thermal.MultispectralCamera>` (NDVI).
- Photodiodes: {class}`SpectralPhotodiode <isaacsim.sensors.experimental.spectral_thermal.SpectralPhotodiode>`, {class}`UVSensor <isaacsim.sensors.experimental.spectral_thermal.UVSensor>` (UV index, solar-blind flame detection), {class}`SpectralColorSensor <isaacsim.sensors.experimental.spectral_thermal.SpectralColorSensor>` (lux, PAR, spectral channels), and {class}`IRBeaconReceiver <isaacsim.sensors.experimental.spectral_thermal.IRBeaconReceiver>` (modulated beacons).
- Others: {class}`ThermistorSensor <isaacsim.sensors.experimental.spectral_thermal.ThermistorSensor>` (contact or air temperature with thermal lag), {class}`PIRMotionSensor <isaacsim.sensors.experimental.spectral_thermal.PIRMotionSensor>`, and {class}`MultiZoneToFSensor <isaacsim.sensors.experimental.spectral_thermal.MultiZoneToFSensor>`.

The sensor frame has +X forward, +Y left, and +Z up.

### Heat transfer

{class}`LumpedThermalSolver <isaacsim.sensors.experimental.spectral_thermal.LumpedThermalSolver>` advances a lumped-capacitance network (heat generation, convection, radiation, and conduction links) and writes the node temperatures to the scene cache, where thermal cameras and thermistors see them. {class}`HeatDiffusionGrid <isaacsim.sensors.experimental.spectral_thermal.HeatDiffusionGrid>` solves heat conduction on a voxel grid.

### Kit runtimes

{class}`SensorRuntime <isaacsim.sensors.experimental.spectral_thermal.SensorRuntime>` attaches a sensor model to a prim ({class}`SensorPrim <isaacsim.sensors.experimental.spectral_thermal.SensorPrim>`): the model follows the prim and is stepped after each physics step. {class}`ThermalDynamicsRuntime <isaacsim.sensors.experimental.spectral_thermal.ThermalDynamicsRuntime>` drives prim temperatures from a thermal network.

## Example

```python
from isaacsim.sensors.experimental.spectral_thermal import (
    NIRIlluminatorLight,
    SensorPrim,
    SensorRuntime,
    ThermalCamera,
)

# a covert 940 nm illuminator and a FLIR Lepton style camera on a robot
light = NIRIlluminatorLight("/World/robot/illuminator", wavelength_nm=940, power_w=5.0)
camera = SensorRuntime(
    SensorPrim.create("/World/robot/thermal_camera", translations=[0.1, 0.0, 0.2]),
    ThermalCamera.flir_lepton(),
)
# ... play the timeline and step the simulation, then:
temperature_k = camera.model.get_temperature()  # (120, 160) array in Kelvin
```

## Tests

Files named `test_warp_*.py` are standalone tests that run without Kit, including the glass, NDVI, and fluorescence acceptance tests and the performance benchmark (its 1.0 ms budget is enforced on CUDA devices only):

```bash
python -m unittest discover -s source/extensions/isaacsim.sensors.experimental.spectral_thermal/python/tests -p "test_warp_*.py"
```
