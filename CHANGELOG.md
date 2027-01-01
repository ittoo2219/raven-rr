# Changes

Releases of RAVEN RR. "Model v1.1" names the trained network, not a release.

## 0.1.1

A release of fixes. The network and its weights are those of 0.1.0 (model v1.1); nothing was retrained.

**Unity HDRP: the picture changes**
- **Diffuse indirect light had about half its brightness in projects whose Light Probe System is Adaptive Probe Volumes**
  (the default of HDRP 17). HDRP packs a flag into the G-buffer channel the pass read as ambient occlusion. If you raised
  `indirectScale` or the exposure to make up for it, take that back.
- The bounce light of the sun was multiplied by a constant colour (0.85, 0.82, 0.78) in every project. The tracer now
  applies what HDRP applies to its own sunlight (the loss of light in the air of the physically based sky, else nothing).
- Rough metals and smooth surfaces get the factors HDRP's Lit material puts on its own indirect light (rough metals:
  +10 % at roughness 0.5, 1.3 to 1.4 times at 0.7; smooth non-metals: down to 0.9 times).
- The indirect light is composited at the resolution of the screen, on each pixel's own surface. Thin objects lit by
  indirect light no longer have stair steps that TAA, DLSS and FSR cannot smooth.
- Emission maps are read: a sign that glows in parts lights its surroundings with those parts only. (As before, a Lit material
  counts only if its Emission > Global Illumination is Realtime or Baked; HDRP's default is None. The pass now says how many
  glowing materials are left out, and `traceEmission` takes them all.) Surfaces with a shader
  the tracer does not know are 50 % grey instead of pure white. Unlit materials give off the brightness they have on
  screen.
- Lights in the tracer follow HDRP in more points: several different cookies, IES profiles, lights inside their bulb or
  housing, no range attenuation, shadow strength, radius, light layers, Affect Diffuse / Specular, fade distance, and the
  height fog between a light and the surface. Objects whose Rendering Layer Mask is "Everything" are lit in the tracer (with
  Light Layers on they were lit or not at random).

**Unity HDRP: behaviour**
- **Delete `Assets/NRLive/Plugins/x86_64/nrrr_unity.dll` after the update** (with the Editor closed). The plugin is now
  `nrrr_unity_2.dll`: Unity keeps a native plugin loaded, and an import cannot replace a loaded one.
- When the pass cannot start, stops or skips frames, HDRP's own indirect light comes back and the log says why. Before,
  the scene stayed without indirect light, or with a frozen one. An error costs one frame, no longer the whole session.
- HDRP's indirect light is turned off for the target camera only. Transparent objects, water, particles, what other custom
  passes draw after it and other cameras keep it. No Volume is added to the scene any more. HDRP's ray tracing is off on all
  cameras while RAVEN RR runs (both at once hung the GPU) and is given back when it is switched off.
- Without a camera tagged MainCamera, the one with the largest picture on the screen is used. Two components (a level
  loaded on top of another) no longer disturb each other: the second one waits.
- `ResetHistory()` really drops the history of the network, without waiting for the GPU.
- Cameras with lens shift or a custom projection matrix: motion vectors, tracer and composite follow the matrix.
- Player builds: HDRP's shader keywords are no longer changed, so transparent materials no longer ask for shader variants
  that a build does not have.
- Objects that get their mesh late, whose mesh or materials are changed or swapped, that are shared between LOD levels,
  and changed material values reach the tracer. Unity terrains are traced. Objects on layers the camera does not draw are
  left out. A lower level of detail on the screen moves with the right motion vectors.
- A moving, switched or flickering light no longer rebuilds the light list: about 1 ms instead of 53 ms of CPU time per
  frame with 3,000 lights. New objects are registered a few per frame.
- The tracer no longer traces an unused ray and writes two targets instead of eight (0 to 15 % less GPU time in four test views).
- The plugin no longer needs the Visual C++ runtime on the player's PC, and works in folders with any characters in
  their names.
- New: `RefreshRenderer`, `SetMaterialKicks`, `traceEmission`, `ravenLayers`, `skipSsao`, `Notes`, `PluginInfo`. Removed: `sunAttenuation`
  (see above; `directionalLightScale` is the extra factor now) and `useHdrpMotionVectors`.

**Passes, runners and the GPU check**
- `flags` 32 drops the history in one frame on the GPU's own timeline, for camera cuts.
- The view direction follows an off-centre projection (new constant `shift`; the last of the 16 constants).
- Every frame size but 640 × 360 is refused with a message. Before, another size gave a wrong picture without an error.
- Vulkan: `--net auto` falls back to the plain network when the one on matrix units cannot be created. Missing device
  limits are named. The workgroup sizes that are fastest on an RTX 5070 are the default (the old ones:
  `--nn-tile-preset untuned`).
- The Unity plugin: `NRRR_Version` 2, `NRRR_State`, and calls from two threads no longer crash it.
- The runners end with an exit code that says what failed, and count NaN and infinite values as a failure. New:
  `--reset-test`.
- The GPU check prints one line for each API and one result, and tells "cannot run here" from "wrong picture or stopped".
- `build_spv.py` also builds the kernels for matrix units. CMake 3.20 is enough; the Vulkan SDK is needed for the Vulkan
  runner only.

**Documents**
- The integration guide says much more about the two ends of the denoiser: which light goes in, how to divide by the
  material, where to sample, how to get from the output to the picture, what to do on a cut. New: the network layer by layer
  with the order of the weights, and a table of all bindings. Chapter 7-4 (Unity HDRP) is rewritten.
- The sources of the formulas are named in `NOTICE`.

## 0.1.0 (2026-12-20)

First public release: model v1.1, Vulkan and D3D12 passes, the GPU check, the Unity HDRP package.
