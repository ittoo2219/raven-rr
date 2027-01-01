# RAVEN RR Integration Guide (release 0.1.1 preview, model v1.1)

Release 0.1.1 corrects 0.1.0, the first public release; both ship model v1.1. In this guide v1.0, v1.1 and v1.2 name
generations of the trained model (v1.0 was used during development and never released), not releases. Until release 1.0, inputs,
file formats and the API may change without a compatibility promise.

(Phase 4 implementation, 2026-12-07. Updated to the v1.1 weights on 2026-12-10. Corrected and completed on 2027-01-01.
Release-preparation note added on 2026-12-16.)

Some sections mention the authors' Unity test project (`NRLive.cs`, the walkable demo under `Assets/NRLive/Demo`,
the `AgentScripts/*Check.cs` measurements, the packaging script). Those files are not part of this preview; they
are described because the measurements in this guide were made with them.

RAVEN RR is an open, lightweight neural ray reconstruction (denoiser) for 1-sample-per-pixel ray-traced diffuse and
specular indirect light. This guide explains how to plug RAVEN RR (v1.1) into a game engine's renderer. It is based on
the Slang compute shaders (`passes.slang` for the passes, the network in `nn_conv.slang` / `nn_conv_cm.slang`), the
Vulkan and D3D12 runners, and the Unity native plugin. What was only calculated, read in code or expected is marked as
such.

Where to start: which light goes in (2-1), one point per pixel (2-3), how to drop the history (2-6), what to do with the
output (3-1). On D3D12 also the warning about fp16 buffers (7-1).

- Model: **RAVEN RR v1.1** (final checkpoint at step 100,000, blend rule `f100k_esc005`, depth input D0@33.2). The
  exported weights are in `weights/` (`weights_fp16.bin`, `weights_fp32.bin`, `weights.txt`; their layout is in
  section 4-1).
  - The network shape, the inputs and the shader constants (c 0.7, floor 0.03, esc 0.05, depth cap 33.2, ...) are the
    same as v1.0. **Only the weight files changed**, so the shaders did not have to be rebuilt.
  - v1.0 is the final model of Phase 3-B2. It was never released. This guide names it only for comparison.
- Resolution: **only 640×360 works** (half of a 720p internal resolution). The passes take W and H, but the sizes of the
  network's tensors are constants (`NetTensors()` in `nn_net.h`). Since 0.1.1 the runners and the Unity plugin refuse
  every other size (0.1.0 did not check it: a larger size would give a wrong picture without an error). In PyTorch the
  same weights also held up at 1280×720 (3 rooms: 0.36, 0.64 and 0.75 times the error at 640×360), but the shaders cannot
  run that size yet.
- Tested GPUs: see the note of 2026-12-16 below.
- Terms
  - **1spp**: one sample per pixel. The light is computed with very few random rays, so it is very noisy. (RAVEN RR's own
    Unity tracer follows two paths per pixel, one diffuse and one specular.)
  - **Direct light** travels from a lamp or the sun straight to the visible surface. **Indirect light** was reflected by
    another surface first. Section 2-1 says exactly which light RAVEN RR takes.
  - **Demodulation**: divide the light by the surface color before processing, and multiply the color back at the end.
    This smooths only the light, without blurring textures.
  - **G-buffer**: the images that describe the visible surface of every pixel (normal, depth, color, roughness).
  - **History**: what earlier frames have collected at the same point of a surface.
  - **Arena**: all GPU memory that RAVEN RR uses lives in one large buffer, which is split into regions.
  - **Ping-pong**: the previous frame's state and the next frame's state live in two regions, and the two swap roles
    every frame (no copy needed).
  - **Closed loop**: the shaders run a sequence (64 frames) feeding their own state forward, and every frame is compared
    with the PyTorch reference run of the same sequence (`ref.bin`).
- Internal labels used in this guide
  - Phase 3, Phase 4, "step 4-3" (Vulkan matrix-unit version), "step 4-4" (D3D12 version) and "step 4-5" (Unity native
    plugin) are stages of the development, not sections of this guide. P0 to P8 are the passes (chapter 4).
  - M3, M4, M5: one-time reports on a frozen Unity HDRP benchmark (three 64-frame sequences `seq_cam`, `seq_light`,
    `seq_obj`, all in **one and the same hall**, with 4096spp references; used for reporting only, never for tuning). M3 =
    v1.0 in PyTorch (Phase 3), M4 = v1.0 in the shaders (Phase 4), M5 = v1.1. Chapter 10 says how the references are made.
  - U4, U5: Unity test sequences used for model selection (U5 covers light switching). `seq_val_v11`: Blender
    validation sequences for v1.1.
  - 3-B2 = the v1.0 model. P2F = the Phase 2 final model. p8a = an earlier prototype model.
  - GI, as a metric: an error score on the indirect light (lower is better).

---

## Note of 2026-12-16: choosing a version, requirements, tested GPUs

Added for the release, corrected on 2027-01-01.

- **The runners pick the version automatically.** They query the device and choose what it can run:
  - `--device auto`: Vulkan picks discrete > integrated > virtual > CPU. D3D12 picks the first hardware adapter in
    high-performance order.
  - `--variant auto`: fp16 ("prod") where the device has native 16-bit shader ops (D3D12) or Vulkan 16-bit storage +
    `shaderFloat16` (+ `shaderInt16` for the plain network). Otherwise all-fp32 ("x32").
  - `--net auto`: on Vulkan, the matrix-unit "cm" network when it is available, else the plain network (since 0.1.1 also
    when creating the "cm" network fails). On D3D12, the plain network.
  - `--probe`: prints what the device offers and what auto would choose. It runs nothing.
- **Requirements of the cm (cooperative-matrix) network** (Vulkan):
  - `VK_KHR_cooperative_matrix` in compute shaders
  - the Vulkan memory model with device scope
  - int16 and fp16
  - an fp16 × fp16 → fp32 16x16x16 shape
  - subgroups of 32 lanes (the default, or required through Vulkan 1.3 subgroup size control with full subgroups)
  - With the 16x8x16 and 16x8x8 shapes too, it uses the mixed-shape kernels tuned on NVIDIA. With only 16x16x16, it
    uses a 16x16x16-only mode (`--cm-shapes k16`) that zero-pads channels to multiples of 16 (same results).
  - Since 0.1.1 the per-layer tiles tuned on an RTX 5070 are the default (before, only with `--nn-tile-preset 5070`;
    `--nn-tile-preset untuned` selects the older ones).
- **Unity plugin**: it keeps "prod" when the GPU has native 16-bit shader ops and passes the start-up self-test (7-1).
  Otherwise it falls back to the all-fp32 passes ("x32") and logs it. It needs shader model 6.2.
- **Plain network on Vulkan GPUs: uses its own tiles for layers 7–14 (2026-12-16).** With the tiles D3D12 uses (PX 1
  at 45 × 80 and 23 × 40), the plain kernel ended in `VK_ERROR_DEVICE_LOST` on an RTX 5070 at layer down.2.0 (also
  with every access bounds-checked and after `spirv-opt -O`), although it runs correctly on D3D12 on the same GPU and
  on lavapipe; the cause is not known. On Vulkan those layers therefore use the 90 × 160 tile (16 × 8, PX 2;
  `DefaultTile(..., vulkan = true)` in `nn_net.h`, the same in `build_spv.py`). With it the plain network runs on the
  5070 (8 scenes × 64 frames, fp16 and fp32, validation and bounds checks clean) and takes 0.98 ms (fp16) / 1.33 ms
  (fp32), against 1.02 ms on D3D12. It also passed on an Intel integrated GPU (64 frames, 2026-12-18). Fallback, if a
  GPU fails with these tiles: PX 1 with `nn_conv_nosmem.slang`, a kernel without shared memory (1.62 ms on the 5070;
  `build_spv.py` uses it for any PX 1 layer on Vulkan).
- **Hardware verified so far**: NVIDIA RTX 5070 / 5070 Ti / 3060 Laptop, AMD RX 9060 XT, Intel integrated graphics (Core
  Ultra 7 155U) (the GPU check passed on D3D12 and Vulkan with no manual fixes). WARP and lavapipe (software) for
  correctness. Intel Arc discrete GPUs: not verified.

---

## 1. What it does and what it needs

Every frame, RAVEN RR takes **18 input planes** from the engine (1spp diffuse and specular, plus the G-buffer) and
produces noise-free **indirect light (demodulated radiance, diffuse 3 + specular 3)** at 640×360. "Indirect light" here
means all light that arrives at the visible surface except the direct light of lamps and the sun (2-1).
It keeps the previous frame's result as state and reprojects it with the motion vectors (temporal accumulation is
inside RAVEN RR).

| | Vulkan (matrix-unit version) | D3D12 (plain version) |
|---|---|---|
| Whole frame (P0 to P7, median) | **0.691ms** (0.692 to 0.694ms per frame on the M4 frozen benchmark) | **1.42ms** (also 1.42ms inside Unity) |
| of which NN | 0.313ms | 1.02ms |
| VRAM (allocated by RAVEN RR) | **61.98MB** | **63.29MB** (the Unity plugin: 65.3MB, including small buffers for checks) |
| Requires | `VK_KHR_cooperative_matrix` (fp16 inputs, fp32 accumulation) | Plain compute shaders, SM 6.2 (fp16 with native 16-bit ops, else the fp32 build `x32`, chosen automatically) |
| RTX 3060 Laptop (measured): whole frame, NN | 1.51ms, 0.59ms | 3.46ms, 2.36ms |

- Numbers are for an RTX 5070 at 640×360, except the last row. The engine input (15.82MB, owned by the engine) is not
  counted in VRAM.
- Vulkan without matrix units (the plain version) takes 1.38ms on the 5070, of which 0.98ms NN. In our runner its network
  does not share memory with the passes, so it needs about 90MB (calculated, not measured).
- The full requirement list of the cm network is in the 2026-12-16 note above.
- For comparison: NRD REBLUR 0.255ms, RELAX 0.337ms (VRAM increase 24 to 26MB).
- Quality: in Phase 4's M4 (the frozen Unity 4096spp benchmark, reported once, 2026-12-07), both Vulkan and D3D12
  reproduced the metrics of Phase 3's M3 (PyTorch). The largest differences were PSNR 0.010dB, FLIP 0.0002 and 0.53% on
  the relative metrics (the thresholds were 0.05dB, 0.002 and 2%). The number of frames to recover after a light
  switches on, and the M3 targets reached (4/6), were also the same.
- v1.1 quality (M5, same frozen benchmark, reported once, 2026-12-10): the shaders reproduced the v1.1 PyTorch model
  within the same tolerances as M4. Compared with v1.0, FLIP is better on all 3 sequences (0.1695 / 0.1642 / 0.1685 →
  0.1640 / 0.1611 / 0.1643), recovery after a light switches on goes from 7 → 4 frames, and the brightness bias in the
  trails of moving objects goes from −22.8% → −14.8%. Specular relative MSE is worse (M3 targets reached 4/6 → 3/6).
  See chapter 10.
- Speed and VRAM are the same as v1.0 (re-measured with the v1.1 weights: Vulkan 0.694ms, NN 0.314ms, 61.98MB;
  D3D12 1.422ms, 63.29MB).

---

## 2. Input conventions (what the engine passes every frame)

**One fp32 buffer holding 18 planes, planar**: element `[c][y][x]`, y runs **top to bottom**, size 18 × W × H
(W × H = 640 × 360). The center of pixel (x, y) is ((x + 0.5) / W, (y + 0.5) / H). "Pixel" in this chapter means a pixel
of these planes, not of the display.

| Planes | Name | Convention |
|---|---|---|
| 0 to 2 | 1spp diffuse | Linear RGB, demodulated (2-2), 0 or more (set negatives to 0). **In a unit that does not change from frame to frame**: undo the engine's exposure or pre-exposure, because RAVEN RR computes its own exposure s in P0. Which light: 2-1. Unity: `_OutDiff` of the package's own 1spp DXR tracer, `NRTraceLive.raytrace` |
| 3 to 5 | 1spp specular | Same as above (Unity: `_OutGloss`) |
| 6 to 8 | Albedo | Diffuse color, linear (base color × (1 − metallic), 0 to 1). The network uses only its luminance |
| 9 | Roughness | Perceptual roughness (1 − smoothness) |
| 10 | Metallic | 0 to 1. No shader of this version reads it |
| 11 to 13 | Normal | Unit vector in **view space** (OpenGL convention: +x right, +y up, the camera looks down −z; surfaces facing the camera have z > 0). Use the shading normal, the same one the light was computed with. 0 for pixels with no object |
| 14 | z | **Depth along the camera axis** (positive; any unit, because only ratios are used). Pixels with no object (sky): **0 or 1000 and above** (Unity uses 1e4, Blender 0) |
| 15 | Coverage | Exactly 1 where there is an object, exactly 0 for sky. No values in between (anti-aliased edges): above 0.5 they count as an object, but the pixel then loses its history in every frame |
| 16 to 17 | Motion | **In pixels.** The surface at this pixel (x, y) was at (x + dx, y + dy) in the previous frame (y points down), without sub-pixel jitter (2-3). **0 means "at the same pixel", not "no history"** (2-6) |

**Pixels without geometry (sky):** light, albedo, metallic, normal, motion and coverage 0, z as in the table, roughness 1
(as in the Unity data; the Blender data have 0). The network also reads the light, albedo, normal and roughness of these
pixels; no shader masks them. **Never write the sky's light there**, although a path tracer has it at hand. With light as
bright as the mean of the diffuse input in them, the output changed by 5 to 6% within 4 pixels of the sky; with ten times
as much, by 9 to 11% (published scene, 6 frames, D3D12 runner on WARP, fp32).

In addition, pass the **field of view** every frame as constants (tan(horizontal FOV / 2), tan(vertical FOV / 2)).
It is used to compute N·V. If the center of the projection is not the center of the picture (a shifted lens, one eye of a
stereo pair), also pass `shift` (new in 0.1.1, chapter 4). The rays, z and the motion vectors must use the same
projection.

**Unit of the light**: any fixed unit works, as long as the picture's mean is not tiny. The exposure s is the mean
luminance of the diffuse input over the object pixels, but at least 1e-4. Measured in PyTorch: the result stays the same
down to a mean of 4e-4, and is off by 3% at 4e-5, 11% at 4e-6 and 58% at 4e-7.

### 2-1. Which light goes in

Planes 0 to 5 carry all light that arrives at the visible surface, **except the direct light of the lamps and the sun
that the engine shades itself**.

| Light | In planes 0 to 5? |
|---|---|
| Light reflected by at least one other surface before it reaches the visible surface | yes |
| Light that comes straight from the sky | yes, unless the engine adds it elsewhere |
| Light that comes straight from glowing surfaces (emissive meshes, screens) | yes, unless the engine adds it elsewhere |
| Direct light of analytic lights: point, spot and area lights, the sun | **no**: the engine adds it |
| What the camera sees directly: the glow of the visible surface itself, the sky | **no**: the engine draws it |

So the picture is: direct light + glow + RAVEN RR's light × surface colors. Every kind of light must appear exactly once.
If a lamp exists both as an analytic light and as a glowing mesh, leave one of the two out.

For a tracer that starts its rays at the visible surface this means: do not sample the lamps (the analytic lights) at the
visible surface itself. At the surfaces that the rays hit after that, add their glow and the light of the lamps there.
When a ray leaves the scene, add the sky. If your tracer also samples the sky or glowing surfaces directly at the visible
surface (next-event estimation, with or without MIS), **keep that light in the input**; without it the input is too dark.
`NRTraceLive.raytrace` in the Unity package is an example (`RayGen`, `TracePath`): `le` is the glow or the sky that the
first ray finds, `ind` is all light that was reflected at least once, and the input is le + ind.

**Mixing in the direct light of lamps breaks the result.** Measured on 2026-12-31 with the v1.1 weights in PyTorch,
without training, in 5 rooms with lamps or sun that the model had not seen (the error is the relative MSE of the whole
picture, lower is better; geometric mean of the errors, ordinary average of the PSNR over the rooms):

| Use | Error | PSNR |
|---|---|---|
| RAVEN RR gets the light of the table above; noise-free direct light is added afterwards | 0.0016 | 30.1dB |
| All light together goes through RAVEN RR | 0.0587 (37 times) | 26.1dB |

- What breaks is the edge of shadows: the shadow of a grid disappears, the edge of a sunlit patch spreads. The filter (P2)
  stops where the normal or the depth changes, and a shadow edge on a flat floor is neither.
- The total brightness stays within 6%, so averages do not reveal the mistake. Look at shadow edges.
- NRD RELAX and REBLUR fail on this input in the same way (0.0774 and 0.1592).
- **If nothing else draws the direct light** (a pure path tracer): write the lamps' light at the visible surface to a
  separate buffer and clean it another way, for example with shadow maps or a shadow denoiser (NRD has SIGMA for this). A
  plain running average over up to 32 frames gave an error of 0.0138 in the same test, but moving shadows lag behind.

**Paths per pixel.** The Unity tracer follows one path from the diffuse lobe and one from the specular lobe in every
pixel, so both signals have a value almost everywhere. Other ways, measured in PyTorch with the v1.1 weights:
- One path per pixel: choose the lobe at random with probability p, divide its light by p, write 0 for the other lobe. The
  error of the indirect light is 1.41 times as large; 1.25 times if p is kept between 1/4 and 3/4 (7 rooms).
- One path per pixel, but the light it finds is split over both lobes (evaluate both for the chosen direction, divide by
  the combined probability density). Cycles works like this, so most of the training data look like this. It should
  fit better than writing 0 (expected, not measured).
- More samples help little, because the filter always blurs by the same amount: 2spp lowered the difference to the
  reference by 2 to 6%, 4spp by 4 to 9% (5 sequences).
- Samples reused between pixels or frames (ReSTIR) were only imitated roughly: 1.11 times the error when 5×5 pixels share
  their samples, 1.36 times when samples are kept over time. Real ReSTIR output is not verified.

**Metals need a diffuse input too.** The exposure s is computed from the diffuse planes only. Trace a diffuse ray on
metals as well and write its light; the black diffuse color removes it from the picture later. In a view where the whole
diffuse input is 0 (for example only metal, from a path tracer that returns no diffuse light there), s falls to its floor
and only 12 and 22% of the specular light was left in the 2 rooms we tried.

### 2-2. Demodulation: divide by the surface color, multiply it back later

The factor taken out of the input and the factor multiplied back onto the output (3-1) must come from **the same
formula**.

| | Light of the visible surface | Factor | Value of one random ray that finds the light L |
|---|---|---|---|
| Diffuse | A_d × L_d | A_d = albedo (the Unity package also multiplies in the material AO) | L_d = L, if the direction is drawn with the cosine distribution |
| Specular | E_spec × L_s | E_spec = the share of light that the specular lobe reflects in total | L_s = L × F × G2 / G1 / E_spec, if the half vector is drawn from the visible normals of the GGX lobe (VNDF) |

- In general: L_d = (1/π) ∫ L (n·ω) dω and L_s = (1/E_spec) ∫ f_s L (n·ω) dω. Any way of drawing the ray is fine if its
  mean is the same. A ray that would start into the surface counts as 0.
- Compute L_d before the albedo comes in, instead of dividing by it afterwards. Black surfaces then need no special case.
- E_spec in the Unity package is an analytic fit that Epic Games published in the article "Physically Based Shading on
  Mobile" (Unreal Engine blog, 2014). Here it is the function `EnvBRDFApprox` in `NRTraceLive.raytrace` and
  `OpenRRComposite.shader`. f0 = reflectance at normal incidence, r = perceptual roughness:

  ```
  c      = r * (-1, -0.0275, -0.572, 0.022) + (1, 0.0425, 1.04, -0.04)
  a      = min(c.x * c.x, 2^(-9.28 * NdotV)) * c.x + c.y
  E_spec = f0 * (-1.04 * a + c.z) + (1.04 * a + c.w)
  ```

  The tracer divides by max(E_spec, 1e-4). The composite uses E_spec = 0 where the largest component of f0 is 1e-3 or
  less.
- This lobe counts one reflection on the microfacets. Engines often add the light that leaves a rough metal after several
  reflections (HDRP does). Multiply such a factor onto the output only. Since 0.1.1 the Unity package puts two factors of
  HDRP's material on the output (`matchHdrpShading`, on by default): this one, and what HDRP's diffuse lobe reflects
  compared with a Lambert surface (about 0.9 on smooth surfaces).
- Training data: the Unity rooms used exactly these factors, the Blender rooms Cycles' Diffuse Color and Glossy Color.
  Another good fit for E_spec should work if it is used on both sides (not tested).

### 2-3. One point per pixel: no jitter

**All 18 planes of a pixel must describe one and the same point of the scene**: the point that the camera ray of this
pixel hits. The 1spp rays start there; normal, depth, color and motion belong to it.

- Use the same place inside the pixel in every frame, best its center. The training data have no sub-pixel jitter.
- The Unity example takes, for output pixel (row i, column j), pixel (row 2i+1, column 2j) of its 1280×720 G-buffer and
  starts its rays there. So its point lies at (0.25, 0.75) of the pixel, counted from the upper left corner. The
  enlargement of the output must know this place (3-1).
- If your engine builds a half-resolution G-buffer, draw it without jitter and use the pixels at the same positions as the
  1spp trace.
- **With TAA or an upscaler**, jitter only the picture's own G-buffer, not the one for RAVEN RR. Our Unity demo does this;
  RAVEN RR's input stayed bit-identical with and without the jitter of the picture.
- If you cannot keep the jitter out: move the whole frame by one common offset, the same for the rays and the G-buffer,
  and **leave the offset out of the motion vectors**. A still camera must give a motion of 0, up to rounding (below 0.001
  pixel). Never use a different offset for each pixel. Measured in PyTorch without training: 0.98 to 1.10 times the error
  with offsets up to ±0.25 pixel, 0.96 to 1.24 times up to ±0.75 pixel (2 rooms, moving camera); in 1 room with a still
  camera the average of 4 frames did not get worse at ±0.25 pixel. A random offset for each pixel raised the error at
  edges from 0.016 to 0.020. The shaders have not been run with jittered input.

### 2-4. Clamp overly bright 1spp samples, relative to the screen exposure

Recommended, 2026-12-11. Do it while packing the input.
- Planes 0 to 5 must be finite (set NaN and infinity to 0). The runner also treats them as 0 (chapter 6, "Runner
  safeguards"), but the engine knows better which pixel it happened in.
- 1spp sometimes contains samples that are orders of magnitude brighter than the rest (a wall right next to a small
  light, a path that happens to hit an emissive surface). Passing them unclamped does not break the runner, but flicker
  grows a lot in dark rooms (Room 3, a dark bar in the Unity HDRP test scene: 2 to 4.5 times as many strongly
  flickering pixels in the final image).
- **How to clamp**: for diffuse and specular separately, scale down pixels whose luminance (0.2126, 0.7152, 0.0722)
  exceeds the limit to the limit, keeping the color.
  **Set the limit by the brightness as seen through the frame's screen exposure**: limit = displayClamp ÷ the screen
  exposure multiplier (converted to the units of the input light).
  The Unity HDRP integration (`Assets/NRLive/HDRP/`, `OpenRRIndirectPass.exposureRelativeClamp`, on by default) reads
  HDRP's exposure texture inside Pack and clamps at displayClamp **300** (in HDRP screen units). Nothing is read back to
  the CPU.
- **Do not clamp at a fixed value**: in bright rooms it also cuts ordinary samples and the indirect light disappears.
  The first clamp in the HDRP integration (20 at the trace exposure of EV 6.5, about 2,200 nits) made the visible
  diffuse indirect light 0.60 to 0.63 times the reference in the sunlit room and the skylight room, and specular 0.49
  to 0.51 times. With the exposure-relative 300 it is 0.99 to 1.00 times (the same as no clamp). The reference of this
  test is the average of the same input without a clamp.
- Limit: in dark rooms much of the indirect light is carried by rare bright paths, so any clamp makes it darker (Room 3
  visible diffuse: 0.42 to 0.66 times the reference at 300, 0.76 to 0.80 times without a clamp).
  Raising the value makes it brighter but flickers (at 1000: 0.67 to 0.75 times, 2.8 times as many flickering pixels at
  the entrance). Tuning the clamp does not fix this (chapter 10).
- With auto exposure there is a feedback loop: "clamp → darker → exposure goes up → more clamping". In what we
  measured, it was about ±10% of the exposure.

### 2-5. Depth input D0@33.2

Part of the model's definition. Shader pass P3 builds it, so the engine only has to pass z and coverage correctly.
- Network depth channel = 0 for sky (coverage ≤ 0.5 and z ≥ 1000), otherwise min(z ÷ mean z, 33.2)
- Mean z = the mean of z over the object pixels (coverage > 0.5) of the frame (P0)
- If sky is not set to 0, it sticks to the cap 33.2 and quality drops (in the U4 selection, GI 0.00869 → 0.00939)
- À-trous edge stopping, history validity and masks use the real z

### 2-6. Motion vectors, and how to drop the history

- Motion = the place of this surface point in the previous frame minus its place now, in pixels of the 640×360 planes, y
  down. For static objects: take the point's position from the depth, project it with the previous frame's camera
  matrices, and subtract the pixel's own position. (Unity: `Pack` in `OpenRRHdrp.compute`.)
- For moving objects, include the object's own motion. If you convert the engine's motion vectors, check their direction
  and unit: HDRP, for example, stores "now minus previous". Measured in the Unity package on a moving box and a skinned
  box: at most 0.0015 pixels away from the exact motion (7-4).
- RAVEN RR tests the history by itself. It reads the previous frame at (x + dx, y + dy) with bilinear interpolation. It
  drops the history of the pixel if one of the pixels used there (up to 4) is off-screen or has no object, if the depth
  differs by 10% or more, or if the dot product of the normals is 0.85 or less. You do not have to mark newly visible
  surfaces.

**When there is no usable history (a camera cut, a teleport, a new scene), do not send motion 0.** Motion 0 says "this
surface was at the same pixel in the last frame", so RAVEN RR takes over the old light wherever depth and normal happen to
agree. In 4 test cuts without a reset, 0 to 3.8% of the pixels kept old light, and the first frame differed by at most
0.6% from a clean start. Do this instead:

- **The whole frame: set the value 32 in `flags`, "drop the history in this frame"** (new in 0.1.1, chapter 4). Then
  `p3_assemble` treats every pixel as having no history, and the stabilization pass starts again. The frame comes out as
  the first frame after a start, bit for bit (checked with the D3D12 runner on WARP, fp16 and fp32), and nothing waits for
  the GPU. Set it in that one frame only.
- Or set the whole state to 0, as before the first frame (chapter 3). This fits a loading screen, not running play.
- Single pixels, for example a surface that was behind the previous camera: write a motion that points far outside the
  frame, such as dx = 1e6 (a finite number). Its history is then off-screen and is dropped. Checked with the D3D12
  runner on WARP: with dx = 1e6 on a whole frame after a cut, the output was bit-identical to a start from the zero
  state (fp16 and fp32).

---

## 3. Output

- **O_abs**: the frame's light, with the same meaning and unit as the input (demodulated radiance, absolute, diffuse 3 +
  specular 3, fp32 planar), **at 640×360**. It is in planes 0 to 5 of the "next" state region.
  - The Unity plugin copies O_abs (6 × W × H) and the statistics (s, mean depth, ...) to the `exp` buffer at the end of
    the frame.
- **Pixels without geometry (sky) hold values that are not 0.** In the published test scene they reach 0.4 times the
  exposure s; the formula allows up to 19 times. Never show them: mask them with the coverage (3-1).
- On the first frame the state must be 0 (the same as the first frame of the reference). On a camera cut, use `flags` 32
  or set the state to 0 (2-6). `NRRR_Reset` sets the whole arena to 0, but it waits for the GPU and uploads 61MB, so do
  not call it during play.
- **Display stabilization pass (optional, 2026-12-10)**: adding `p8_stab` produces **S** (same units, diffuse 3 +
  specular 3), which is O_abs blended into one more history. S is in planes 0 to 5 of the stabilization history's "next"
  region (u19 `stabNext`). Show S on screen instead of O_abs. S is not fed back into the RAVEN RR state (display only).
  - It cuts frame-to-frame jitter in static scenes by about 60%. The difference to the reference grows by 0.6 to 3%. Both
    were measured at three still viewpoints of our demo room, for this pass only.
  - When you set the state to 0, leave the value 16 out of `flags` for that frame (S restarts from O_abs). With `flags` 32
    this happens by itself.
  - The stand-alone runners run it with `--stab`. **The Unity plugin does not run it**: `nrrr_unity.cpp` never dispatches
    `p8_stab`, so the values 8 and 16 in its `flags` give no S and no message. With the plugin, take O_abs from `exp` and
    stabilize it yourself, or use the package's `Stab`.
  - **The Unity HDRP package does not use `p8_stab` either.** It has its own stabilizer, "Stab v3" (`Stab` in
    `OpenRRHdrp.compute`, on by default), so the numbers above do not describe its picture. In pixels that move on
    the screen (by more than 0.25 pixel per frame), it is `p8_stab` plus a limit of 5% per frame on changes of the
    specular light. In pixels that stand still, it holds the picture much harder: it averages up to 512 frames instead
    of 16, does not clamp to the 5×5 range, and lets a pixel change by at most 2% per frame, until its own change test
    or a light event (a "kick", 7-3) releases it. The picture is steadier, and changes that are not recognized arrive
    late (7-3). Against a reference it was checked only at one still view (the error did not change: 6.73 against 6.76
    without it).

### 3-1. From the output to the picture

Every frame, the engine does this:

1. Take O_abs (or S) at 640×360. Ignore pixels with coverage 0.
2. **Enlarge it to the resolution at which the engine lights its surfaces, guided by depth and normal.** With plain
   bilinear enlargement, light runs across the edges of objects.
3. **Multiply the surface colors back**, computed for the output pixel at full resolution with the formulas of 2-2, and
   convert the unit of the light to that of the frame buffer.
4. Add the result to the engine's direct light and glow, in linear color, before transparent objects and tone mapping.
   Pixels without geometry keep what the engine has drawn (sky).
5. Run TAA or the upscaler (FSR, XeSS, DLSS) on the finished picture as usual.

```
for each pixel p of the picture:
    if p has no geometry: continue                           # sky: keep the engine's color
    P, N, z = view-space position, normal and depth of p     # from the full-resolution G-buffer
    sum = 0;  weights = 0;  best = 0;  g_best = -1           # -1, not 0: g can be 0 for all 4 pixels
    for each of the 4 pixels q of the 640 x 360 grid around p:     # clamped to the grid, see below
        if coverage(q) < 0.5: continue                       # never take light from a pixel without geometry
        d = |dot(N_q, P - P_q)| / (0.01 * z + 0.002)         # distance of p from the plane of q, relative to the depth
        g = exp(-d * d) * max(dot(N, N_q), 0)^8              # 1 on the same flat surface, near 0 across an edge
        w = bilinear(p, q) * g
        sum += w * light(q);  weights += w
        if g > g_best: g_best = g;  best = light(q)
    L = sum / weights  if weights > 0.0001  else best        # best: a thin object that no q fits well
    picture(p) += unit * (A_d(p) * L.diffuse + E_spec(p) * L.specular)
```

- light(q) = planes 0 to 5 of O_abs or S. N_q and coverage(q) are what you passed in planes 11 to 13 and 15. If none of
  the 4 pixels has geometry, L stays 0.
- bilinear(p, q): the usual bilinear weight. The position of p on the grid is (u × 640 − ox, v × 360 − oy). (u, v) is the
  center of p in the picture from 0 to 1, v from the top. (ox, oy) is the place of the sample inside a grid pixel (2-3):
  (0.5, 0.5) for the center, (0.25, 0.75) in the Unity example.
- **At the border of the picture** this position lies partly outside the grid. Clamp the column of q to 0 to 639 and its
  row to 0 to 359. Otherwise the element at column −1 of a plane is the last pixel of the row above.
- P_q = the view-space position of the point that q describes. It is not one of the planes; compute it from plane 14 (z)
  and the place of the sample. For q in column x and row y (`shift` x and y: chapter 4, else 0):
  P_q = z × ((2 (x + ox) / 640 − 1) × tanx + shift x, (1 − 2 (y + oy) / 360) × tany + shift y, −1)
- 0.01, 0.002 (in meters) and the power 8 are the values of our Unity composite.
- What the enlargement itself costs is small: a noise-free reference, reduced to 640×360 and enlarged this way to
  1280×720, had an error of 0.0009 (relative MSE of the picture, 1 room).
- **Order with TAA and upscalers**: RAVEN RR's input has no jitter; only the picture has. In the code above, p comes from
  the jittered G-buffer of the picture and q from the unjittered 640×360 one. The enlarged light then follows the jittered
  edges, and TAA or the upscaler smooths them together with the rest. Our Unity demo works this way with TAA and FSR 1
  (1280×720 → 1920×1080).
- **Check the sum** before you judge the quality: average many frames of (diffuse input × A_d + specular input × E_spec +
  direct light + glow). It must match the converged picture of your own path tracer. This finds light that is counted
  twice, a missing sky or a wrong color, which all look plausible by eye. (A recommendation; we have not done it for
  another engine yet.)

---

## 4. One frame (pass order)

All passes are compute shaders. **Insert a (global) UAV barrier after every dispatch.**

| # | Entry point | Dispatch | What it does |
|---|---|---|---|
| 1 | `p0_partial` | ceil(W × H / 256) | Partial sums of the exposure s (mean luminance of the 1spp diffuse over object pixels, at least 1e-4) and of the mean depth |
| 2 | `p0_final` | 1 | Reduces the partial sums and writes them to stat |
| 3 to 7 | `p2_atrous`, built 5 times (`p2_atrous_s0` to `s4`) | ceil(W/32) × ceil(H / (8·2^i)) · 2^i | À-trous, 5 passes (steps 1, 2, 4, 8, 16; diffuse + specular 6ch in one pass). The first pass also builds the depth gradient (P1). The result F goes to lightB |
| 8 | `p3_assemble` | ceil(W/32) × ceil(H/4) | Warp, validity v, history H, network input x_in (NHWC 24ch fp16), FSp and the slow mean, next state (except O and n) |
| 9 | Network | 20 dispatches in the matrix-unit version, 21 in the plain version (Vulkan and D3D12) | stem1_b8_d4_h16 (24 → 8ch, 4.15 GMAC). Output raw (NHWC 8ch fp32). Section 4-1 |
| 10 | `p7_blend` | ceil(W/32) × ceil(H/4) | esc distance dh (5×5 box), C, blend weight α, the rule, O, next O_abs and n |
| 11 | `p8_stab` (optional) | ceil(W/32) × ceil(H/4) | Display stabilization pass (S1m): warps the previous S, clamps it to the 5×5 mean of O_abs ± 1 × standard deviation, and blends. Blend weight = max(1/N, 1/16, a term from α, a term from screen motion). S = O_abs where v = 0 |

- `p6_box` is used only for verification (`flags` 2). In production, `p7_blend` computes dh.
- **Building the modules**: one module per entry point. `p2_atrous` is built 5 times with `-DP2_STEP=0` to `4`. The fp16
  variant ("prod") needs `-DLT16=1 -DNH16=1`, the all-fp32 variant ("x32") `-DXIN_F32=1`. Without these defines the
  buffers have other element sizes than in chapter 5.
- Constants (16 32-bit values, `Params`): W, H, step (not read: the step is compiled in), flags, tanx, tany, k (exposure
  jitter, 1), c (0.7), floor (0.03), lo0 and lo1 (FSp thresholds 0.010292 and 0.011625), escTau (0.05), alphaMin (1/64),
  depthCap (33.2), zMiss (1000), shift
- `shift` (new in 0.1.1; before, an unused 0): the center of an off-center projection, as two fp16 numbers, x in the lower
  half and y in the upper half. The view ray of a pixel is (a × tanx + shift x, b × tany + shift y, −1), with a from −1
  (left) to 1 (right) and b from −1 (bottom) to 1 (top). 0 = centered. `PackShift` in `pass_host.h` packs it.
- `flags` is a sum of these values:

| Value | Meaning |
|---|---|
| 2 | Checks only: run `p6_box`, write C, the network's α, the rule's gate and N to outp |
| 4 | Write O (divided by s), α and v to outp (planes 0 to 8) |
| 8 | The stabilization pass runs. `p7_blend` leaves α in the FSp slot of work, and `p8_stab` reads it there (FSp has already been read by that pixel's rule, so nothing breaks) |
| 16 | The stabilization history is valid: from the frame after a reset |
| 32 | Drop the history in this frame (new in 0.1.1): `p3_assemble` treats every pixel as having no history (v = 0), and the stabilization pass starts again (2-6) |

- In production, flags is 0; with the stabilization pass it is 8 in the first frame and 8 + 16 after that. On a camera cut
  add 32 (the 16 may stay set). The Unity plugin does not run the stabilization pass (chapter 3). The Unity HDRP package
  uses 4, because its own stabilizer reads α and v from outp.
- The stabilization constants (`STAB_GAMMA` 1, `STAB_WMIN` 1/16, `STAB_ALO` and `STAB_AHI` 0.2 and 0.6, `STAB_MVLO` and
  `STAB_MVHI` 0.25 and 2 pixels) are macros in `passes.slang` (you can change them at compile time).

### 4-1. The network step

The network reads `xin` (24 numbers per pixel) and writes `raw` (8 numbers per pixel), both at 640×360. You can use our
kernels (`nn_conv.slang` plain, `nn_conv_cm.slang` matrix units; the host classes `PlainNetDx` in `d3d12_host.h`,
`PlainNet` and `CmNet` in `pass_run.cpp`) or write your own from this section. An independent CPU version written from
this section alone reproduced `raw` of the published test scene with a relative L1 error of 2e-6 (fp32, 2027-01-01).

**Layout**: NHWC. Value c of pixel (x, y) is element (y × W + x) × C + c, y from top to bottom. `xin` is fp16 (fp32 in
x32), `raw` is always fp32. In fp16 tensors our kernels move two values in one 32-bit word: channel 2k in the lower half,
channel 2k + 1 in the upper half.

**Input** (F = the filter's result, H = the warped history, both divided by s; "1spp" also divided by s):

| Channel | Content |
|---|---|
| 0 to 5 | log(1 + F): diffuse RGB, specular RGB |
| 6 to 8 | Normal (view space) |
| 9 | Roughness |
| 10 | Depth D0@33.2 (2-5) |
| 11 | Luminance of the albedo |
| 12 | N·V (0 without geometry) |
| 13, 14 | log(1 + luminance of the 1spp light): diffuse, specular |
| 15 to 20 | v × log(1 + H) + (1 − v) × log(1 + F): diffuse RGB, specular RGB |
| 21 | v: 1 if the history is usable, else 0 |
| 22, 23 | v × log(1 + N) / log(65) and v × log(1 + n) / log(65), at most 1. N = earlier frames in the history (0 in its first frame), n = its effective length (it drops when much of the new frame is taken) |

**Output**: channels 0 to 5 = residual r (diffuse RGB, specular RGB), 6 and 7 = blend value q (diffuse, specular).
`p7_blend` makes the picture from them:

```
D = 3 * tanh(r / 3) for r >= 0,  8 * tanh(r / 8) for r < 0
C = clamp((1 + F) * exp(D) - 1, 0, 1000)                      # this frame's estimate
a = v * (1/64 + 63/64 * sigmoid(q)) + (1 - v)                 # share of the new frame
if v = 1 and FSp < lo and dh < 0.05:  a = min(a, max(0.7 / Nfs, 0.03))     # the rule: no change seen
O = (1 - a) * H + a * C;   O_abs = O * s
```

Nfs = N + 1 (this frame counts too). FSp and dh come from `p3_assemble` and `p7_blend`, lo is a constant (chapter 4).

**Layers** (`nn_net.h`), in this order, each reading the result of an earlier one. "up(X) + Y": enlarge X to the size of
Y, then put the channels of X first and those of Y behind them.

| # | Name | Reads | Channels | Writes | Size of the result |
|---|---|---|---|---|---|
| 0 | inc.convs.0 | xin | 24 → 8 | A0 | 640×360 |
| 1 | down.0.0 | A0 | 8 → 16 | B1 | 320×180 |
| 2, 3 | down.0.2.convs.0, .1 | B1, B2 | 16 → 16 | B2, S1 | 320×180 |
| 4 | down.1.0 | S1 | 16 → 32 | C1 | 160×90 |
| 5, 6 | down.1.2.convs.0, .1 | C1, C2 | 32 → 32 | C2, S2 | 160×90 |
| 7 | down.2.0 | S2 | 32 → 64 | D1 | 80×45 |
| 8, 9 | down.2.2.convs.0, .1 | D1, D2 | 64 → 64 | D2, S3 | 80×45 |
| 10 | down.3.0 | S3 | 64 → 128 | E1 | 40×23 |
| 11, 12 | down.3.2.convs.0, .1 | E1, E2 | 128 → 128 | E2, E3 | 40×23 |
| 13 | up.0.convs.0 | up(E3) + S3 | 128 + 64 → 64 | U1 | 80×45 |
| 14 | up.0.convs.1 | U1 | 64 → 64 | U2 | 80×45 |
| 15 | up.1.convs.0 | up(U2) + S2 | 64 + 32 → 32 | V1 | 160×90 |
| 16 | up.1.convs.1 | V1 | 32 → 32 | V2 | 160×90 |
| 17 | up.2.convs.0 | up(V2) + S1 | 32 + 16 → 16 | W1 | 320×180 |
| 18 | up.2.convs.1 | W1 | 16 → 16 | W2 | 320×180 |
| 19 | up.3.convs.0 | up(W2) + A0 | 16 + 8 → 16 | Z | 640×360 |
| 20 | head | Z | 16 → 8 | raw | 640×360 |

- Layers 0 to 19: 3×3 convolution, 1 pixel of zero padding, bias, then LeakyReLU with slope 0.1. Layers 1, 4, 7 and 10
  have stride 2. Layer 20: 1×1 convolution and bias, no activation. Accumulate in fp32.
- Enlarging is bilinear with half-pixel centers, clamped at the edges (PyTorch: `interpolate(size=..., mode="bilinear",
  align_corners=False)`).
- The matrix-unit version computes layers 19 and 20 in one dispatch, hence 20 instead of 21.

**Weight files.** `weights.txt` has one line per tensor: name, dimensions, byte offset in `weights_fp32.bin`, byte
offset in `weights_fp16.bin`. There are 42 tensors (weight and bias of 21 layers), 689,424 numbers, little endian, no
header. `weights_fp16.bin` is `weights_fp32.bin` rounded to fp16; none of our programs reads it.

**The order in the files is not the order the kernels want.** The files keep PyTorch's order. Our hosts rearrange the
numbers when they load them. (co, ci = output and input channel, tap = ky × 3 + kx, taps = 9; for layer 20 tap = 0, taps
= 1.)

| | Order | Index inside the layer's weight |
|---|---|---|
| The files | [co][ci][ky][kx] | (co × cin + ci) × taps + tap |
| Plain kernel, fp32 | [group of 8 inputs][co][tap][8], the bias behind it | ((⌊ci / 8⌋ × cout + co) × taps + tap) × 8 + ci mod 8 |
| Matrix-unit kernel, fp16 | [group of KC inputs][tap][KC][co], all biases in a second fp32 buffer | ((⌊ci / KC⌋ × taps + tap) × KC + ci mod KC) × cout + co |

- KC is 8 in layers 0, 1 and 19, and 16 in the others. In the 16x16x16-only mode it is 16 everywhere, and missing
  channels are filled with zeros.
- Every layer starts at a multiple of 16 bytes. `wofs` and `bofs` say where its weights and its bias start, counted in
  numbers, not in bytes.
- **Do not upload `weights_fp32.bin` as it is.** It has exactly the size of the plain kernel's buffer (2,757,696 bytes),
  so nothing fails, but the picture is wrong (relative error of `raw` 1.4 in our test).
- SHA-256: `weights_fp32.bin` c25d1bfe9123d44cbff5432877f25a5185a94a02439f6790f71f1e8f2bdd122c, `weights_fp16.bin`
  5cb23a7215e42226ac545dd9733fc2966c36e6693ad1f372ba6320f51fbf7ecc.

**Dispatch of a layer** (our kernels): ceil(width / TW) × ceil(height / TH) × (cout / COUTG) groups, width and height of
the result. TW, TH and COUTG are the tile that one group computes. They are compiled in, and **the two kernels use
different tiles**:

- **Plain kernel**: `DefaultTile` in `nn_net.h`. The files are `nn_<layer>_f16` and `nn_<layer>_f32`. `build_spv.py`
  writes the defines of every layer to `nn_manifest_*.txt`, and the hosts compare them with their own table.
- **Matrix-unit kernel**: `TunedTiles` in `pass_run.cpp`. If you take the group counts from `DefaultTile` instead, 14 of
  the 20 dispatches leave part of their result unwritten, without an error. `build_spv.py --cm` (new in 0.1.1) writes the
  files to `_build/spv/cm/`. The name of a file holds the layer and the tile, under the names of the defines:

  ```
  cm3_c<CIN>_l<C1>_o<COUT>_s<STRIDE>_k<KS>_a<ACT>_f<OUTF32>_tw<TW>_th<TH>_wm<WM>_g<COUTG>_kc<KC>_nn<NN>_h<FUSEHEAD>_db<DBUF>_cl.spv
  ```

  The entry point is `main`. All defines are in `key_defs` of `cm_k16_build.py`. For the 16x16x16-only mode the name has
  `_p<CINP>`, `_cg<CG>` and `_hn<HN>` before `_cl`, where a layer is padded. `_dbg_cl` marks builds that check every
  access. Layers of the same shape share a file. The dispatch that computes layers 19 and 20 together (`FUSEHEAD` 1)
  counts its groups with the 16 channels of layer 19.

The constants (48 bytes) are: width and height of the input (and of Y), of the result, of X; wofs, bofs; width and height
of X divided by those of Y; 2 values that only the matrix-unit kernel uses (weights and bias of layer 20).

| Binding | Input, or Y | X (to enlarge) | Weights | Result | Biases |
|---|---|---|---|---|---|
| Vulkan, plain | 0 | 1 | 2 | 3 | with the weights |
| Vulkan, matrix units | 0 | 1 | 2 | 3 | 4 |
| D3D12, plain (constants b0) | u1 | u2 | t2 (SRV) | u0 | with the weights |

Layers without an X still need a valid buffer there; we bind one of 256 bytes. To test your own kernels, use `x_in` and
`raw` of `stage_f02` in the reference data (chapter 9).

### 4-2. Time is counted in frames, not in seconds

No pass knows how long a frame takes. These numbers are per frame:

| Where | Number | What it does |
|---|---|---|
| `p7_blend` | max(0.7 / Nfs, 0.03) (c, floor) | The largest share of the new frame where no change was seen. Nfs = frames of the history, this one included (N + 1) |
| `p7_blend` | 1/64 (alphaMin) | The smallest share that the network can choose |
| `p3_assemble` | 0.5 and max(1 / Nfs, 0.1) | The fast and the slow average whose difference (FSp) shows a change |
| `p3_assemble` | 64 | Longest history that the network can tell apart |
| `p8_stab` | 1/16 (`STAB_WMIN`) | The smallest share of the new frame in S |
| Unity package, still pixels | 1/512, 2% per frame | The same for its own stabilizer (chapter 3) |

- Where a change is **not** recognized, the picture follows by 3% per frame: half of the change after 23 frames, 90% after
  76 frames. That is **1.3 s at 60 fps and 2.5 s at 30 fps**. `p8_stab` needs 36 frames for 90%: 0.6 s at 60 fps, 1.2 s at
  30 fps. (Calculated from the constants.)
- Where a change is recognized, the new light takes over within a few frames (M5: 4 frames after a light goes on, 7 after
  it goes off). These are frames too.
- So at half the frame rate every delay lasts twice as long. This version has no input for the frame time, and low frame
  rates were not tested separately.
- At low frame rates the history test also fails more often. It compares depths without subtracting the camera's own
  movement, so every surface closer than 10 times the distance that the camera moves forward in one frame starts again in
  every frame. Calculated for 7 rooms: walking (1.5 m/s) 0% of the pixels at 60 and at 30 fps; running (6 m/s) 0.2% at
  60 fps and 16% at 30 fps; 65 km/h at 60 fps 36%.

---

## 5. Buffers and memory (62MB arena + ping-pong)

The passes use 20 storage buffers, numbers 0 to 19 (Vulkan: set 0, binding n; D3D12: register un). 14 of them are **views
into one arena** (step 4-3).

| # | Name | Elements ("prod") | Size | Memory |
|---|---|---|---|---|
| 0 | inp | fp32 | 18 planes | The engine's own buffer |
| 1 | stat | fp32 | 3,608 numbers | Arena |
| 2 | guide | fp32 | 2 planes | Arena, inside xin |
| 3, 4 | lightA, lightB | **fp16** | 6 planes each | Arena (lightA inside xin) |
| 5, 6 | stPrev, stNext | fp32 | 16 planes each | Arena, state regions |
| 7 | xin | **fp16** | 24 channels, NHWC | Arena |
| 8 | work | fp32 | 3 planes | Arena |
| 9 | raw | fp32 | 8 channels, NHWC | Arena, inside the previous state region |
| 10 | outp | fp32 | 20 planes | Own memory. Written only with `flags` 2 or 4 |
| 11, 12 | dh, dbg | fp32, uint | 2 planes, 64 numbers | Own memory. Checks only |
| 13, 14 | stPrevS, stNextS | fp32 | 4 planes each | Arena, state regions |
| 15 | hv | fp32 | 7 planes | Arena |
| 16, 17 | stPrevH, stNextH | **fp16** | 4 planes each | Arena, state regions |
| 18, 19 | stabPrev, stabNext | fp32 | 7 planes each | Own memory (2026-12-10). Only for `p8_stab`; otherwise bind a 256-byte placeholder |

One plane is W × H numbers. In the all-fp32 variant ("x32") every element is fp32. With `flags` 0, 8, 16 and 32 no shader
touches outp, dh and dbg, so a small placeholder is enough there (read in the code; our hosts allocate outp and dh at full
size).

| Part | Size (640×360) | Contents |
|---|---|---|
| State region × 2 (ping-pong) | 19.34MB × 2 | Light state, 16 planes (O 6, ef 2, es 2, es_rgb 6; fp32), counts and depth, 4 planes (n, N, z, Nfs; fp32), normal and geo, 4 planes (fp16) |
| xin | 10.55MB | Network input (NHWC 24ch fp16). guide and lightA (not used after P2) and the network tensors from layer 2 on share this space |
| lightB | 2.64MB | À-trous result F (fp16) |
| hv | 6.15MB | History H (6) and v (fp32) |
| work | 2.64MB | n_w, FSp (2) |
| stat | 0.014MB | s, mean depth, P0 partial sums, previous s |
| Weights | 1.32MB (Vulkan cm, fp16) / 2.63MB (D3D12 plain version, fp32) | |
| **Total** | **61.98MB / 63.29MB** | Target 64MB (NRD: 24 to 26MB) |
| Stabilization history × 2 (ping-pong, optional) | 6.15MB × 2 = 12.30MB | S (6) and N, 7 planes (fp32). Only when used. The total becomes 74.28MB / 75.59MB |

- The all-fp32 variant on D3D12 needs about 80MB (calculated).
- **Ping-pong**: the "previous" and "next" regions swap with the frame parity. There is no copy. Once `p3_assemble` has
  read the "previous" region, it is free, so the network output raw and the first tensor go there (used until
  `p7_blend`).
- **Aliasing**: buffers whose lifetimes do not overlap share the same memory (guide, lightA and the network tensors →
  inside xin).
- Align the start of every view to 256 bytes (D3D12 root descriptors only need 4-byte alignment, but we also align to
  the element size).
- The engine input (18 × W × H × 4 = 15.82MB) is read directly from the engine's buffer (no copy).

---

## 6. fp16 and fp32 boundaries, rounding direction

| Data | Precision | Why |
|---|---|---|
| Engine input, statistics, depth gradient, FSp | fp32 | |
| À-trous light (lightA, lightB, F) | fp16 (step 4-3) | Rebuilt every frame, so errors do not accumulate. 0.698 → 0.691ms |
| State normal and geo | fp16 (step 4-3) | Rewritten every frame. Engine G-buffers are fp16 too |
| **State light (O, ef, es, es_rgb) and counts (n, N, Nfs, z)** | **fp32** | **The slow mean stalls in fp16** (when 1/Nfs is small, the increment is smaller than the fp16 step). In fp16 the error grew 12 times over 64 frames (step 4-3, rejected) |
| Network input x_in and tensors | fp16 (fp32 accumulation) | |
| Network output raw | fp32 | |

- **Convert fp32 → fp16 with `half(x)` (round to nearest even). Do not use `f32tof16`: it truncates, even on the
  5070.**
- D3D12 WARP (software implementation) truncates fp32 → fp16. The À-trous light becomes 0.2 to 0.3% darker, and the
  error of the fp16 version grows 10 times (step 4-4). When you verify on WARP, judge with the fp32 version.

### 6-1. Runner safeguards (2026-12-11)

**Why they are needed**: the runner divides the 1spp light by the frame's exposure s (the mean luminance of the 1spp
**diffuse** over object pixels) and keeps the À-trous light in fp16.
A single specular sample, or a diffuse sample with a strongly skewed color, can become arbitrarily large after
dividing by s. Above the fp16 maximum of 65,504 it becomes infinity. The network turns that into NaN over a wide area,
and the NaN stays in the recurrent state (a warp weight of 0 does not help: NaN × 0 = NaN). In Unity HDRP with
unclamped 1spp, about once every 10,000 frames a black rectangle covering about half the screen appeared and stayed
until reset. Injecting one broken sample into the old shader does the same thing (below).

**What they do** ("Guards" in `passes.slang`; all variants: prod, x32, dbg, dbg16, on both Vulkan and D3D12)

| Where | Guard |
|---|---|
| Where the engine's 1spp is read (P0 exposure, the first À-trous pass, P3) | Non-finite → 0, absolute value capped at 1e30 (`IN_MAX`) |
| P0 coverage and depth | Non-finite → 0 |
| Light divided by s (the À-trous input and all 5 outputs), network input x_in | Non-finite → 0, absolute value capped at 60,000 (`F16_SAFE`; the fp32 versions use the same value so that prod and x32 give the same answer) |
| History O, n, N, Nfs read by P3 | If any of them is non-finite, the pixel's history is dropped (v = 0; the same as a newly disoccluded pixel) |
| History ef, es, es_rgb, and FSp, read by P3 | Non-finite → 0 |
| Network output | Non-finite residual → 0 (this frame's estimate C = the filter's F); non-finite blend value q → 20 (the pixel takes C) |
| State written (O, ef, es, es_rgb, n, H) | Non-finite → 0 (in fp16 buffers, absolute value capped at 60,000) |
| The own history of the stabilization pass `p8_stab` | Non-finite pixels are dropped (S restarts from O_abs) |

- Finiteness is tested on the bits of the value (all exponent bits set → not finite). `isnan` and `isinf` are not used:
  on Vulkan without `SignedZeroInfNanPreserve`, the driver may assume "no NaN and no infinity" and remove the test.
- The engine does not have to do anything. But the guards only keep things from breaking. An overly bright sample still
  brightens its surroundings even when capped at 60,000 (in the 1e7 example below, about 1,000 pixels change by 10% or
  more at frame 8). Clamping while packing the input (2-4) is still recommended.
- Non-finite G-buffer planes (normal, z, motion, ...) are also kept out of the state by the guards on x_in and on the
  network output. But such input is not expected (chapter 2).

**What was checked**
- Normal input: all 10 closed-loop configurations passed (WARP and lavapipe x32 and prod; 5070 Vulkan dbg16 (validation
  layer) and prod; D3D12 dbg16 (debug layer), x32, prod and root UAV).
  Validation and debug layer errors: 0. Out-of-bounds accesses: 0.
  - Bit-identical to the old shader: WARP x32 (8 scenes × 64 frames).
  - On the 5070, before and after differ by rounding only (relative L1 of O from 5e-6 to 1.3e-4, starting from the first
    frame that uses history). Running the same shader twice is bit-identical, so the driver computes the guarded code in
    a slightly different order (unverified: the places where floating-point operations are fused into fma change). The
    worst relative L1 against the reference is about the same as before (Vulkan agrees to 4 digits in 7 of 8 scenes,
    D3D12 within ±6%. Even Vulkan's most different scene, 63042, goes 4.7e-4 → 5.5e-4, 1/9 of the 5e-3 criterion).
- One broken sample (scene 10048, frame 8, pixel (320, 180)), 5070, D3D12 and Vulkan prod:

| Injected | Old shader | Shader with guards |
|---|---|---|
| Specular = 1e7 × s (1e7 after dividing by s) | From frame 8, 126,464 pixels (about half the screen) become non-finite; by frame 64 it spreads to 157,323 pixels | 0 non-finite pixels. At frame 8, 995 pixels change by 10% or more; relative L1 against the unbroken run is 7.9e-4, falling to 4.4e-4 at frame 64 |
| Diffuse = NaN | From frame 8 the whole screen (about 220,000 pixels) is non-finite, and stays so | Bit-identical to the unbroken run |

- Speed (5070, scene 10048, median of 40 × 25 runs, before and after alternated twice): Vulkan 0.6894 and 0.6909ms
  (before: 0.6891 and 0.6906), D3D12 1.4157 and 1.4170ms (before: 1.4151 and 1.4163). The difference is under 0.001ms.
- Unity (D3D12, with the debug layer)
  - Plugin-only closed loop (`NRLive.PluginLoop`, 8 scenes): all passed, 0 non-finite values, 0 debug layer errors. The
    worst relative L1 is the same value as the offline D3D12 prod (it loads the new DXIL).
  - Back of HDRP Room 3, unclamped 1spp (the condition that produced the black rectangle): the old shader broke all 3
    times (twice on its own, 9 frames after a reset; once from 1 injected sample. Up to 160,000 pixels non-finite and up
    to 220,000 pixels pure black in the final image). The shader with guards had 0 non-finite pixels and 0 pure black
    pixels all 3 times (120 warm-up frames + 331 frames, even with one specular sample of 1e6 in trace units injected).
    Swapping the before/after order gives the same result.

---

## 7. Integration per API

### 7-1. D3D12: root descriptors (the engine's descriptor heaps are left alone)

- **Root signature** (passes): [0] 16 32-bit constants (`Params`), [1 to 20] **root UAVs** (u0 to u19). 16 + 20 × 2 =
  56 DWORDs (limit 64). The prebuilt Unity plugin has the same 20 UAVs.
- Network kernels: [0] constants (`NetParams`), [1] root SRV (weights, t2), [2 to 4] 3 root UAVs (u0 result, u1 input, u2
  tensor to enlarge; section 4-1)
- **No descriptor heaps are used**, so `SetDescriptorHeaps` is not called. The heaps that the engine bound stay bound.
  - Unity does not rebind its own descriptor heaps after a plugin event (even with
    `kUnityD3D12EventConfigFlag_ModifiesCommandBuffersState`). With descriptor tables, the next Unity draw raised D3D12
    debug layer error 708 (step 4-5). With root descriptors: 0.
  - The time difference is +0.005ms (descriptor tables 1.412 and 1.413ms, root descriptors 1.417 and 1.418ms). The
    standalone closed loop matches in every value.
- **Warning: fp16 buffers as root UAVs need a test at start-up.** In the fp16 variant five buffers are
  `RWStructuredBuffer<half>`, with elements of 2 bytes: lightA, lightB, xin, stPrevH and stNextH (u3, u4, u7, u16, u17). A
  root descriptor carries neither a size nor an element type. A driver that handles 2-byte root UAVs wrongly gives **a
  wrong picture without an error message**. So do one of these:
  - Run a self-test when the program starts, and use the all-fp32 variant ("x32") if it fails. Ours is
    `selftest16.slang` with `SelfTest16` in `d3d12_host.h`: three small kernels write, modify and read 65,536 fp16 numbers
    that are exact in fp16, and the CPU compares every result bit for bit. The Unity plugin runs it in `NRRR_Init`, the
    runner with `--root-uav`. It took 7 to 67 ms on an RTX 5070. It uses a small buffer of its own and not the arena, so
    passing it is a good sign, not a proof. The real proof is the 64-frame closed loop (chapter 9).
  - Or bind the buffers as views in a descriptor heap. This is the better choice for an engine that manages its own heap;
    the runner does it when `--root-uav` is not given.
  - Or always use "x32". It needs more memory (chapter 5) and time: in a small HDRP scene on an RTX 5070 the GPU time of
    the whole Unity pass went from 2.34 to 2.69ms.
  - The network kernels are not affected: they read and write fp16 in pairs, as 32-bit words of raw buffers.
- **Do not use `GetDimensions` on root-descriptor buffers** (undefined; it returns 0 on the 5070). The bounds-checked
  build (DEBUGOOB) cannot be used with root descriptors, so run the bounds checks with the descriptor-table build (the
  standalone runner).
- Root descriptors carry no size, so check buffer sizes on the host (the implementation checks that each view's offset
  and size are aligned to the element size and to 4 bytes, and stops if not).
- **Barriers**: a global UAV barrier after every dispatch. Plus one at the start of the event (so that the passes read
  the input only after the engine has written it).
- **Resource states**: resources that RAVEN RR allocates itself (arena, weights) go COMMON → the needed state → back to
  COMMON inside the event. Outside the event they are always COMMON, so the engine can run the event at any time.
- Engine buffers (input, copy destination of the output) get their states through the engine's rules (Unity:
  `RequestResourceState`; the input as UAV, the copy destination as COPY_DEST).
- The input buffer needs `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`.

### 7-2. Vulkan

- Passes: one descriptor set (20 storage buffers, bindings 0 to 19; 18 and 19 are the stabilization history) + push
  constants (`Params`, 64 bytes). The network kernels have their own set of 4 or 5 buffers and 48 bytes of push constants
  (4-1).
- The matrix-unit version needs `VK_KHR_cooperative_matrix` (fp16 A and B, fp32 accumulation). The per-layer tiles were
  chosen on the 5070 (the default since 0.1.1; 4-1). The full requirement list is in the 2026-12-16 note.
- GPUs without `VK_KHR_cooperative_matrix` run the plain network (`--net plain`) (fp32 agreement checked on lavapipe).
  On Vulkan, layers 7–14 use the 16 × 8 PX 2 tile instead of D3D12's PX 1 tile (see the note at the top; the
  runner's grid and `build_spv.py` follow `DefaultTile(..., vulkan = true)`). 5070: network 0.98 ms (fp16).
- **An engine must switch these on when it creates its device**; they cannot be added later (from `pass_run.cpp`):

| Version | Device features and extensions |
|---|---|
| All | Vulkan 1.3 (our modules are SPIR-V 1.6) |
| fp16, plain or matrix units | `shaderFloat16`, `storageBuffer16BitAccess`, `uniformAndStorageBuffer16BitAccess`, `shaderInt16` |
| Matrix units, in addition | `VK_KHR_cooperative_matrix` with `cooperativeMatrix`; `vulkanMemoryModel` and `vulkanMemoryModelDeviceScope`; where 32 is not the only subgroup size of the GPU, `subgroupSizeControl` and `computeFullSubgroups`, and require 32 for these kernels |
| All-fp32, plain | nothing more |

- Limits that every version needs: 32,256 bytes of shared memory (`maxComputeSharedMemorySize`), 256 threads per group
  (`maxComputeWorkGroupInvocations`, and `maxComputeWorkGroupSize` in x), 20 storage buffers per stage
  (`maxPerStageDescriptorStorageBuffers`).
- Barriers: a compute → compute memory barrier after every dispatch.

### 7-3. Unity (as run in step 4-5, D3D12)

- `nrrr_unity_2.dll` (`nrrr_unity.cpp`; 0.1.0: `nrrr_unity.dll`). It records one frame into Unity's D3D12 command list (`IUnityGraphicsD3D12v8`).
  Switch on "Load on startup" in the import settings of the DLL, as the package does. `NRRR_Ready` returns 1 when the
  plugin is loaded and Unity runs on D3D12.
- C# side (example: `OpenRRIndirectPass.cs` in the package)
  - `NRRR_Version` returns 2 since 0.1.1 (0.1.0: 1). Check it first. Unity keeps a native plugin loaded, and an import
    cannot replace the file of a loaded one. So every new plugin gets a new file name (the number in it goes up); delete the
    old file by hand, with the Editor closed.
  - `NRRR_Init(dxil folder, weights folder, 640, 360, "prod", 1, inp, out, exp, number of stamps, log)`. The weights
    folder holds `weights.txt` and `weights_fp32.bin`. Every other size is refused (0.1.1).
  - `inp`, `out` and `exp` are native pointers (`GetNativeBufferPtr()`) of structured `GraphicsBuffer`s with elements of 4
    bytes: 18 planes, 20 planes, and 6 planes + 4 numbers (a plane = 640 × 360 numbers). `out` and `exp` may be null.
    `out` is written only with `flags` 4 (O divided by s, α, v) or 2. `exp` gets O_abs and 4 statistics (s, mean depth,
    ...) after every frame. In D3D12 the three resources need UAV access; Unity's structured buffers have it.
  - (2026-12-16) If the GPU has no native 16-bit shader ops, or the self-test of 7-1 fails, the plugin replaces "prod"
    with "x32" and logs it. It needs shader model 6.2.
  - Every frame: `CommandBuffer.IssuePluginEventAndData(NRRR_GetEventFunc(), NRRR_EventId(), op)`. `op` points to 32
    bytes: int 1 (= run one frame), int 0, int 0, uint `flags`, float tanx, float tany, float shift x, float shift y
    (`shift`: chapter 4, but here as two fp32 numbers). **The plugin reads them later, when Unity's render thread reaches
    the event.** So use unmanaged memory and do not change or free it before that. The package takes the next of 8,192
    places in a ring (`Marshal.AllocHGlobal`) for every event.
  - `flags` for the plugin: 0, or 4 if you need α and v in `out`; 32 on a camera cut. The values 8 and 16 have no use,
    because the plugin does not run `p8_stab` (chapter 3).
  - `NRRR_State` (0.1.1): 1 = running, 0 = not started, −1 = stopped by an error. After an error the plugin records no
    more frames, so ask every frame, and bring back the engine's own indirect light when it is not 1. `NRRR_GetError`
    gives the reason; `NRRR_Init` or `NRRR_Reset` start again.
  - `NRRR_Reset` (state to 0), `NRRR_Shutdown`
  - **Order when you stop or start again**: `NRRR_Init` (the second time), `NRRR_Reset` and `NRRR_Shutdown` free or
    overwrite memory that frames on their way to the GPU still use. They wait only for work that Unity has already handed
    to the GPU, not for frames that are still queued on Unity's render thread. So first stop sending events, then read
    back a few bytes of `exp` and wait for it (`AsyncGPUReadback.Request(exp, 4, 0).WaitForCompletion()`, then
    `AsyncGPUReadback.WaitAllRequests()`), and only then call the function. The package does this in `WaitGpu`. A GPU
    fault that crashed Unity in Play mode on 2026-12-10 probably came from a missing wait of this kind.
- In the package, `Pack` in `OpenRRHdrp.compute` builds the input on the GPU from its own G-buffer and the 1spp light of
  the tracer (no readback). The plugin itself does not depend on this tracer: it takes any buffer that follows chapter
  2.
- The tracer (DXR) requires D3D12 (Unity 6000.3 has no ray tracing on Windows Vulkan).
- Time in our test project (5070, median): RAVEN RR 1.42ms, trace 1.56ms, pack 0.068ms, display 0.031ms, total 3.21ms.
- Walkable demo (stage v0, 2026-12-10): `Assets/NRLive/Demo/`. The same pipeline runs every frame in Play mode. Motion
  vectors of moving objects are computed in Pack from each object's previous-frame transform (the same formula as the
  training data).
- HDRP game integration (2026-12-11): `Assets/NRLive/HDRP/` (HDRP custom pass `OpenRRIndirectPass`).
  The 1spp input is clamped relative to the screen exposure (2-4; on by default, displayClamp 300). Installing it in a
  game project, scene tracking and automatic light-change detection are in section 7-4.
  - Scene tracking (on by default) finds light changes by itself every frame and updates the tracer's light list. On
    large changes it releases the lock of the package's own stabilizer (Stab v3, chapter 3). This is called a "kick"
    (section 7-4). While the camera is still, Stab v3 holds changes down hard to suppress screen jitter (the static lock),
    so **it barely follows changes that are not kicked**
    (U4, switching the sun off: 72% at frame 1, 90% after 63 frames. Dimming to 25% over 48 frames: 16% of the change
    when the dimming ends, and still 29% too bright 48 frames later. With a kick, switching off and on reach 95 to 100%
    at frame 1, and 92% when the dimming ends (RAVEN RR itself: 94%)).
  - **On a camera cut or a teleport, call `OpenRRIndirectPass.ResetHistory()`.** Since 0.1.1 it drops the history of Open
    RR too, with `flags` 32 (2-6). Before, it dropped only the stabilizer's history and the motion.
  - With scene tracking off (`trackSceneChanges = false`, the old behaviour), call
    `OpenRRIndirectPass.MarkLightsDirty()` (default kickStab = true) after changing lights.
    Use kickStab = false only for lights that move with the camera (the demo's flashlight); when the camera moves, the
    motion term follows them.
- **For another D3D12 engine, `nrrr_unity.cpp` is the shortest example.** The DLL itself works only in Unity, but its host
  code is general (`d3d12_host.h`; compiled with `PASS_HOST_THROW`, an error throws an exception instead of ending the
  process). `NRRR_Init` creates the passes and the network on the engine's device. `RecordFrame` records one frame into a
  foreign command list: groups 0 to 4, the network, group 5, the copy of the result, its own buffers back to COMMON, and
  `Flip` for the next frame. (For `p8_stab`, create `Passes` with `stab_` true, put the value 8 into `flags`, and record
  group 6 after group 5.)
- **When only the shaders changed**: the plugin loads the DXIL at `NRRR_Init` from the dxil folder (`_build/dxil`).
  After editing `passes.slang`, rebuild the DXIL with `build_spv.py --dxil --passes` and reinitialize the plugin (reopen
  Unity, or run the pass's Cleanup → Setup). You do not need to rebuild the DLL.

### 7-4. Unity HDRP: the package for a game project

`OpenRRHdrpSetup` (one component) puts a custom pass into an HDRP project. The pass replaces HDRP's indirect light
(diffuse indirect light and reflections) by a 1-spp DXR path tracer, RAVEN RR v1.1 and the Unity stabilizer ("Stab v3"),
and follows the scene: moving, animated, spawned, hidden and destroyed objects, and changing lights. Direct light,
shadows, emission, sky, decals, transparent objects, fog and post-processing stay HDRP's.

**Getting the package**
- Prebuilt: `RAVEN_RR_HDRP_0.1.1.unitypackage` on the Releases page. Contents: `OpenRRIndirectPass.cs`,
  `OpenRRHdrpSetup.cs`, `OpenRRHdrpAssets.cs`, `OpenRRHdrp.compute`, `OpenRRComposite.shader`,
  `OpenRRObjectMotion.shader`, `Resources/OpenRRHdrpAssets.asset` (references to the shaders), the tracer
  (`NRTraceLive.raytrace`, `NRTrace*.hlsl`, `NRTraceProxyLive.shader`), the small assembly `OpenRR.Unsafe`, the licence
  and change list, `Plugins/x86_64/nrrr_unity_2.dll`, the weights (`weights.txt`, `weights_fp32.bin`) and the DXIL (production and fp32 variants of the passes, the network, and the
  start-up self-test `st16_*.dxil`) in `Assets/StreamingAssets/OpenRR/{weights,dxil}`. The plugin runs the self-test once
  when it starts with the fp16 variant and switches to the all-fp32 variant if it fails (the variant chosen is in
  `NRRR_GetInfo`).
- From source: copy `unity/Assets/` of this repository into the project (with the `.meta` files), build
  `nrrr_unity_2.dll` (`-DUNITY_PLUGIN_API`, see the README) into `Assets/NRLive/Plugins/x86_64/` and switch on
  "Load on startup" in its import settings (then restart the Editor once), and copy `weights/`
  and the DXIL build (`passes/_build/dxil`: files ending in `_prod.dxil` or `_x32.dxil`, all `nn_*`, and
  `st16_*.dxil`, the D3D12 start-up self-test) into
  `Assets/StreamingAssets/OpenRR/weights` and `.../dxil`.

**Installing (in the game project)**
1. What is needed: Windows, a GPU with DirectX ray tracing (DXR 1.0), **Direct3D 12** as the player's only graphics API
   (Unity 6000.3 has no Vulkan ray tracing on Windows), HDRP. Checked with Unity 6000.3 and HDRP 17.3; the pass reads a
   few internals of HDRP by reflection, and says in the log what is missing if another version does not have them.
   - HDRP asset: Lit Shader Mode **Deferred or Both**. With Forward Only, player builds have no G-buffer shaders; the
     pass does not start there and says so.
   - Camera: Custom Pass on in the frame settings (the default). No MSAA (not checked).
2. Import the package. **When updating from 0.1.0: delete `Assets/NRLive/Plugins/x86_64/nrrr_unity.dll` afterwards**, with
   the Editor closed. The plugin has a new file name (`nrrr_unity_2.dll`; the number goes up with every new plugin), because
   Unity keeps a native plugin loaded and an import cannot replace its file. The old file does no harm, but it goes into your
   builds.
3. Add `OpenRRHdrpSetup` to any GameObject in the scene and press Play. The console shows one line: `Open RR: OK.` with
   the scene's numbers, or the reason why the pass cannot run. In that case HDRP's own indirect light is used.
   F9 (`toggleWithF9`) or `SetOpenRR(false)` switches to HDRP's own indirect light for comparison.
4. The weights and the DXIL are read from `StreamingAssets/OpenRR/` (the same in the Editor and in builds), unless
   `weightsDir` / `dxilDir` of the pass name another folder.
5. If you put the package's scripts into an assembly definition of your own, let it reference `OpenRR.Unsafe`
   (`Assets/NRLive/HDRP/Unsafe`, one small file of its own because it needs "Allow unsafe code").

**Which camera**: `targetCamera` of the component, else the camera tagged MainCamera, else the one with the largest
picture on the screen. One component runs at a time: a second one (of a level loaded on top, say) waits and takes over
when the first is gone.

**Who lights what**

| Object | Direct light | Indirect light |
|---|---|---|
| Opaque objects with a deferred (G-buffer) material: HDRP/Lit, LayeredLit, TerrainLit, Lit shader graphs | HDRP | RAVEN RR |
| Transparent objects, water, particles, and what other custom passes draw later (everything HDRP draws after the pass) | HDRP | HDRP's own: probes, sky, reflection probes, but no screen-space reflections |
| Opaque forward-only materials: hair, fabric, eye, StackLit | HDRP | none (see `ravenLayers`) |
| Every other camera (minimap, mirror, second view), and pictures a script asks for with a render request | HDRP | HDRP's own |
| Any object while the pass is switched off, cannot run, has stopped or skips frames | HDRP | HDRP's own, back after at most two frames |

- HDRP's indirect light is turned off on the target camera's own volume stack, for the time of its rendering only. No
  Volume is added to the scene, and the project's volumes keep everything else.
- `ravenLayers` (default: everything): HDRP's indirect light is turned off for objects on these rendering layers. To keep
  it for hair or fabric, put those renderers on a rendering layer of their own, leave that layer out of `ravenLayers`, and
  add it to the lights and the reflection probes (Light Layers) that should light them (needs Light Layers in the HDRP asset
  and the camera). Put only such
  materials there: one that has a G-buffer pass would get both lights.
- HDRP's own ray tracing is turned off on every camera, the Scene view too, while the pass is on (its acceleration
  structure build next to RAVEN RR's hung D3D12), and given back when the pass is switched off or stops. A pass used without
  the component skips the frames in which HDRP built its own structure for its camera (`skipWhenHdrpRayTracing`) and says
  why.
- `skipSsao` (on): HDRP's screen-space ambient occlusion only darkens HDRP's indirect light (unless its Direct Lighting
  Strength is used), so it is not computed while the pass runs.
- An error costs one frame. After about three errors in a row the pass stops, and the log has the reason; switching it off
  and on starts it again.
- The component works during Play. A custom pass volume of your own with an `OpenRRIndirectPass`, without the component,
  adds its light to HDRP's: then turn HDRP's indirect light off yourself (Indirect Lighting Controller).

**History**: call `OpenRRIndirectPass.ActiveInstance?.ResetHistory()` on a camera cut or a teleport. The next frame then
starts without any history, on the GPU's own timeline (nothing waits). The pass does it by itself when the target camera
changes, when a scene is loaded (Single), after frames it had to skip, and when it is switched on again.

**Scene tracking (`trackSceneChanges`, on)**
- Traced are MeshRenderers, skinned meshes and Unity terrains. Particles, VFX Graph, trails, water and decals are not.
- Every frame: renderers that moved, changed shape, were shown, hidden or destroyed. Moving objects get their own motion
  vectors. Every 15 frames (`sceneScanInterval`) and after a scene load: new renderers, lights and terrains. To add one at
  once: `RegisterRenderer(r)`, `RegisterLight(l)`, `RescanScene()`. Objects with `HideFlags.DontSave` are not found by a
  scan (Unity does not return them): register them once; that is kept until they are destroyed.
- New renderers are added a few per frame, visible and near ones first (`newInstancesPerFrame` 96,
  `hiddenInstancesPerFrame` 16), so a streamed part of a level does not stop the game. When a scene replaces the old one
  (Single), everything in it is added at once.
- Within about 30 frames: a mesh set, filled or swapped later, swapped materials, changed material values (colour,
  emission, textures), changed shadow and ray tracing modes. A material that just changed is then followed every frame.
  A mesh whose vertices were moved by a script, with as many of them as before: call `RefreshRenderer(r)`.
- LOD groups: the tracer has the first level that has a renderer, also when a renderer belongs to several levels. A lower
  level on the screen gets that one's motion (skinned lower levels: the camera's motion only).
- Objects on layers the camera does not draw (`Camera.cullingMask`) neither light nor shadow the others
  (`useCameraCullingMask`; off: they do). Objects with Ray Tracing Mode Off are not traced, and are treated as not moving.
- **Static merging (`mergeStaticRenderers`, on)**: MeshRenderers whose Ray Tracing Mode is Static are merged into one mesh
  per 64 m cell (`mergeCellSize`), which saves render-thread time in large levels (Unity spends about 0.4 µs per instance
  and 0.7 µs per mesh every frame; a test game with about 10,000 instances went from 6.5–9.7 ms to 5.2–7.2 ms per
  frame). Conditions: readable mesh, normals, triangles. When such an object moves or is hidden
  after all, that is seen within 30 frames and its cell is built again (a large cell can take hundreds of ms): do not mark
  moving objects Static.
- Skinned meshes are baked on the CPU every frame. Vertex animation in shaders (grass, flags) is not followed.
- `spareInstances` (256) invisible triangles are kept in the structure and swapped for real objects: in Unity 6000.3 a
  structure that grows gives a D3D12 validation error.

**Terrain (`traceTerrains`, on)**: each Unity terrain is traced as one mesh made from its height map (at most
`terrainResolution`² = 257² points, holes left out) with the colours of its layers baked into a 512² texture. Trees,
grass and later changes of the heights are not traced.

**Lights**
- Traced: directional, point, spot (cone) and rectangle lights, with colour temperature, dimmers, range, fade distance,
  radius, light layers, Affect Diffuse / Specular, cookies and IES profiles (one 256 × 256 slice per cookie / profile pair;
  point lights from their cubes), and the height fog between a light and the surface
  (not for rectangle lights, as in HDRP). Not traced: tube, disc, box and
  pyramid lights (`Notes` counts them). Fully baked lights give no direct light in HDRP, and their lightmap is switched off
  with HDRP's indirect light: set them to Realtime or Mixed.
- HDRP draws only a limited number of rectangle lights in one view (`maxAreaLightsOnScreen` in the HDRP asset, 64 by
  default), with or without this package; the tracer has no such limit. In scenes with many of them raise it, or the rest give
  bounce light without direct light.
- The sun: with the physically based sky, the tracer applies the same loss of light in the air as HDRP
  (`sunAtmosphere`). `directionalLightScale` is an extra factor (1 = none).
- Every change is written into the light list in place: switching, dimming, flickering, moving. Lights that move are kept
  in a list of their own (`movingLightSlots`, 64), so nothing is rebuilt. With 3,000 lights and one of them moving, the
  CPU time of all tracking is about 1 ms per frame (Editor; 0.1.0: 53 ms).
- Large changes (on, off, 25 % brighter or darker, moved by 25 % of the range; a directional light turned by 5°) release the stabilizer for 8
  frames. `SetLightKicks(light, false)` turns that off for a light (a flashlight on the camera).
  `SetLightTracerIntensity(light, x)` gives the tracer another intensity (a flickering lamp's mean). A material on the screen
  or within 30 m whose emission changes by 25 % does the same, less and less often if it keeps flickering; `SetMaterialKicks(material, false)`
  turns it off.
- Lights inside things: casters nearer to a light than its shadow near plane do not shadow it, as in HDRP's shadow maps
  (a light inside its bulb). A light whose shadows are off is stopped by walls in the tracer, but not by objects closer
  than `unshadowedLightClearance` (0.5 m; its own housing). 1e6: nothing stops it, as in HDRP's direct light.

**Materials in the tracer** (what reflections and bounces see; the surface under the camera is HDRP's own G-buffer)
- Base colour and map, mask map (metallic, occlusion, smoothness), emission colour and map, cutout, transparency,
  refraction (passed through). Unlit materials, Shader Graphs too, give off the brightness they have on screen. Of layered
  materials the first layer counts. Not seen: normal maps, detail
  maps, UV sets other than the first, clear coat, subsurface scattering, `MaterialPropertyBlock` values. The diffuse part of a
  bounce is Lambert's (HDRP/Lit: Disney's).
- **Glowing materials**: a Lit material lights its surroundings, and shows its glow in reflections, only if its Emission Inputs >
  Global Illumination is Realtime or Baked. HDRP's default is None: set it on your signs and screens (`Notes` counts those that
  are left out). `traceEmission` on: all of them count, whatever the setting. It is off because lamps are often made of a
  light and a glowing part, and both would then light the scene. In a Shader Graph, call the property "Emissive Color".
- Other shaders: the usual names of a colour and its texture are tried (`_BaseColor`, `_BaseMap`, `_Color`, `_MainTex` and
  others; also as Shader Graph writes them, `_Base_Map`), then what the shader marks as its main colour and texture. If
  none fits, the surface is 50 % grey in reflections and bounces (an unlit one gives no light), and the log names the
  shader once.

**Picture**
- `fullResComposite` (on): each screen pixel gathers the 640 × 360 light on its own surface, from HDRP's depth and
  normals, so TAA, DLSS and FSR can smooth the edges. The material (albedo) comes from a 1280 × 720 G-buffer: fine
  texture is softer in places lit by indirect light only.
- `matchHdrpShading` (on): the factors HDRP's Lit material puts on its own indirect light, so that a surface in uniform
  light has the brightness HDRP gives it.
- `exposureRelativeClamp` / `displayClamp` (300): very bright samples are cut relative to the exposure on screen.
- Decals are not in the G-buffer of the pass: in places lit by indirect light only, a decal shows the colour under it.

**Is it working?** `Status`, `SkipReason` and `Notes` of the pass (the component logs them when they change);
`GpuMs` (`PartNames`: the GPU time of each part), `TrackCpuMs`, `SceneSummary`, `PluginInfo` (release, model, adapter,
shader variant, memory). On a player's command line: `-orrStatsEvery <frames>` logs counters, `-orrMergeCell <m>` sets
the merge cell.

**Updating from 0.1.0**
- **The picture gets brighter where HDRP's Light Probe System is Adaptive Probe Volumes (HDRP 17's default)**: 0.1.0
  showed about half of the diffuse indirect light there. If you had raised `indirectScale` or the exposure to make up for
  it, take that back.
- `sunAttenuation` (0.85, 0.82, 0.78 in every project) is gone: see the sun above. `useHdrpMotionVectors` is gone: the pass
  always makes its own.
- `OpenRRHdrpSetup` no longer adds a Volume of priority 10000. If you switched HDRP's indirect light off yourself for
  0.1.0, remove that, or the cases in the table above cannot get it back.
- Delete the files of 0.1.0 that are no longer used, each with its `.meta`, while the Editor is closed: the old plugin (see
  Installing, 2), and in `Assets/NRTrace` `NRTrace.raytrace`, `NRTraceExt.raytrace`, `NRTraceExt.hlsl` and
  `NRTraceProxy.shader`. If you had moved the package's folders, move the new files to them: `NRTraceLive.raytrace`,
  `NRTraceLive.hlsl` and `NRTraceProxyLive.shader` must lie next to `NRTraceCommon.hlsl`.

**Checked for 0.1.1** (batch-mode Editor on an RTX 5070, D3D12 debug layer on; the scripts are not part of this preview)

| What was compared | Result |
|---|---|
| A closed box whose walls all glow (albedo 0.2, 0.5, 0.8) against the sum written by hand, per pixel | picture 0.995 to 1.004 times |
| Eight plates (metal and not, roughness 0.3 to 0.9) in a uniform sky against HDRP's own light | 1.01 to 1.05 times; 1.00 to 1.01 without what the network and the stabilizer add |
| The sun on a floor, with and without the physically based sky, and low in a height fog, against HDRP's direct light | 0.993 times |
| A lamp with a radius of 0.5 m close to the floor; light layers; a light fading out at its Fade Distance; the same comparison | 0.993 times |
| Spots with two different cookies, cookie × IES profile, a cube cookie, the sun with a repeating cookie, a light without range attenuation, the same comparison | medians 0.993 to 1.006; a rectangle light with a cookie 1.02 (HDRP blurs its cookie) |
| An emission map that is half black against a glowing board of half the size | 1.002 times |
| A lamp in a 5 cm bulb; a lamp without shadows in a closed 30 cm housing, against a free one | 0.999; 0.990 |
| Lens shift: motion vectors of a still and a moving camera | at most 0.0002 pixels off |
| 5 cm bars 13 m away at 1920 × 1080: error of the added light at their edges | 0.157 → 0.032 of the light |
| A wall with a texture as fine as the pixels, TAA on, camera still: change from frame to frame | less than 0.01 %; 0.2 % with a strong normal map |
| Dynamic resolution at 75 %, software and hardware scaling, against none | the same light in all (1.0004 times); single pixels differ by 0.7 to 0.9 % on average |
| A Unity terrain: traced depth against the G-buffer's, within 1 % | 99.99 % of the pixels |
| `ResetHistory()` against a fresh start, two frames | 0 of 1,382,400 values differ |
| Moved, deformed, hidden, shown, spawned and destroyed objects, lights: updated every frame against rebuilt (`HdrpTrackCheck`) | 0 pixels of the 1-spp light differ; motion vectors of a moving and of a deforming box at most 0.0015 pixels off |
| 3,000 lights, one moving: CPU time of all tracking | 1.0 to 1.4 ms per frame, no rebuild (0.1.0: 53 ms) |
| Plugin stopped by an error; component switched off; second camera; transparent and refracting objects; objects drawn by other custom passes | HDRP's own light in each case |
| Windows players (Mono and IL2CPP) of a test scene: levels loaded on top, unloaded, exchanged; the camera changed | the brightness of the start in each step, no missing shader variants, no errors |
| The package imported over 0.1.0 into an open Editor, a scene made with 0.1.0 | works at once, the scene's settings are kept |
| GPU time, four views, 0.1.0 → 0.1.1 | 2.4 → 2.4, 4.3 → 4.6, 3.9 → 3.9, 3.2 → 3.2 ms (all passes up to the stabilizer, without the composite); the trace alone, both tracers in the same frames: 0.85 to 1.01 times |

**Limits**
- One camera. No XR, no split screen, no orthographic cameras.
- Internal resolution 640 × 360, diffuse and specular light only; the limits of the model (chapter 10) apply.
- A clear coat is lit as if it were not there: the surface under it gets its light, the coat adds no reflection of its own.
- The shadows of HDRP's clouds on the sunlight are missing from the bounce light.
- With HDRP's GPU Resident Drawer on, a moving object shown at a lower level of detail gets the motion of its first level's
  shape.
- Newly spawned objects are missing from the indirect light for up to 15 frames (none with `RegisterRenderer`).
- The light transparent objects get is set inside HDRP 17.3's recorded passes; with another HDRP version they may have no
  indirect light (the log says so).

---

## 8. Vulkan or D3D12

- **Your own Vulkan renderer** (you create the device yourself): use the matrix-unit version. 0.691ms on the 5070 (the
  only form that meets the 0.7ms target). Switch on the features of section 7-2 when you create the device. Its kernels,
  their file names and their group counts are in 4-1.
  - Matrix units exist on NVIDIA Turing and later, AMD RX 7000 and later, and Intel Arc. Measured: RTX 5070 0.69ms, RX
    9060 XT 1.19ms, RTX 3060 Laptop 1.51ms. Other GPUs are not measured. Whether a given GPU meets every requirement of
    the cm network is checked at run time (see the 2026-12-16 note).
- **Godot 4.x add-ons: use the plain version** (Vulkan, 1.38ms on the 5070). The matrix-unit version cannot be used from
  an add-on today: Godot 4.8 does not switch on `VK_KHR_cooperative_matrix` when it creates its device, and an add-on
  cannot add device extensions. Only a change in the engine itself could. This and the next points were read in the
  source of Godot 4.8.0. **RAVEN RR has not been run inside Godot yet.**
  - Add-ons can trace rays only with Godot's Vulkan driver. New projects on Windows start with D3D12, so switch the
    driver.
  - Godot always calls the entry point `main` and asks for Vulkan 1.2. Our SPIR-V files have named entry points and are
    SPIR-V 1.6, so they do not load as they are. Built with the entry point `main` and as SPIR-V 1.3 or 1.5, all passes
    and all 21 layers of the plain network passed `spirv-val`; they were not run.
  - Godot always binds a buffer from its start, so the views into one arena (chapter 5) do not work there as they are.
- **D3D12 engines (Unity HDRP with DXR, UE, and so on)**: the plain version, 1.42ms. How to record it into the engine's
  command list: see the example named in 7-3.
  - Matrix operations became part of the released D3D12 on 2026-12-02 (shader model 6.10, Agility SDK 1.621), but ordinary
    drivers do not offer them yet: on 2026-12-15 an RTX 5070 with an ordinary driver reported shader model 6.9 and no
    matrix support. So there are no matrix-unit kernels for D3D12 in this version.
  - The DXIL is built from the same Slang source, so the passes give the same answers as on Vulkan (in M4, both
    reproduced M3).
- If both D3D12 and Vulkan are available on the same GPU, Vulkan is about 2 times faster (the difference is almost all
  in the NN: 0.31ms vs. 1.02ms).

---

## 9. How to verify after integrating

1. **Standalone closed loop**: run a 64-frame closed loop on the reference data: `<reference data>` is the folder `ref`
   from `raven_rr_ref_0.1.1.zip` on the Releases page (the weights and one scene, 810001). Use the weights in the same
   folder as the reference data (the reference `ref.bin` was made with those weights).
   - `pass_run.exe --loop --net cm ...` (Vulkan), `pass_run_d3d12.exe --loop --net plain --root-uav ...` (D3D12)
   - Simplest: let the runners choose, e.g. `pass_run.exe --loop --allow-gpu --device auto --variant auto --net auto
     --nn-alias --ref <reference data> --scene <scene>` and the same flags plus `--root-uav` for `pass_run_d3d12.exe`. Add
     `--probe` first to see what they will choose.
   - `--reset-test 10` (new in 0.1.1, both runners) checks `flags` 32 on your GPU: after 10 frames, a frame with this flag
     and the frame after it must equal the first two frames after a start, bit for bit.
   - Exit codes since 0.1.1 (before, a failed check also ended with 0): 0 = everything asked for ran and passed, 1 = could
     not run, 2 = the closed loop failed, 3 = the GPU device was lost, 4 = `--check` failed, 5 = the reset test failed,
     6 = accesses out of range or errors of the validation layer.
   - The runners refuse a GPU unless `--allow-gpu` is given (new kernels are meant to run on a software implementation
     first), and the checking variants `dbg` / `dbg16` need the validation layer (`--validation` on Vulkan, `--debug` on
     D3D12).
   - Unity: our test project runs the plugin through Unity's command list on the same data (`NRLive.PluginLoop`).
   - Criteria: relative L1 of O at most 5e-3 on every frame (fp16 versions; all-fp32: 1e-4), frame 64 ÷ frame 16 at most
     1.5 (waived if frame 64 is at most a tenth of that limit), 0 non-finite values, brightness difference within 0.5%.
     Since 0.1.1 also: v (is the history usable?) as in the reference on all but 0.01% of the pixels.
   - **The files** (raw fp32, little endian, planar, 360 rows × 640 columns from top to bottom):

     | File in `<reference data>/<scene>/` | Content |
     |---|---|
     | `inputs.bin` | 64 frames × 18 planes: exactly what the engine passes (chapter 2) |
     | `ref.bin` | 64 frames × 9 planes: O (6, **divided by that frame's exposure s**), α (2), v (1) |
     | `frames.json` | Per frame: `tan_half_fov` (x, y), `s_per_frame`, `stats_engine` (s, mean depth, ...) |
     | `stage_f01`, `stage_f02` (`.bin` + `.txt`) | Intermediate results of frames 1 and 2. Each line of the `.txt`: name, channels, height, width, byte offset |

   - **Comparing O_abs with `ref.bin`**: multiply the O of `ref.bin` by `s_per_frame` first. (In frame 1 of the published
     scene s is 0.977. Without this step a correct result looks 2.3% wrong.) With `flags` 4, planes 0 to 5 of outp hold O
     divided by s.
2. **Check the engine input.** We render the scene of the reference data in our own Unity project and compare the 18
   planes with `inputs.bin` (the planes that come from the G-buffer must match to fp16 precision). The geometry of that
   scene is not part of this release. With your own scene, check the planes against each other:
   - Camera and objects still: the motion is 0 in every pixel, up to rounding (below 0.001 pixel), and from the second
     frame on v (outp plane 8, `flags` 4) is 1 on nearly every pixel with geometry.
   - Camera moving: fetch the previous frame's albedo at (x + dx, y + dy). It must match the current albedo clearly better
     than with the reversed motion (one of our test scenes: 74% of the pixels match within 0.03, with reversed motion
     30%).
   - Compute the position of each pixel's surface from z and the field of view, and the normal from neighboring positions.
     On flat surfaces it must match planes 11 to 13 (our reference data: dot product above 0.99 on 95% of the pixels).
   - Sky: coverage, light, albedo and normal 0, z 0 or at least 1000, roughness 1 (chapter 2).
   - The sum check of 3-1.
3. **Safety**: run new kernels first under the validation layers (Vulkan validation; D3D12 debug layer and GPU-based
   validation), starting with 1 frame. Check for `nvlddmkm` events (NVIDIA driver resets in the Windows event log).
4. **Display stabilization pass** (if you use it): adding `--stab --dump-stab <dir>` to the closed loop writes O_abs,
   α, v, the motion and S for every frame. The formula to compare with is in the comment above `p8_stab` in
   `passes.slang`. Our own comparison script is not published; it found a relative L1 difference of at most 3e-6 over 64
   frames.
5. **Safeguards** (section 6-1, after changing the shaders): copy the reference data, overwrite one pixel of the 1spp
   light in one frame of `inputs.bin` (specular 1e7 × s, or diffuse NaN), run the closed loop with `--dump-o <dir>` (it
   writes the O of every frame), and check that every value is finite. Our own scripts for this are not published.

---

## 10. Known limits (model v1.1, 2026-12-10, in releases 0.1.0 and 0.1.1; carried over to model v1.2)

v1.1 is a model retrained to improve light switching and moving objects with game-engine (Unity) input. When it was
adopted, it met 3 of the plan's 5 completion criteria (speed, the shader closed loop with the new weights, the M5
report), and **2 were not reached**. The following points are stated openly and carried over to v1.2 as items to fix.

**How the numbers in this guide were made**
- **The frozen benchmark (M3, M4, M5) is one single room**: a large hall in the sample scene of Unity's HDRP template. Its
  three sequences of 64 frames start from the same camera. In `seq_cam` the camera walks 3m and turns by 15°; in
  `seq_light` the sun moves and three ceiling lamps go off and on again; in `seq_obj` a ball moves 3.3m across the
  floor. So these numbers say little about other rooms. A case where RELAX wins is described below. The numbers are
  averages over frames 8 to 63.
- **That hall contains glass boxes with plants, in 26 to 35% of the picture, and the numbers include them.** In these
  pixels the planes do not describe one point, as 2-3 asks for: albedo and normal are those of the glass, depth and light
  those of the plants behind it. All denoisers got the same input. Without these pixels the PSNR in the three sequences
  (order as above) is 30.8 / 30.0 / 29.5dB for v1.1 and 30.5 / 29.2 / 28.7dB for REBLUR (with them: the table below).
- **The reference is made by our own path tracer** (the same one that makes the 1spp input; the tracer of the Unity
  package was made from it) with 4096 samples per pixel, not by the engine's path tracer. Input and reference follow the
  same rules, so the comparison between denoisers is fair. But these rules leave out light, so **the reference is darker
  than that of a path tracer without them**:
  - A path ends after 4 segments, counting the one from the camera: lamps are sampled at the first two surfaces behind the
    visible one, and the last segment adds only glow or sky. With 8 segments the indirect light is brighter: 4 gives on
    average 12% less (1 to 18% less, 6 rooms).
  - After a diffuse bounce, glossy surfaces are treated as rougher than they are (like "Filter Glossy" = 1 in Cycles),
    which removes rare, very bright paths. In the hall of the benchmark this takes 7% of the diffuse indirect light
    (1.8% of the picture), in one dark room 34% (13% of the picture).
  - An early version without the second rule was compared with HDRP's path tracer, with the same limit of 4 segments in
    both. Our indirect light divided by HDRP's (median over the pixels) was 1.01 and 0.96 in two views of the hall, and
    1.60 and 3.45 in two dark views: there ours was the brighter one. The indirect light is weak there, and small
    differences in the direct light distort the ratio; the exact cause was not found.
- The Blender sequences use Cycles as input and reference (up to 12 bounces, at most 4 diffuse and 4 glossy, Filter Glossy
  1, indirect samples clamped at 10, no denoising).
- The numbers describe O_abs, before any stabilization pass, unless the text says otherwise. The picture of the Unity
  package has its own stabilizer behind it (chapter 3).
- NRD is v4.18 with its default settings, with the same 1spp input and real hit distances. Ray reconstruction from GPU
  vendors has not been compared.
- **What the network adds**: with its output set to zero, the same filter, history and rule have 3.6 times the error in
  the indirect light on U4 (0.0293 against 0.0081, PSNR 31.2 against 35.8dB) and 1.5 times on U5 (0.0509 against 0.0340,
  26.9 against 28.7dB). This version without the network was not tuned for that use.

**Completion criteria not reached**
- **Criterion 1 (at least as good as 3-B2 on Blender `seq_val_v11`)**: image PSNR is 39.026 vs. 39.029 (−0.002dB,
  about the same), but GI is 0.06429 vs. 0.05305 (**1.21 times**, worse).
  On the 9 items of Phase 3 it scores 8/9 (3-B2: 7/9). The item missed is "GI right after a switch ≤ 0.8 × P2F" (0.903;
  3-B2 missed it too).
- **Criterion 2 (on every light switch in Unity U5, the switch metric S within 0.90 to 1.10)**: for the switch with a
  moving camera (u5_02), the first-frame E1 is **0.750**.
  The mean |1 − E1| improved a lot, 0.178 → 0.080, and E8-16 went from 0.101 → 0.022, but this one case remains.

**Where it is worse than v1.0 (3-B2)**
- **Blender specular**: still-image specular GI is 1.14 times worse. M5 (frozen benchmark) specular relative MSE
  (seq_cam / light / obj) went from 0.106 / 0.091 / 0.129 → 0.122 / 0.134 / 0.187, and the 6 targets of M3 reached went
  from 4/6 → **3/6** (it missed "specular relative MSE ≤ p8a").
- M5 PSNR: seq_light 28.66 → 28.39, seq_obj 28.24 → 27.99 (seq_cam improved, 28.19 → 28.38). Recovery after a light
  switches off: 3 → 7 frames.
- Likely cause (unverified): the Unity training data (B3a) and the mean-brightness term (B3b) added in v1.1 improved
  Unity light switching and moving objects at the cost of some Blender specular quality and temporal detail (the
  selection data showed a difference in the same direction before the choice was made).

**Carried over to v1.2**
1. Recover the Blender specular regression (GI 1.21 times, specular relative MSE) while keeping the Unity improvements
2. The first frame of a light switch with a moving camera (u5_02, E1 0.750)
3. Recovery after a light switches off (3 → 7 frames in M5) and the brightness bias in the trails of moving objects
   (−14.8% remains)
4. Speed 0.6ms (now Vulkan 0.694ms; the 0.7ms cap is met). D3D12 stays on the plain version, 1.42ms, until ordinary
   drivers offer matrix operations there (chapter 8)
5. Carried over from Phase 3: real hitT is not used (the model does not use it). Moving the specular history by hitT was
   trained and tested for v1.2 on 2026-12-23 and not adopted: the temporal error of the specular light fell only to 0.94
   times, and the GI error on U4 rose to 1.04 times

**Where it loses to NRD (v1.1, as of 2026-12-10)**

The main comparison is NRD REBLUR (on the frozen benchmark RAVEN RR beats RELAX in almost everything except speed;
the reading-room case below is an exception). Numbers come from M5 (frozen
benchmark, report only), comparisons in the demo, and the speed benchmark.
Decisions for fixes in v1.2 are made on U4, U5 and the Blender selection data, not on the frozen benchmark.

| Frozen benchmark (seq_cam / seq_light / seq_obj) | v1.1 | REBLUR |
|---|---|---|
| Image PSNR (dB) | 28.38 / 28.39 / 27.99 | 28.35 / 28.10 / 27.94 |
| FLIP (lower is better) | 0.164 / 0.161 / 0.164 | 0.180 / 0.190 / 0.169 |

REBLUR was also run without its firefly filter, but only with an earlier version of our evaluation. There its PSNR was
0.05 to 0.23dB higher and its specular light 10 to 15% too dark instead of 13 to 19%. So with that setting it could be
level or ahead in PSNR.

- **Structural, unavoidable (as long as an NN is used)**
  - Speed: the NN alone takes 0.313ms (Vulkan, 4.15 GMAC), more than REBLUR's whole 0.255ms. Even at the 0.6ms target,
    about 2.4 times REBLUR remains.
    The non-NN passes (5 À-trous passes, assemble, blend) take 0.38ms and have room to be trimmed (unverified).
  - The NN's share of VRAM: the network tensors (xin, 10.55MB) and the weights (1.3MB), about 12MB, have no counterpart
    in NRD. The rest (the state, 39MB, and so on) is a design choice and could be reduced (unverified) (but the state
    light and counts need fp32: chapter 6).
  - D3D12's 1.42ms: this is not RAVEN RR's structure but the situation of the API (ordinary drivers offer no matrix
    operations on D3D12 yet, chapter 8). Once they do, it is expected to approach the Vulkan version (unverified).
- **Trade-offs (they cannot be zero, but you can choose where to put them)**
  - Frame-to-frame stability: at 1spp, the more you trust the current frame, the faster and more correctly you follow
    light changes, and the more the image jitters between frames.
    REBLUR jitters less but loses on correctness (demo: difference to the previous frame 0.06 vs. 0.12 for v1.1;
    difference to the reference 5.9 vs. 4.2. In M5, REBLUR's specular is 13 to 19% too dark.
    At the first frame of the light switch in seq_light, REBLUR is better; after things settle, v1.1 is better. In 4 light
    switches of U4 and U5 it was the other way round: at the frame of the switch REBLUR's difference to the reference was
    1.8 to 4.2 times that of v1.1). v1.0 jitters less than v1.1 on average and is slightly less correct.
    Adding rays (without training) does not change much: 2spp over the whole screen reduces jitter by 14 to 21% and the
    difference to the reference by 2 to 6%. Adding rays only to pixels with a short history does not reduce the jitter
    of settled pixels.
    Most of the jitter comes from the change detection reacting to 1spp noise even in static scenes, which lifts the
    cap on the blend weight. A second cause was found on 2026-12-31: one of the two change tests compares the output's
    history with the slow average of the blurred filter light. Where the network correctly draws more detail than the
    filter, the two differ for good, and the cap stays off.
    Putting a display stabilization pass after RAVEN RR (a separate history that is not fed back
    into RAVEN RR's state, clamped to the 5×5 range of the current output) brings the jitter at the demo viewpoints to
    REBLUR's level or below without training, while the difference to the reference grows by only 0.6 to 3%.
    It is in the runners (`p8_stab` in `passes.slang`, `--stab`; chapters 3 to 5;
    D3D12 +0.030ms, Vulkan +0.034ms, VRAM +12.30MB. With the stabilization pass, Vulkan takes 0.723ms, over the 0.7ms
    cap). The Unity package uses a different stabilizer (chapter 3).
- **Not structural (expected to be fixable through training or inputs)**
  - Right after a light switches off: v1.0's error over the 7 frames after switch-off was the same as REBLUR's (GI
    0.0105 in the lit-window scene), and it recovered in 3 frames. v1.1 regressed to 0.0122 and 7 frames.
    This is a regression from v1.1's training changes, not structural.
  - Jitter in the trails of moving objects: temporal error v1.1 0.102 and v1.0 0.098 vs. REBLUR 0.095 (on the object:
    0.053 and 0.050 vs. 0.046). Correctness is much better than REBLUR (GI 0.122 vs. 0.222).
    REBLUR fills pixels without history with a dedicated step (history fix). RAVEN RR could learn the same through its
    training data and loss (unverified).
  - Jitter with a moving camera (seq_cam temporal error 0.0709 vs. 0.0678; v1.0 also 0.0708): NRD tracks the motion of
    specular reflections with hitT. RAVEN RR does not use hitT (item 5 above).
  - Fine dark gaps with a still camera (found 2026-12-17 in a showcase scene: a reading room full of bookshelves, with a
    gallery railing of thin balusters): RAVEN RR keeps blurring the indirect light spatially even where a pixel has a long
    history, so gaps and thin objects a few pixels wide take light from their surroundings. In the final picture
    (1280×720 with direct light, TAA, FSR 1 to 1920×1080) the railing's balusters glow evenly, where the reference and
    NRD RELAX / REBLUR keep them dark with only their edges lit. With the camera held still, the mean luma error against
    the reference over 4×4 blocks (0 to 255) was 4.40 for RAVEN RR vs. 2.73 for RELAX and 4.43 for REBLUR (a plain
    64-frame average of the 1-spp input: 2.41). Averaging RAVEN RR's output over 16 frames barely changes it (4.27 to
    4.24), so it is a bias, not noise; RELAX shrinks its blur as the history grows. In scenes like this RELAX is closer
    to the reference. Two remedies are possible, and both need retraining. Scenes with many small occluders (shelves with
    books, grilles, slats, railings) are part of the new training rooms for v1.2; their effect is not measured yet. An
    input accumulated along the history, so that the network can rely on it where the history is long, is a candidate for
    a later model and not part of the current v1.2 plan.
- **Cause not yet known**
  - The seq_light diffuse error (0.0573 vs. 0.0538; v1.0 0.0607) and the image PSNR in the lit-window scene (38.69 vs.
    39.62dB; v1.0 also 38.73).
    Possibly REBLUR's strong blur has an advantage on wide, smooth, bright surfaces (unverified), or it is the limit of
    the model size set by the speed budget (unverified). Not yet separated. Of the diffuse error one thing is known: it
    comes from the glass boxes in the hall. Without them it is 0.0150 vs. 0.0266.

**Other limits**
- Only 640×360 works (see the top of this guide).
- Intel Arc discrete GPUs are not verified. On the AMD RX 9060 XT a frame takes 1.19 ms with Vulkan matrix units and
  3.38 ms with D3D12 plain compute (its network alone 2.66 ms); on the RTX 3060 Laptop 1.51 ms and 3.46 ms (network
  2.36 ms). Use Vulkan where the engine allows it. The Intel integrated GPU of a Core Ultra 7 155U (15 W class, no
  matrix units) gives correct output at 25.3 ms (D3D12) and 26.6 ms (Vulkan): not real-time.
- Direct light of lamps and the sun must stay out of the input (2-1).
- One camera: the state belongs to one view. A second view needs its own set of buffers; the Unity plugin holds only one.
- Mirrors are not tested. Every pixel is filtered and reprojected with the one surface that the G-buffer describes, so
  what is seen in a mirror gets the mirror's own depth, normal and motion. NRD's documentation recommends passing the
  mirrored surface instead (its depth, normal, motion and colors). This has not been tried with RAVEN RR yet.
- Glass: the hall of the benchmark has glass boxes with plants in 26 to 35% of the picture. There the planes mix the glass
  (albedo, normal) with what is behind it (depth, light), and the error is larger: the diffuse error of v1.1 is about 4
  times as large with these pixels as without them in `seq_cam` and `seq_light` (0.060 against 0.014, 0.057 against
  0.015). With an earlier model the cause was examined: the edges of the plants get blurred.
- High contrast: all light of a frame is divided by one exposure. A dark area next to a very bright one therefore notices
  changes late. In a test with one half of the picture 50 times as bright, the light in the dark half dropped to a
  quarter, and 15% of this change was still missing after 16 frames; with 10 times there was no delay (PyTorch, 1 room).
- Reflections keep some of the filter's blur in their color. Over 7 rooms RAVEN RR removed 54% of the brightness error of
  the specular light but only 13% of its color error. The likely reason: the network sees the 1spp light only as
  brightness (4-1).
- Delays are counted in frames, and a fast forward motion drops the history of near surfaces (4-2).
- Indirect light in dark rooms: clamping overly bright 1spp samples (2-4, recommended) removes the indirect light
  carried by rare bright paths. The darker the room, the larger the loss
  (Unity HDRP Room 3: visible diffuse 0.42 to 0.66 times the reference). To fix it, reduce the sample noise itself
  (tracing that aims at emissive surfaces and nearby lights), or train RAVEN RR to handle unclamped input (a v1.2
  candidate).
