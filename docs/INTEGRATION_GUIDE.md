# RAVEN RR Integration Guide (release 0.1.0 preview, model v1.1)

Release 0.1.0 is the first public release. It ships model v1.1. In this guide v1.0, v1.1 and v1.2 name generations of
the trained model (v1.0 was used during development and never released), not releases. Until release 1.0, inputs,
file formats and the API may change without a compatibility promise.

(Phase 4 implementation, 2026-12-07. Updated to the v1.1 weights on 2026-12-10. Release-preparation note added on 2026-12-16.)

Some sections mention the authors' Unity test project (`NRLive.cs`, the walkable demo under `Assets/NRLive/Demo`,
the `AgentScripts/*Check.cs` measurements, the packaging script). Those files are not part of this preview; they
are described because the measurements in this guide were made with them.

RAVEN RR is an open, lightweight neural ray reconstruction (denoiser) for 1-sample-per-pixel ray-traced diffuse and
specular indirect light. This guide explains how to plug RAVEN RR (v1.1) into a game engine's renderer. It describes only
what was checked with the Slang compute shaders built in Phase 4 (`passes.slang` for the passes, the network in
`nn_conv.slang` / `nn_conv_cm.slang`), the Vulkan and D3D12 runners, and the Unity native plugin (step 4-5).

- Model: **RAVEN RR v1.1** (adopted as the official model on 2026-12-10; final checkpoint at step 100,000, blend rule
  `f100k_esc005`, depth input D0@33.2). The model spec is `model_spec.json`. The exported weights are in `weights/`
  (`weights_fp16.bin`, `weights_fp32.bin`, `weights.txt`).
  - The network shape, the inputs and the shader constants (c 0.7, floor 0.03, esc 0.05, depth cap 33.2, ...) are the
    same as v1.0. **Only the weight files change.** You do not need to rebuild the shaders.
  - **v1.0 reference**: the final model of Phase 3-B2 (step 100,000, blend rule `rule_main_100k_esc005`; its own
    `model_spec.json`; weights in `<v1.0 weights dir>`). Kept for comparison, and for uses where the weak points of v1.1
    (chapter 10) matter.
- Verified resolution: 640×360 (half of a 720p internal resolution). Other sizes are not verified.
- Verified GPU: RTX 5070 (Vulkan and D3D12). On non-NVIDIA devices, only fp32 agreement on software implementations
  (WARP, lavapipe). See the 2026-12-16 note below for the current list.
- Terms
  - **1spp**: light computed with one ray per pixel (very noisy).
  - **Demodulation**: divide the light by the surface color before processing, and multiply the color back at the end.
    This smooths only the light, without blurring textures.
  - **Arena**: all GPU memory that RAVEN RR uses lives in one large buffer, which is split into regions.
  - **Ping-pong**: the previous frame's state and the next frame's state live in two regions, and the two swap roles
    every frame (no copy needed).
  - **Closed loop**: the shaders run a sequence (64 frames) feeding their own state forward, and every frame is compared
    with the PyTorch reference run of the same sequence (`ref.bin`).
- Internal labels used in this guide
  - Phase 3, Phase 4 and steps such as 4-3 (Vulkan matrix-unit version), 4-4 (D3D12 version) and 4-5 (Unity native
    plugin) are development stages. P0 to P8 are the passes (chapter 4).
  - M3, M4, M5: one-time reports on a frozen Unity HDRP benchmark (three 64-frame sequences `seq_cam`, `seq_light`,
    `seq_obj` with 4096spp references; used for reporting only, never for tuning). M3 = v1.0 in PyTorch (Phase 3),
    M4 = v1.0 in the shaders (Phase 4), M5 = v1.1.
  - U4, U5: Unity test sequences used for model selection (U5 covers light switching). `seq_val_v11`: Blender
    validation sequences for v1.1.
  - 3-B2 = the v1.0 model. P2F = the Phase 2 final model. p8a = an earlier prototype model.
  - GI, as a metric: an error score on the indirect light (lower is better).

---

## What changed on 2026-12-16 (release preparation)

These points are newer than the rest of this guide and than the Japanese version.

- **The runners pick the version automatically.** They query the device and choose what it can run:
  - `--device auto`: Vulkan picks discrete > integrated > virtual > CPU. D3D12 picks the first hardware adapter in
    high-performance order.
  - `--variant auto`: fp16 ("prod") where the device has native 16-bit shader ops (D3D12) or Vulkan 16-bit storage +
    `shaderFloat16` (+ `shaderInt16` for the plain network). Otherwise all-fp32 ("x32").
  - `--net auto`: on Vulkan, the matrix-unit "cm" network when it is available, else the plain network. On D3D12, the
    plain network.
  - `--probe`: prints what the device offers and what auto would choose. It runs nothing.
- **Requirements of the cm (cooperative-matrix) network** (Vulkan):
  - `VK_KHR_cooperative_matrix` in compute shaders
  - the Vulkan memory model with device scope
  - int16 and fp16
  - an fp16 × fp16 → fp32 16x16x16 shape
  - subgroups of 32 lanes (the default, or required through Vulkan 1.3 subgroup size control with full subgroups)
  - With the 16x8x16 and 16x8x8 shapes too, it uses the mixed-shape kernels tuned on NVIDIA. With only 16x16x16, it
    uses a 16x16x16-only mode (`--cm-shapes k16`) that zero-pads channels to multiples of 16 (same results).
  - `--nn-tile-preset 5070` selects the per-layer tiles tuned on an RTX 5070.
- **Unity plugin**: it keeps "prod" when the GPU has native 16-bit shader ops. Otherwise it falls back to the all-fp32
  passes ("x32") and logs it. It needs shader model 6.2.
- **Plain network on Vulkan GPUs: uses its own tiles for layers 7–14 (2026-12-16).** With the tiles D3D12 uses (PX 1
  at 45 × 80 and 23 × 40), the plain kernel ended in `VK_ERROR_DEVICE_LOST` on an RTX 5070 at layer down.2.0 (also
  with every access bounds-checked and after `spirv-opt -O`), although it runs correctly on D3D12 on the same GPU and
  on lavapipe; the cause is not known. On Vulkan those layers therefore use the 90 × 160 tile (16 × 8, PX 2;
  `DefaultTile(..., vulkan = true)` in `nn_net.h`, the same in `build_spv.py`). With it the plain network runs on the
  5070 (8 scenes × 64 frames, fp16 and fp32, validation and bounds checks clean) and takes 0.98 ms (fp16) / 1.33 ms
  (fp32), against 1.02 ms on D3D12. Fallback, if a GPU fails with these tiles: PX 1 with `nn_conv_nosmem.slang`, a
  kernel without shared memory (1.62 ms on the 5070; `build_spv.py` uses it for any PX 1 layer on Vulkan). Not yet
  run on another vendor's GPU.
- **Hardware verified so far**: NVIDIA RTX 5070 / 5070 Ti / 3060 Laptop, AMD RX 9060 XT, Intel integrated graphics (Core Ultra 7
  155U) (the GPU check passed on D3D12 and Vulkan with no manual fixes). WARP and lavapipe (software) for correctness. Intel Arc
  discrete GPUs: not verified.

---

## 1. What it does and what it needs

Every frame, RAVEN RR takes **18 input planes** from the engine (1spp diffuse and specular, plus the G-buffer) and
produces noise-free **indirect light (demodulated radiance, diffuse 3 + specular 3)**.
It keeps the previous frame's result as state and reprojects it with the motion vectors (temporal accumulation is
inside RAVEN RR).

| | Vulkan (matrix-unit version, 4-3) | D3D12 (plain version, 4-4, 4-5) |
|---|---|---|
| Whole frame (P0 to P7, median) | **0.691ms** (0.692 to 0.694ms per frame on the M4 frozen benchmark) | **1.42ms** (also 1.42ms inside Unity) |
| of which NN | 0.313ms | 1.02ms |
| VRAM (allocated by RAVEN RR) | **61.98MB** | **63.29MB** (the Unity plugin: 65.3MB, including small buffers for checks) |
| Requires | `VK_KHR_cooperative_matrix` (fp16 inputs, fp32 accumulation) | Plain compute shaders, SM 6.2 (fp16 with native 16-bit ops, else the fp32 build `x32`, chosen automatically) |
| RTX 3060 estimate (about half the speed of a 5070) | about 1.4ms | about 2.8ms |

- Numbers are for an RTX 5070 at 640×360. The engine input (15.82MB, owned by the engine) is not counted in VRAM.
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

**One fp32 buffer holding 18 planes, planar**: element `[c][y][x]`, y runs **top to bottom**, size 18 × W × H.
The center of pixel (x, y) is ((x + 0.5) / W, (y + 0.5) / H).

| Planes | Name | Convention |
|---|---|---|
| 0 to 2 | 1spp diffuse | Linear, **absolute** (not divided by exposure; RAVEN RR computes its own exposure s in P0), demodulated radiance, 0 or more (set negatives to 0). Unity example: NRTrace (the 1spp DXR tracer of the Unity test project) DiffInd + DiffLe (1 sample) |
| 3 to 5 | 1spp specular | Same as above (GlossInd + GlossLe) |
| 6 to 8 | Albedo | Diffuse color (base color × (1 − metallic), 0 to 1) |
| 9 | Roughness | Perceptual roughness (1 − smoothness) |
| 10 | Metallic | 0 to 1 |
| 11 to 13 | Normal | Unit vector in **view space** (OpenGL convention: +x right, +y up, the camera looks down −z; surfaces facing the camera have z > 0). 0 for pixels with no object |
| 14 | z | **Depth along the camera axis** (positive; any unit, because only ratios are used). Pixels with no object (sky): **0 or 1000 and above** (Unity uses 1e4, Blender 0) |
| 15 | Coverage | 1 where there is an object, 0 for sky (tested against 0.5) |
| 16 to 17 | Motion | **In output pixels.** The surface at this pixel (x, y) was at (x + dx, y + dy) in the previous frame (y points down). 0 when there is no history |

In addition, pass the **field of view** every frame as constants (tan(horizontal FOV / 2), tan(vertical FOV / 2)).
It is used to compute N·V.

**Clamp overly bright 1spp samples while packing the input, relative to the screen exposure (recommended, 2026-12-11)**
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
  to 0.51 times. With the exposure-relative 300 it is 0.99 to 1.00 times (the same as no clamp).
- Limit: in dark rooms much of the indirect light is carried by rare bright paths, so any clamp makes it darker (Room 3
  visible diffuse: 0.42 to 0.66 times the reference at 300, 0.76 to 0.80 times without a clamp).
  Raising the value makes it brighter but flickers (at 1000: 0.67 to 0.75 times, 2.8 times as many flickering pixels at
  the entrance). Tuning the clamp does not fix this (chapter 10).
- With auto exposure there is a feedback loop: "clamp → darker → exposure goes up → more clamping". In what we
  measured, it was about ±10% of the exposure.

**Demodulation**: the color used to divide the 1spp input and the color multiplied back onto the output must be
**the same**. The training data used this convention:
- Diffuse color = albedo (the Unity example also multiplies in the material AO: the engine form in `unity_to_nn.py`;
  display in kernel `Show` of `NRLive.compute`)
- Specular color = the specular reflectance integrated over the hemisphere (split-sum E_spec; corresponds to Cycles'
  Glossy Color)

**Depth input D0@33.2** (part of the model spec. Shader pass P3 builds it, so the engine only has to pass z and coverage
correctly)
- Network depth channel = 0 for sky (coverage ≤ 0.5 and z ≥ 1000), otherwise min(z ÷ mean z, 33.2)
- Mean z = the mean of z over the object pixels (coverage > 0.5) of the frame (P0)
- If sky is not set to 0, it sticks to the cap 33.2 and quality drops (in the U4 selection, GI 0.00869 → 0.00939;
  `depth_why` in `model_spec.json`)
- À-trous edge stopping, history validity and masks use the real z

**Motion vectors** (Unity example: `Pack` in `NRLive.compute`)
- For static objects they can be computed from depth and the previous frame's camera matrices (the same formula as
  `motion` in `u3b2_seq.py`)
- For moving objects, convert the engine's motion vectors (which include object motion) to the direction and unit above
  (step 4-5 only checked scenes without moving objects)
- RAVEN RR drops the history of a pixel when, at its previous position, any of the 4 bilinear pixels is off-screen or
  has no object, the depth differs by 10% or more, or the dot product of the normals is 0.85 or less. The engine does
  not need to mark these pixels.

**Resolution**: the Unity example point-samples, for output pixel (i, j), the full-resolution pixel (row 2i+1, column
2j) of the 1280×720 G-buffer (the same as the capture pipeline).
If your engine builds a half-resolution G-buffer, use the pixels at the same positions as the 1spp trace.

---

## 3. Output

- **O_abs**: the frame's indirect light (demodulated radiance, absolute, diffuse 3 + specular 3, fp32 planar). It is in
  planes 0 to 5 of the "next" state region.
  - The Unity plugin copies O_abs (6 × W × H) and the statistics (s, mean depth, ...) to the `exp` buffer at the end of
    the frame.
- The engine computes indirect = O_d × diffuse color + O_g × specular color and adds it to its own direct light.
  - Unity example (Show): diffuse color = albedo × material AO, specular color = E_spec (0 for pixels whose largest
    specular color component is 1e-3 or less)
- On the first frame, on camera cuts and on resolution changes, reset the state to 0 (`NRRR_Reset`; the same as the
  first frame of the reference).
- **Display stabilization pass (optional, 2026-12-10)**: adding `p8_stab` produces **S** (same units, diffuse 3 +
  specular 3), which is O_abs blended into one more history. S is in planes 0 to 5 of the stabilization history's "next"
  region (u19 `stabNext`). Show S on screen instead of O_abs. S is not fed back into the RAVEN RR state (display only).
  - It cuts frame-to-frame jitter in static scenes by about 60%. The difference to the reference grows by 0.6 to 3%
    (demo viewpoints).
  - When you reset the state (first frame, cut), clear bit 16 of `flags` for that frame only (S restarts from O_abs).

---

## 4. One frame (pass order)

All passes are compute shaders. **Insert a (global) UAV barrier after every dispatch.**

| # | Entry point | Dispatch | What it does |
|---|---|---|---|
| 1 | `p0_partial` | ceil(N / 256) | Partial sums of the exposure s (mean luminance of the 1spp diffuse over object pixels, at least 1e-4) and of the mean depth |
| 2 | `p0_final` | 1 | Reduces the partial sums and writes them to stat |
| 3 to 7 | `p2_atrous_s0` to `s4` | (W/32) × ceil(H / (8·2^i)) · 2^i | À-trous, 5 passes (steps 1, 2, 4, 8, 16; diffuse + specular 6ch in one pass). The first pass also builds the depth gradient (P1). The result F goes to lightB |
| 8 | `p3_assemble` | (W/32) × (H/4) | Warp, validity v, history H, network input x_in (NHWC 24ch fp16), FSp and the slow mean, next state (except O and n) |
| 9 | Network | 20 dispatches on Vulkan / 21 on D3D12 | stem1_b8_d4_h16 (24 → 8ch, 4.15 GMAC). Output raw (NHWC 8ch fp32) |
| 10 | `p7_blend` | (W/32) × (H/4) | esc distance dh (5×5 box), C, blend weight α, the rule, O, next O_abs and n |
| 11 | `p8_stab` (optional) | (W/32) × (H/4) | Display stabilization pass (S1m): warps the previous S, clamps it to the 5×5 mean of O_abs ± 1 × standard deviation, and blends. Blend weight = max(1/N, 1/16, a term from α, a term from screen motion). S = O_abs where v = 0 |

- `p6_box` is used only for verification (`flags & 2`). In production, `p7_blend` computes dh.
- Constants (16 32-bit values, `Params`): W, H, step, flags, tanx, tany, k (exposure jitter, 1), c (0.7), floor (0.03),
  lo0 and lo1 (FSp thresholds 0.010292 and 0.011625), escTau (0.05), alphaMin (1/64), depthCap (33.2), zMiss (1000), pad
- In production, flags is 0 (no verification outputs are written). `flags & 4` writes O, α and v to outp.
- With the stabilization pass, add 8 to the flags of `p7_blend` and `p8_stab` (`p7_blend` leaves α in the FSp slot of
  work, and `p8_stab` reads it there. FSp has already been read by that pixel's rule, so nothing breaks). On frames where
  the stabilization history is valid (from the frame after a reset), add 16 as well.
- The stabilization constants (`STAB_GAMMA` 1, `STAB_WMIN` 1/16, `STAB_ALO` and `STAB_AHI` 0.2 and 0.6, `STAB_MVLO` and
  `STAB_MVHI` 0.25 and 2 pixels) are macros in `passes.slang` (you can change them at compile time). The values are the
  same S1m as in the demo.

---

## 5. Buffers and memory (62MB arena + ping-pong)

The 18 storage buffers (u0 to u17 in `passes.slang`) are passed as **views into one arena** (4-3).
u18 and u19 are the history of the display stabilization pass (2026-12-10, optional; their own memory outside the
arena). Even when you do not use them, bind a 256-byte placeholder.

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
| À-trous light (lightA, lightB, F) | fp16 (4-3) | Rebuilt every frame, so errors do not accumulate. 0.698 → 0.691ms |
| State normal and geo | fp16 (4-3) | Rewritten every frame. Engine G-buffers are fp16 too |
| **State light (O, ef, es, es_rgb) and counts (n, N, Nfs, z)** | **fp32** | **The slow mean stalls in fp16** (when 1/Nfs is small, the increment is smaller than the fp16 step). In fp16 the error grew 12 times over 64 frames (4-3, rejected) |
| Network input x_in and tensors | fp16 (fp32 accumulation) | |
| Network output raw | fp32 | |

- **Convert fp32 → fp16 with `half(x)` (round to nearest even). Do not use `f32tof16`: it truncates, even on the
  5070.**
- D3D12 WARP (software implementation) truncates fp32 → fp16. The À-trous light becomes 0.2 to 0.3% darker, and the
  error of the fp16 version grows 10 times (4-4). When you verify on WARP, judge with the fp32 version.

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
| Network output | Non-finite residual → 0; non-finite blend-weight logit → 20 (O = the filter output F) |
| State written (O, ef, es, es_rgb, n, H) | Non-finite → 0 (in fp16 buffers, absolute value capped at 60,000) |
| The own history of the stabilization pass `p8_stab` | Non-finite pixels are dropped (S restarts from O_abs) |

- Finiteness is tested on the bits of the value (all exponent bits set → not finite). `isnan` and `isinf` are not used:
  on Vulkan without `SignedZeroInfNanPreserve`, the driver may assume "no NaN and no infinity" and remove the test.
- The engine does not have to do anything. But the guards only keep things from breaking. An overly bright sample still
  brightens its surroundings even when capped at 60,000 (in the 1e7 example below, about 1,000 pixels change by 10% or
  more at frame 8). Clamping while packing the input (chapter 2) is still recommended.
- Non-finite G-buffer planes (normal, z, motion, ...) are also kept out of the state by the guards on x_in and on the
  network output. But such input is not expected (chapter 2).

**What was checked**
- Normal input: all 10 closed-loop configurations of chapter 9 passed (WARP and lavapipe x32 and prod; 5070 Vulkan
  dbg16 (validation layer) and prod; D3D12 dbg16 (debug layer), x32, prod and root UAV).
  Validation and debug layer errors: 0. Out-of-bounds accesses: 0.
  - Bit-identical to the old shader: WARP x32 (8 scenes × 64 frames).
  - On the 5070, before and after differ by rounding only (relative L1 of O from 5e-6 to 1.3e-4, starting from the first
    frame that uses history). Running the same shader twice is bit-identical, so the driver computes the guarded code in
    a slightly different order (unverified: the places where floating-point operations are fused into fma change). The
    worst relative L1 against the reference is about the same as before (Vulkan agrees to 4 digits in 7 of 8 scenes,
    D3D12 within ±6%. Even Vulkan's most different scene, 63042, goes 4.7e-4 → 5.5e-4, 1/9 of the 5e-3 criterion).
- One broken sample (scene 10048, frame 8, pixel (320, 180); `guard_inject.py`), 5070, D3D12 and Vulkan prod:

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
  56 DWORDs (limit 64).
  - u18 and u19 (stabilization pass) were added on 2026-12-10. The plugin in the Unity project
    (`Assets/NRLive/Plugins/x86_64/nrrr_unity.dll`) is still the earlier 18-UAV build (not rebuilt; the stabilization is
    done by `Stab` in the demo's `NRLiveDemo.compute`).
- Network kernels: [0] constants (`NetParams`), [1] root SRV (weights, t2), [2 to 4] 3 root UAVs
- **No descriptor heaps are used**, so `SetDescriptorHeaps` is not called. The heaps that the engine bound stay bound.
  - Unity does not rebind its own descriptor heaps after a plugin event (even with
    `kUnityD3D12EventConfigFlag_ModifiesCommandBuffersState`). With descriptor tables, the next Unity draw raised D3D12
    debug layer error 708 (4-5). With root descriptors: 0.
  - The time difference is +0.005ms (descriptor tables 1.412 and 1.413ms, root descriptors 1.417 and 1.418ms). The
    standalone closed loop matches in every value.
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

- One descriptor set (20 storage buffers, bindings 0 to 19; 18 and 19 are the stabilization history) + push constants
  (`Params`, 64 bytes)
- The matrix-unit version needs `VK_KHR_cooperative_matrix` (fp16 A and B, fp32 accumulation). The per-layer tile shapes
  were chosen on the 5070 (`--nn-tile-preset 5070`). The full requirement list is in the 2026-12-16 note.
- GPUs without `VK_KHR_cooperative_matrix` run the plain network (`--net plain`) (fp32 agreement checked on lavapipe).
  On Vulkan, layers 7–14 use the 16 × 8 PX 2 tile instead of D3D12's PX 1 tile (see the note at the top; the
  runner's grid and `build_spv.py` follow `DefaultTile(..., vulkan = true)`). 5070: network 0.98 ms (fp16).
- Barriers: a compute → compute memory barrier after every dispatch.

### 7-3. Unity (as run in 4-5, D3D12)

- `nrrr_unity.dll` (`nrrr_unity.cpp`). It records one frame into Unity's D3D12 command list (`IUnityGraphicsD3D12v8`).
- C# side (`NRLive.cs`)
  - `NRRR_Init(dxil folder, weights folder, 640, 360, "prod", 1, inp, out, exp, number of stamps, log)`. The weights
    folder is `weights/` for v1.1 (`WEIGHTS` in `NRLive.cs`) and `<v1.0 weights dir>` for v1.0.
  - (2026-12-16) If the GPU has no native 16-bit shader ops, the plugin replaces "prod" with "x32" and logs it. It needs
    shader model 6.2.
  - Every frame: `CommandBuffer.IssuePluginEventAndData(NRRR_GetEventFunc(), NRRR_EventId(), op)` (op = run one frame,
    tanx, tany)
  - `NRRR_Reset` (state to 0), `NRRR_Shutdown`, `NRRR_GetError`
- The input is built by `Pack` in `NRLive.compute` from HDRP's AOVs and NRTrace's 1spp (no readback).
- NRTrace (DXR) is required, so Unity runs on D3D12 (Unity 6000.3 has no ray tracing on Windows Vulkan).
- Time (5070, median): RAVEN RR 1.42ms, trace 1.56ms, pack 0.068ms, display 0.031ms, total 3.21ms.
- Walkable demo (stage v0, 2026-12-10): `Assets/NRLive/Demo/`. The same pipeline runs every frame in Play mode. Motion
  vectors of moving objects are computed in Pack from each object's previous-frame transform (the same formula as the
  training data).
- HDRP game integration (2026-12-11): `Assets/NRLive/HDRP/` (HDRP custom pass `OpenRRIndirectPass`; scene
  `Assets/Scenes/SampleScene_OpenRR.unity`).
  The 1spp input is clamped relative to the screen exposure (chapter 2; on by default, displayClamp 300). Exporting to a
  game project, scene tracking and automatic light-change detection are in section 7-4.
  - Scene tracking (on by default) finds light changes by itself every frame and rebuilds the tracer's light list. On
    large changes it releases the lock of the display stabilization pass (Stab v3; the same build in the HDRP version
    and in the demo's `NRLiveEngine`). This is called a "kick" (section 7-4). While the camera is still, Stab v3 holds
    changes down hard to suppress screen jitter (the static lock), so **it barely follows changes that are not kicked**
    (U4, switching the sun off: 72% at frame 1, 90% after 63 frames. Dimming to 25% over 48 frames: 16% of the change
    when the dimming ends, and still 29% too bright 48 frames later. With a kick, switching off and on reach 95 to 100%
    at frame 1, and 92% when the dimming ends (RAVEN RR itself: 94%)).
  - With scene tracking off (`trackSceneChanges = false`, the old behaviour), call
    `OpenRRIndirectPass.MarkLightsDirty()` (default kickStab = true) after changing lights.
    Use kickStab = false only for lights that move with the camera (the demo's flashlight); when the camera moves, the
    motion term follows them.
- **When only the shaders changed**: the plugin loads the DXIL at `NRRR_Init` from the dxil folder (`_build/dxil`).
  After editing `passes.slang`, rebuild the DXIL with `build_spv.py --dxil --passes` and reinitialize the plugin (reopen
  Unity, or run the pass's Cleanup → Setup). You do not need to rebuild the DLL.

### 7-4. Unity HDRP: exporting to a game (2026-12-11, for field tests in game production)

This is the form for putting RAVEN RR into an HDRP game project and using it in scenes with moving objects, spawned
objects and changing lights. The content is the same as the HDRP integration in 7-3 (trace, RAVEN RR v1.1, Stab v3,
composite).

**Getting the package**
- Prebuilt: `RAVEN_RR_HDRP_0.1.0.unitypackage` on the Releases page. Contents: `OpenRRIndirectPass.cs`,
  `OpenRRHdrpSetup.cs`, `OpenRRHdrpAssets.cs`, `OpenRRHdrp.compute`, `OpenRRComposite.shader`,
  `OpenRRObjectMotion.shader`, `Resources/OpenRRHdrpAssets.asset` (references to the shaders), the tracer
  (`NRTrace*.raytrace`, `NRTrace*.hlsl`, `NRTraceProxy.shader`), `Plugins/x86_64/nrrr_unity.dll`, the weights
  (`weights.txt`, `weights_fp32.bin`) and the DXIL (production and fp32 variants of the passes, the network, and the
  start-up self-test `st16_*.dxil`) in `Assets/StreamingAssets/OpenRR/{weights,dxil}`. The plugin runs the self-test once
  when it starts with the fp16 variant and switches to the all-fp32 variant if it fails (the variant chosen is in
  `NRRR_GetInfo`).
- From source: copy `unity/Assets/` of this repository into the project (with the `.meta` files), build
  `nrrr_unity.dll` (`-DUNITY_PLUGIN_API`, see the README) into `Assets/NRLive/Plugins/x86_64/`, and copy `weights/`
  and the DXIL build (`passes/_build/dxil`: files ending in `_prod.dxil` or `_x32.dxil`, all `nn_*`, and
  `st16_*.dxil`, the D3D12 start-up self-test) into
  `Assets/StreamingAssets/OpenRR/weights` and `.../dxil`.

**Installing (in the game project)**
1. HDRP (checked with Unity 6000.3, HDRP 17.3), Windows. Set the Player's Graphics API to **D3D12 only** (the tracer
   uses DXR; Unity 6000.3 has no Vulkan ray tracing on Windows).
2. Import the package.
3. Add `OpenRRHdrpSetup` to any GameObject in the scene. When Play starts, it:
   - creates a global custom pass (After Opaque And Sky) and adds `OpenRRIndirectPass` to it (if the scene already has
     one, it uses that)
   - places a volume (priority 10000) that sets HDRP's own indirect light (indirect diffuse, reflections, reflection
     probes, SSR, SSGI) to 0 (so it is not added twice)
   - turns off HDRP ray tracing on the target camera (`targetCamera`, or Camera.main if empty) (D3D12 hung when it ran
     next to RAVEN RR's acceleration structure, 2026-12-11)
     - **This works only during Play.** It has no effect on edit-mode rendering (for example captures that call
       `cam.Render()` from a script), so turn RayTracing off in the camera's HDRP frame settings (turn on
       `customRenderingSettings` and the RayTracing bit of the override mask, and set the value to off). If any volume
       has an HDRP ray-traced effect on (AO, reflections, GI, shadows, recursive, SSS, path tracing), HDRP builds its own
       acceleration structure every frame (2026-12-15: the cause of a GPU hang seen once while porting to another
       project).
     - As a safety net, `OpenRRIndirectPass` skips frames in which HDRP built its own acceleration structure for that
       camera (`skipWhenHdrpRayTracing`, on by default). The console then shows the reason once (example:
       `HDRP builds its own ray tracing acceleration structure for Main Camera (ray-traced AO)`). You can check it with
       `HdrpRayTracing` and `HdrpRayTracingSkips`.
   - F9 (`toggleWithF9`) or `SetOpenRR(false)` switches back to HDRP's own indirect light (for comparison)
   - prints the pass status to the console (`Open RR: OK. RTAS … inst …`, or the reason when files are missing, the API
     is not D3D12, and so on)
4. If `weightsDir` and `dxilDir` are empty, the weights and the DXIL are read from
   `Application.streamingAssetsPath/OpenRR/` (the same in the editor and in builds). If you set an absolute path, that
   path is read instead.

**Scene tracking (`trackSceneChanges`, on by default)**
- Before, the tracer's scene (acceleration structure) and light list were built only once at the start. Moving and
  animated objects stayed at their start positions in the indirect light, and objects spawned, hidden or destroyed later
  were not reflected.
- Now, every frame, renderers (MeshRenderer, SkinnedMeshRenderer) that moved, changed shape, changed visibility or were
  destroyed are applied to the tracer's acceleration structure.
  Every 15 frames (`sceneScanInterval`) and after a scene load, new renderers and lights are picked up. To pick them up
  immediately: `RegisterRenderer(r)`, `RegisterLight(l)`, `RescanScene()`.
- **Objects with `HideFlags.DontSave` are not found automatically** (Unity's `FindObjectsByType` does not return them;
  measured). Register objects and lights that your code creates as DontSave with `RegisterRenderer` and
  `RegisterLight`.
- Motion vectors of moving objects (`objectMotionVectors`, on by default): only objects that moved are redrawn at their
  previous-frame position (skinned meshes with their previous-frame shape) to get the pixel motion.
  Deriving motion from the camera alone shifts the history on moving objects. It is used only on pixels whose depth
  matches the G-buffer (within 2e-4 × depth + 0.5mm).
- Skinned meshes are baked on the CPU every frame (`BakeMesh`). When the shape changes, they are added again as a new
  mesh (baking into the same mesh and calling `UpdateInstanceGeometry` made the 1spp differ from a rebuild by about 230
  pixels, only in the frame of the deformation).
- Spare instances (`spareInstances`, default 256): on Unity 6000.3 D3D12, every time the acceleration structure is built
  with a few more instances than the session's maximum so far, debug layer error 923 appears (the top-level scratch
  area points outside its backing memory). To keep the count unchanged when objects are added, invisible one-triangle
  spares are inserted, and a spare is swapped out when an object is added. When the spares run out, 1024 more are
  added. 0 = no spares.
- Automatic light-change detection: every frame, each light's enabled state, color × intensity, position, direction,
  shape, layer and cookie are compared with the previous frame (exact equality).
  If the enabled state, position, direction, shape, layer or cookie changed, the light list is rebuilt. **When only
  color × intensity changed, only the colors in the list are rewritten in place** (the grid is not rebuilt; since
  2026-12-11; the 1spp is bit-identical to a rebuild). You do not need to call `MarkLightsDirty()` (calling it is fine).
  On the next large change, the Stab v3 lock is released for 8 frames (a kick; the same as `MarkLightsDirty(true)`):
  a light switched on or off, added or destroyed; color × intensity changed by 25% or more since the last kick
  (`lightKickThreshold`, relative to the larger of before and now); a point or spot light moved by 25% or more of its
  range (`lightKickMove`); a directional light rotated by 5° or more (`lightKickAngle`). Small changes do not kick.
  Slowly changing lights (day/night and so on) kick every time the accumulated change exceeds 25%.
- Per-light settings (2026-12-11; static, so you can call them before the pass exists):
  - `OpenRRIndirectPass.SetLightTracerIntensity(light, intensity)`: an intensity used only by the tracer (the on-screen
    direct light keeps `light.intensity`). `float.NaN` clears it.
    If you give a flickering light its average intensity, its indirect light does not flicker, the list is not rebuilt,
    and there are no kicks (this avoids a kick on every flicker, which would make Stab v3 useless).
  - `OpenRRIndirectPass.SetLightKicks(light, false)`: changes of that light do not kick (the list is still updated).
    For example flashlights that move with the camera.
- The light grid (the tracer's list, per 2m cell, of "lights that reach this cell", used to pick lights) is built from a
  flat array in two passes (count, then fill).
  It has the same content as the old per-cell list build (matched with 3,000 lights and 164×31×164 cells), and takes
  53ms instead of 667ms in the editor.
  In areas where the cell count would exceed `maxLightGridCells` (default 2M), the cells grow in steps of 1.25 times
  (the tracer reads the cell size from `_GridMin.w`).
- **Light types (rectangles too, from 2026-12-16)**: the tracer handles directional, point, spot and **rectangle (HDRP
  Rectangle area lights)**.
  Rectangles are handled in `Assets/NRTrace/NRTraceExt.raytrace` (a copy of the original tracer + rectangles + NaN
  guards), and the pass uses it only when the light list contains at least one rectangle.
  Without rectangles it stays the original tracer (bit-identical output). Turning `traceRectLights` (on by default) off
  skips rectangles as before. The asset (`OpenRRHdrpAssets.traceExt`) is added by "Open RR/HDRP: Make Assets".
  - Matched to HDRP: intensity (nits), color, color temperature, size (`areaSize`), one-sided (emits only toward the
    front), range window (as in HDRP's on-screen direct light, one value decided by the distance from the shaded point to
    the nearest point of the rectangle).
    The point on the rectangle is sampled by solid angle when the rectangle looks large and by area when it looks small.
    It fits directly into the existing one-light selection (one shadow ray).
  - Check (`AgentScripts/RectLightCheck.cs`): in a box room, against HDRP's direct light (diffuse AOV), after removing
    the diffuse-model difference described below, the median ratio is 0.98 to 0.99 (point-light control: 0.993). The
    range window and one-sidedness match per pixel on the dark pixels.
  - Not handled: discs (HDRP's on-screen direct light does not draw them either), tubes, rectangle cookies, barn doors
    (disabled by default in HDRP), spot shapes pyramid and box (separate types in HDRP; skipped).
  - Speed: rectangles are heavier than point and spot lights, because light selection also samples a point on the
    rectangle to estimate its brightness (box room with one light, 5070: trace 0.46 → 0.65 to 0.68ms; the copied tracer
    itself costs +0.02ms).
    A station scene (479 rectangle lights from a UE scene; previously approximated with 839 spot lights), player build,
    5070, mean of 13 viewpoints: trace 1.83 → 2.07ms, whole GPU +0.54ms (of which HDRP's own rectangles +0.30), frame
    +0.23ms (2026-12-16, after shrinking the range sampled by solid angle to 1.5 times the diagonal).
  - **HDRP limits the number of area lights per view** (HDRP setting `maxAreaLightsOnScreen`, 64 in this project; HDRP
    counts the lights whose range reaches the view).
    Lights over the limit drop out of HDRP's direct light, and only RAVEN RR's indirect light remains. In the station
    scene, 431 to 479 lights were counted per viewpoint, and with 64 the platform was almost black.
    In scenes with many rectangle lights, raise the HDRP setting, whether or not you use RAVEN RR (HDRP accepted up to
    512; HDRP's direct light gets heavier in scenes with many lights).
- **Diffuse-model difference (all light types)**: the tracer's diffuse is Lambert. HDRP Lit uses Disney diffuse
  (`USE_DIFFUSE_LAMBERT_BRDF` is disabled in `Lit.hlsl`; for area lights, its LTC approximation).
  On rough surfaces (smoothness 0) lit at grazing angles, the tracer's direct light is darker than HDRP's (about 0.6
  times on the box room's ceiling, 0.95 to 0.99 times summed over the screen). The smoother the surface, the smaller the
  difference.
  The tracer's direct light is only a check output. RAVEN RR's indirect light keeps the tracer's model (Lambert).
- **Static merging (`mergeStaticRenderers`, on by default, 2026-12-11)**: MeshRenderers whose `rayTracingMode` is Static
  are merged per cell (`mergeCellSize`, default 64m; the cell that contains the center of the renderer's bounds) into
  one world-space mesh.
  Inside it, there is one submesh and one instance per proxy material (and mask, rendering layer, layer, submesh
  settings and face-orientation settings). The reason: every frame, on the render thread, Unity spends about 0.4µs per
  instance and about 0.7µs per separate Mesh (values fitted from 4 layouts in the field test; 10,000 instances and 360
  meshes cost +5 to 9ms).
  - Cell size trade-off: larger cells mean fewer instances (a lighter render thread), but the boxes overlap more and
    tracing gets slower (one cell for the whole map: tracing 2 to 3 times slower).
    Field test (5070 Ti, bound by the render thread), per frame: no merging 6.5 to 9.7ms, 64m 5.2 to 7.2ms, 128m 4.9 to
    6.6ms. Trace: 0.6 to 1.4, 0.7 to 1.5, 0.9 to 2.0ms.
    Tracing weighs more on slower GPUs, so the default is 64m, where tracing is about the same as without merging. 0 =
    no cells.
  - Merge conditions: the mesh is readable (Read/Write on; meshes created and saved from code have it on by default), has
    normals, the submeshes used are triangles, it is not a skinned mesh, and it is not statically batched.
    Renderers that do not meet them stay individual instances, as before.
  - When a merged object is hidden, shown, moved or destroyed, its cell is rebuilt (a large cell can take hundreds of
    ms; do not make frequently moving objects Static). Building at load time took about 0.1 to 0.8 seconds on the
    field-test maps.
  - Objects with negative scale (mirrored) are inserted with flipped triangle winding (the tracer culls back faces).
  - Extra memory: the merged meshes (position, normal, uv0, 32-bit indices).
  - For field tests, `-orrMergeCell <m>` on the built player's command line changes the cell size (a negative value
    disables merging).
- **Decals (2026-12-11)**: RAVEN RR's G-buffer (1280×720) does not include decals (HDRP's DBuffer is drawn at camera size
  with jitter, so the positions do not match).
  Before, G-buffer drawing forced `DECALS_OFF`, but when the HDRP asset supports decals (Decals on), HDRP strips the
  `DECALS_OFF` variants from builds (`HDRPPreprocessShaders`). So the player could not find the variant, and in projects
  with Strict shader variant matching it drew with the error shader and the indirect light turned magenta (hundreds of
  `variant DECALS_OFF … not found` lines in the field-test player log).
  Now, when decals are supported, it draws with HDRP's variants (`DECALS_3RT` / `DECALS_4RT`) and, only during that
  draw, binds a "no decals" DBuffer (HDRP's clear values, the same 1280×720 as the G-buffer; 0.9 + 3.7 + 1.8MB, or 0.9 +
  3.7MB for 3RT). HDRP rebinds the DBuffer itself before every pass that reads it (G-buffer, forward opaque, debug), and
  transparents use clustered decals, so it is left as it is after this pass. `DecalMode` tells which way it drew
  (`off` / `neutral 3RT` / `neutral 4RT`).
- For field tests, `-orrStatsEvery <frames>` on the player's command line logs, every that many frames, the light list
  rebuilds, the color rewrites, the kicks from light monitoring, the decal handling and the GPU times.
- `DecalMode`, `LastLightChange` ("light name: what changed"), `LightRebuilds`, `LightRecolours`, `LightBuildMs`,
  `LightKicks`, `TrackedRenderers`, `MergedRenderers`, `MergedMeshes`, `MergedInstances`, `MergeRebuilds`,
  `MergeCpuMs`, `MovedObjects`, `SpareLeft` and `TrackCpuMs` show what is happening (for example, a light that flickers
  every frame makes `LightRecolours` grow every frame). `SceneSummary` shows the number of merged renderers and
  instances.

**Measurements (2026-12-11, `AgentScripts/HdrpTrackCheck.cs`, batch mode, with the D3D12 debug layer)**
- Static scene (SampleScene_OpenRR, 426 renderers, 101 lights): with tracking on and off, RAVEN RR's output and input are
  bit-identical. Tracking costs 0.355ms of CPU time per frame (including baking one skinned mesh every frame and the
  rescan every 15 frames).
- Motion vectors of moving objects: on a moving box and on a skinned box, the largest difference from the analytic
  motion is 0.0015 pixels (0 pixels over 0.05 pixels). With the camera both still and moving.
- 1spp (same random numbers) with the acceleration structure updated every frame vs. rebuilt from the same state: 0
  differing pixels for move, rotate, move and return, deform (once, twice), hide, show, show via rescan, show via
  registration and destroy. The old behaviour with tracking off (objects moved after the start) differs in 2,336 pixels.
- Lights: a new light comes in at the rescan and kicks. Intensity × 1.15 three times: no kick on the 1st and 2nd (13%,
  24%), a kick on the 3rd (34%). Switching on, switching off, hiding, showing and destroying kick. A move of 10% of the
  range does not kick; moving it a further 30% (40% in total) kicks.
  - 2026-12-11: intensity-only changes cause 0 rebuilds and 1 color rewrite (the same for setting and clearing
    `SetLightTracerIntensity`). 1spp from the rewritten list vs. the rebuilt list: 0 differing pixels.
    A light with `SetLightKicks(false)`: 0 kicks for intensity × 3, off and on. After setting it back to `true`, it
    kicks.
  - Grid (`HdrpTrackCheck.GridCheck`): with 3,000 random point and spot lights (300m square, range 2 to 16m), 0 cell
    ranges and 0 indices (out of 2.68 million) differ from the old build. The rewritten list and the rebuilt list differ
    in 0 values.
- Static merging (all renderers in the scene temporarily set to Static, plus a box with negative scale; 41 → 4 meshes
  and 7 instances, 10.9ms):
  merging off vs. on, 1spp with the same random numbers: relative L1 2.1e-4 (11,540 pixels differ slightly, because
  rounding of the vertices converted to world space moves hit points slightly); difference of the sum of the 16-frame
  mean: −2.2e-5. On the negative box, 29 of 3,488 pixels differ (no visible difference from the winding handling; the
  winding itself was not checked directly).
  Hiding, showing, moving and destroying a merged box: 0 differing pixels between the per-frame update and a rebuild.
- Field test in a game (2026-12-11, 4 procedurally generated maps, 360 tiles, 7,900 to 10,400 instances, 1,250 to 2,760
  lights, RTX 5070 Ti, 1920×1080):
  frame 8.1 to 11.7ms → 5.1 to 6.9ms (without RAVEN RR: 3.0 to 3.8ms). The scene with all flickering lights on timed out
  (about 1.4 seconds per frame) → 5.8 to 7.1ms.
  Trace time is about the same (0.65 to 1.40 → 0.71 to 1.46ms).
  - Next (fix2): the game's light script gives the flickering lights their average intensity (0.658 times the on
    intensity) through `SetLightTracerIntensity`. In the 4 scenes with all flickering lights on, there were 0 color
    rewrites and 0 kicks over 2,500 frames (before: a rewrite and a kick on every flicker).
    In a player with decals on: 0 `not found` lines in the log and 0 magenta pixels on screen (the earlier build with
    decals on: up to 50% of each image). The frame time, measured alternately against the previous player, is within
    ±0.1ms.
- Decals (`AgentScripts/HdrpDecalCheck.cs`, HDRP asset with decals, 4RT): from a fixed viewpoint, draw without decals and
  with a red decal (6×6m) on the floor.
  The decal changes HDRP's image (up to 117 to 139/255), but does not change RAVEN RR's G-buffer (normal and depth,
  albedo, f0), the tracer output or the final output (0 differing values).
  The old method (forced `DECALS_OFF`) and the new method (4RT + "no decals" DBuffer), drawn in separate processes, give
  bit-identical G-buffer, trace and output (with and without the decal).
  The difference in HDRP's image (up to 14/255) is smaller than drawing the same code twice (up to 127/255) and comes
  from HDRP's temporal state. Debug layer errors 0 and warnings 0 during the test.
- Debug layer: 0 errors during the tests (the 65 errors before the tests are HDRP's own startup errors 1422 and 538).
  0 nvlddmkm events (NVIDIA driver reset events in the Windows event log).
- Export to another project: in a new HDRP project (template hdrp-blank, HDRP 17.3.0), the package was imported and
  `OpenRRHdrpSetup` added. Status OK, 0 non-finite values in the output, 0 debug layer errors.
  In a small room (red and green walls) color bleeding appears, and the toggle (the F9 equivalent) returns to HDRP's own
  image. Time (that room: trace 0.59ms, RAVEN RR 1.42ms, Stab 0.11ms, total 2.17ms).
- Player build (Windows, D3D12, same room): the build contains the weights and the 55 DXIL files (StreamingAssets) and
  `nrrr_unity.dll`. On an RTX 5070 Ti, the status is OK from frame 2.
  GPU time: trace 0.43ms, RAVEN RR 1.20ms, Stab 0.09ms, total 1.76ms. Mean frame 4.17ms (1280×720 window). The toggle
  returns to HDRP's own image. nvlddmkm 0.
  The first launch only took 28 seconds to finish (12 seconds the second time; shader cache creation (unverified)).

**Limits (things to watch in field tests)**
- Material changes at run time (color, texture, emission strength) are not tracked. The tracer keeps the values it read
  at the start (to apply a change, recreate the pass: disable `OpenRRHdrpSetup` and enable it again).
- Vertex animation in shaders (swaying grass or flags, vertex displacement) is not tracked. The tracer sees the original
  mesh shape.
- Terrain, particles, VFX Graph and decals are not traced (only MeshRenderer and SkinnedMeshRenderer). Renderers whose
  `rayTracingMode` is Off, and LOD 1 and beyond, are not included.
- Only one camera (`targetCamera`, or Camera.main if empty). Split-screen and minimap cameras are not covered.
- Skinned meshes are baked on the CPU every frame. Many of them increase CPU time (the time per mesh is not measured
  yet).
- Newly spawned objects are missing from the indirect light for up to 15 frames, until the rescan (immediately with
  `RegisterRenderer`).
- Lights that move with the camera (flashlights) also kick every time they move 25% of their range. To stop that, use
  `SetLightKicks(light, false)`.
- Decals do not enter RAVEN RR's G-buffer. The indirect light is computed with the albedo and normals of the surface under
  the decal and then composited (HDRP's direct light does show the decal).
  In dark places lit mainly by indirect light, decal colors can look faded. To include decals, you would have to draw
  your own DBuffer matched to the 1280×720 G-buffer (not done yet).
- The 640×360 internal resolution, the two components diffuse + specular (no transmission), and the known limits of
  v1.1 (chapter 10) still apply.

---

## 8. Vulkan or D3D12

- **Vulkan engines (Godot 4.x on Vulkan, custom Vulkan renderers)**: use the matrix-unit version. 0.691ms on the 5070
  (the only form that meets the 0.7ms target).
  - Matrix units exist on NVIDIA Turing and later, AMD RX 7000 and Intel Arc (speed on real hardware not measured).
    Whether a given GPU meets every requirement of the cm network is checked at run time (see the 2026-12-16 note).
- **D3D12 engines (Unity HDRP with DXR, UE, and so on)**: currently the plain version, 1.42ms.
  - Matrix operations on D3D12 still need the preview Agility SDK and developer mode, so they cannot be shipped (step
    4-0, 2026-12-06). Once they are in a release version, the next step is to port the Vulkan cm kernels to D3D12.
  - The DXIL is built from the same Slang source, so the passes give the same answers as on Vulkan (in M4, both
    reproduced M3).
- If both D3D12 and Vulkan are available on the same GPU, Vulkan is about 2 times faster (the difference is almost all
  in the NN: 0.31ms vs. 1.02ms).

---

## 9. How to verify after integrating

1. **Standalone closed loop**: run a 64-frame closed loop on the reference data (v1.1: `<reference data>`; v1.0:
   `<v1.0 reference data>`; only the scenes cleared for this use. Do not use the frozen benchmark data (the M4 and M5
   sets)). Use the weights in the same folder as the reference data (the reference `ref.bin` was made with those
   weights).
   - `pass_run.exe --loop --net cm ...` (Vulkan), `pass_run_d3d12.exe --loop --net plain --root-uav ...` (D3D12)
   - Simplest: let the runners choose, e.g. `pass_run.exe --loop --allow-gpu --device auto --variant auto --net auto
     --nn-tile-preset 5070 --nn-alias --ref <reference data> --scene <scene>` and the same flags (without
     `--nn-tile-preset`, with `--root-uav`) for `pass_run_d3d12.exe`. Add `--probe` first to see what they will choose.
   - The runners refuse a GPU unless `--allow-gpu` is given (new kernels are meant to run on a software implementation
     first), and the checking variants `dbg` / `dbg16` need the validation layer (`--validation` on Vulkan, `--debug` on
     D3D12).
   - Unity: `NRLive.PluginLoop("<reference data>", "<scene>", 64, <output json>)` (runs the plugin through Unity's
     command list)
   - Criteria: relative L1 of O at most 5e-3 on every frame (fp16 versions), frame 64 ÷ frame 16 at most 1.5 (waived if
     frame 64 is at most 5e-4), 0 non-finite values, brightness difference within 0.5%.
2. **Check the engine input**: compare the 18 planes your engine packed with the reference `inputs.bin` of the same
   scene (the channels that come from the G-buffer should match to fp16 precision).
3. **Safety**: run new kernels first under the validation layers (Vulkan validation; D3D12 debug layer and GPU-based
   validation), starting with 1 frame. Check for `nvlddmkm` events (NVIDIA driver resets in the Windows event log).
4. **Display stabilization pass** (if you use it): adding `--stab --dump-stab <dir>` to the closed loop writes O_abs,
   α, v, the motion and S for every frame.
   `adaptive_spp.py stabcheck <dir>/<scene>` computes the offline S1m (`stab_step`) from the same input and compares.
   The whole procedure is in `v11_stab_runner.sh` (cpu, gpu, time).
5. **Safeguards** (section 6-1, after changing the shaders): `guard_inject.py <reference> <output> <scene>` makes a copy
   of the reference with a single broken pixel (specular 1e7 × s, and diffuse NaN). Run the closed loop with
   `--dump-o` and check that there are 0 non-finite pixels (`guard_compare.py inject`). For identity on normal input,
   use `guard_compare.py ident` (compares O of the old and the new shaders bit for bit).
   The whole procedure is in `v11_guard_checks.sh` (loops, ident, inject, time, det, compare).

---

## 10. Known limits (release 0.1.0 = model v1.1, 2026-12-10; carried over to model v1.2)

v1.1 is a model retrained to improve light switching and moving objects with game-engine (Unity) input. When it was
adopted, it met 3 of the plan's 5 completion criteria (speed, the shader closed loop with the new weights, the M5
report), and **2 were not reached**. The following points are stated openly and carried over to v1.2 as items to fix.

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
4. Speed 0.6ms (now Vulkan 0.694ms; the 0.7ms cap is met). D3D12 stays on the plain version, 1.42ms, until matrix
   units can be shipped there
5. Carried over from Phase 3: real hitT is not used (the model does not use it)

**Where it loses to NRD (v1.1, as of 2026-12-10)**

The main comparison is NRD REBLUR (on the frozen benchmark RAVEN RR beats RELAX in almost everything except speed;
the reading-room case below is an exception). Numbers come from M5 (frozen
benchmark, report only), comparisons in the demo, and the speed benchmark.
Decisions for fixes in v1.2 are made on U4, U5 and the Blender selection data, not on the frozen benchmark.

- **Structural, unavoidable (as long as an NN is used)**
  - Speed: the NN alone takes 0.313ms (Vulkan, 4.15 GMAC), more than REBLUR's whole 0.255ms. Even at the 0.6ms target,
    about 2.4 times REBLUR remains.
    The non-NN passes (5 À-trous passes, assemble, blend) take 0.38ms and have room to be trimmed (unverified).
  - The NN's share of VRAM: the network tensors (xin, 10.55MB) and the weights (1.3MB), about 12MB, have no counterpart
    in NRD. The rest (the state, 39MB, and so on) is a design choice and could be reduced (unverified) (but the state
    light and counts need fp32: chapter 5).
  - D3D12's 1.42ms: this is not RAVEN RR's structure but the API situation (matrix units cannot be shipped on D3D12).
    Once they can, it is expected to approach the Vulkan version (unverified).
- **Trade-offs (they cannot be zero, but you can choose where to put them)**
  - Frame-to-frame stability: at 1spp, the more you trust the current frame, the faster and more correctly you follow
    light changes, and the more the image jitters between frames.
    REBLUR jitters less but loses on correctness (demo: difference to the previous frame 0.06 vs. 0.12 for v1.1;
    difference to the reference 5.9 vs. 4.2. In M5, REBLUR's specular is 13 to 19% too dark.
    At the first frame of the light switch in seq_light, REBLUR is better; after things settle, v1.1 is better). v1.0
    jitters less than v1.1 on average and is slightly less correct.
    Adding rays (without training) does not change much: 2spp over the whole screen reduces jitter by 14 to 21% and the
    difference to the reference by 2 to 6%. Adding rays only to pixels with a short history does not reduce the jitter
    of settled pixels.
    Most of the jitter comes from the change detection reacting to 1spp noise even in static scenes, which lifts the
    cap on the blend weight. Putting a display stabilization pass after RAVEN RR (a separate history that is not fed back
    into RAVEN RR's state, clamped to the 5×5 range of the current output) brings the jitter at the demo viewpoints to
    REBLUR's level or below without training, while the difference to the reference grows by only 0.6 to 3%.
    It is in the Unity demo (`Stab` in `Assets/NRLive/Demo/NRLiveDemo.compute`; it uses RAVEN RR's a and v; +0.048ms on
    the 5070 at 640×360). It is also in the standalone runners (`p8_stab` in `passes.slang`, `--stab`; chapters 3 to 5;
    D3D12 +0.030ms, Vulkan +0.034ms, VRAM +12.30MB. With the stabilization pass, Vulkan takes 0.723ms, over the 0.7ms
    cap).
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
    Adding it as an input is expected to reduce this (unverified) (more input makes it slower).
  - Fine dark gaps with a still camera (found 2026-12-17 in a showcase scene: a reading room full of bookshelves, with a
    gallery railing of thin balusters): RAVEN RR keeps blurring the indirect light spatially even where a pixel has a long
    history, so gaps and thin objects a few pixels wide take light from their surroundings. In the final picture
    (1280×720 with direct light, TAA, FSR 1 to 1920×1080) the railing's balusters glow evenly, where the reference and
    NRD RELAX / REBLUR keep them dark with only their edges lit. With the camera held still, the mean luma error against
    the reference over 4×4 blocks (0 to 255) was 4.40 for RAVEN RR vs. 2.73 for RELAX and 4.43 for REBLUR (a plain
    64-frame average of the 1-spp input: 2.41). Averaging RAVEN RR's output over 16 frames barely changes it (4.27 to
    4.24), so it is a bias, not noise; RELAX shrinks its blur as the history grows. In scenes like this RELAX is closer
    to the reference. Planned for v1.2 (needs retraining): give the network an input accumulated along the history, so
    it can rely on it where the history is long, and add training scenes with many small occluders.
- **Cause not yet known**
  - The seq_light diffuse error (0.0573 vs. 0.0538; v1.0 0.0607) and the image PSNR in the lit-window scene (38.69 vs.
    39.62dB; v1.0 also 38.73).
    Possibly REBLUR's strong blur has an advantage on wide, smooth, bright surfaces (unverified), or it is the limit of
    the model size set by the speed budget (unverified). Not yet separated.

**Other limits (unchanged from v1.0)**
- Resolutions other than 640×360, and Intel Arc discrete GPUs, are not verified. On the AMD RX 9060 XT a frame takes 1.19 ms with
  Vulkan matrix units and 3.38 ms with D3D12 plain compute (its network alone 2.66 ms); on the RTX 3060 Laptop 1.51 ms and
  3.46 ms (network 2.36 ms). Use Vulkan where the engine allows it. The Intel integrated GPU of a Core Ultra 7 155U
  (15 W class, no matrix units) gives correct output at 25.3 ms (D3D12) and 26.6 ms (Vulkan): not real-time.
- Indirect light in dark rooms: clamping overly bright 1spp samples (chapter 2, recommended) removes the indirect light
  carried by rare bright paths. The darker the room, the larger the loss
  (Unity HDRP Room 3: visible diffuse 0.42 to 0.69 times the reference). To fix it, reduce the sample noise itself
  (tracing that aims at emissive surfaces and nearby lights), or train RAVEN RR to handle unclamped input (a v1.2
  candidate).
- Unity's capture pipeline (`NRTrace.cs`) rounds the camera pose to 7 digits before passing it to the tracer. The
  per-frame pipeline (`NRLive.cs`) does not round. So the capture and the per-frame 1spp differ by a relative L1 of about
  2e-4 (both are correct inputs; the capture pipeline is not changed).
