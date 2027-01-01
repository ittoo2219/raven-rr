# RAVEN RR

**Real-time Any-Vendor Efficient Neural Ray Reconstruction** — 0.1.1 preview

`Apache-2.0` · `Vulkan 1.3 / D3D12` · `pure compute shaders` · `Unity HDRP plugin` · `0.69 ms on an RTX 5070 at 640×360`

**Versions.** This is release 0.1.1: fixes to 0.1.0 with the same network ([what changed](CHANGELOG.md); in Unity projects with
Adaptive Probe Volumes the diffuse indirect light gets brighter, because 0.1.0 showed about half of it). Until 1.0, inputs, file
formats and the API may change between releases without a compatibility promise. It ships the network called **model v1.1** in the guide and the results
below (v1.0, v1.1, v1.2 name generations of the trained model, not releases; model v1.0 was never released).

![The same 1 spp input denoised by NRD REBLUR and by RAVEN RR, next to the input and a converged reference](docs/media/compare_still.jpg)

<sub>Camera still, so this shows accuracy and noise, not RAVEN RR's main strength (light changes; see Quality below). With the camera still, REBLUR flickers less.</sub>

RAVEN RR turns a **1-sample-per-pixel ray-traced image** into **clean indirect lighting** in real time, on any GPU vendor,
with a small neural network that needs **no per-scene training**. It is meant as an open, lightweight alternative to
vendor-locked ray reconstruction, for engines that ray-trace diffuse and specular indirect light at low sample counts.

RAVEN RR was developed under the working name *Open RR*. Code identifiers (`OpenRR*`, `NRRR_*`), folder names
and log messages still use that name.

| | |
|---|---|
| **In** | 1 spp diffuse and specular radiance (demodulated, **without the direct light of lamps and the sun**), normals, roughness, depth, coverage, motion vectors, albedo — the same kind of inputs NRD and DLSS Ray Reconstruction take. Specular reflectance is not an input: the engine divides the light by it before and multiplies it back after |
| **Out** | Denoised, demodulated diffuse and specular indirect radiance at 640×360. The engine enlarges it guided by depth and normals, multiplies the surface colors back and adds its own direct light (guide, section 3-1) |
| **Training** | Zero-shot: trained once on procedural scenes, not retrained per game or per scene |
| **Runs on** | Slang → SPIR-V / DXIL. No ONNX, no CUDA, no vendor SDK |
| **Status** | Preview: it works and is measured, but the model and the interfaces may still change |

![One frame of RAVEN RR: engine input, exposure, five edge-aware filter passes, assemble with history, the network, blend; GPU time drawn to scale](docs/media/pipeline.png)

## Performance (640×360, the network runs at half of a 720p internal resolution)

| RTX 5070 | Vulkan, matrix units | Vulkan, plain compute | D3D12, plain compute |
|---|---|---|---|
| Whole frame (all passes + network) | **0.69 ms** | 1.38 ms | 1.40 to 1.42 ms |
| Network only | 0.31 ms | 0.98 ms | 1.02 ms |
| GPU memory owned by RAVEN RR | 62 MB | about 90 MB (calculated) | 63 MB |

Other GPUs, from the GPU check (whole frame / network only):

| GPU | Vulkan (matrix units where offered) | D3D12, plain compute |
|---|---|---|
| AMD RX 9060 XT | **1.19 ms** / 0.47 ms | 3.38 ms / 2.66 ms |
| NVIDIA RTX 3060 Laptop | **1.51 ms** / 0.59 ms | 3.46 ms / 2.36 ms |
| Intel Graphics (Core Ultra 7 155U, integrated) | 26.6 ms (plain compute: no matrix units) | 25.3 ms / 18.2 ms |

- All three passed on D3D12 and Vulkan with the automatic choices and no manual fixes (64 frames; worst error against the
  PyTorch model 0.0019 / 0.00022 on the RX 9060 XT, 0.00020 / 0.00022 on the RTX 3060 Laptop and 0.00020 / 0.00020 on
  the Intel integrated GPU, D3D12 / Vulkan; limit 0.005). On the laptop, which also has an Intel integrated GPU, the NVIDIA GPU was picked automatically.
- The plain-compute network is much slower than the matrix-unit one on these GPUs; use Vulkan where your engine allows
  it. Making the D3D12 version faster is planned. The Intel result is a low-power (15 W class) integrated GPU: it shows
  the output is right on Intel, not real-time speed. Intel Arc discrete GPUs: not verified.
- The plain Vulkan version needs more memory because the network of the stand-alone runner does not share memory with the
  other passes there.
- The matrix-unit version uses `VK_KHR_cooperative_matrix` (fp16 inputs, fp32 accumulation). The runners query the
  device and pick the fastest version it can run; GPUs without matrix units get the plain compute version (fp16, or
  fp32 on GPUs without native 16-bit shader operations). `--probe` prints what the device offers and what was chosen.
- For reference, NRD REBLUR takes about 0.26 ms and RELAX 0.34 ms on the same GPU and resolution. RAVEN RR is slower;
  it is meant to win on correctness when lighting changes (see below).

## Quality in short

On a frozen Unity HDRP benchmark (three 64-frame sequences in **one and the same hall**: a moving camera, changing lights,
a moving object), RAVEN RR (model v1.1) beats NRD RELAX on nearly every measure. Compared with NRD REBLUR, its picture is
closer to the reference (FLIP 0.161–0.164 against 0.169–0.190, PSNR 0.03–0.29 dB higher, and REBLUR's specular is 13–19%
too dark there), but REBLUR has less diffuse error in the sequence with changing lights, and it flickers less. In four
light switches in other Unity rooms (which we also used to choose the model), REBLUR's difference to the reference at the
moment of the switch was 1.8 to 4.2 times RAVEN RR's. The reference comes from our own path tracer with a limited number of
bounces (4096 samples per pixel on the benchmark), so it is darker than a path tracer without that limit. NRD results use
NRD v4.18 with its default settings on the same inputs; without its firefly filter REBLUR could be level or ahead in PSNR
(guide, chapter 10). Ray reconstruction from GPU vendors has not been compared.

An optional display stabilizer pass (+0.03 ms) brought the frame-to-frame change below REBLUR's at three still viewpoints
of a demo room, with 0.6–3% more error. The Unity package uses a different, stronger stabilizer, so its picture is steadier
than these numbers and follows unannounced light changes more slowly.

What the network adds: with its output switched off, the same filter and history have 1.5 to 3.6 times the error in the
indirect light (two sets of Unity test sequences).

Details, how the numbers were made and the cases where RAVEN RR loses are in the
[integration guide](docs/INTEGRATION_GUIDE.md), chapter 10. One of them: in a scene full of thin occluders seen by a still
camera, RELAX is closer to the reference (see Known limits).

## What is in this repository

| Folder | Contents |
|---|---|
| `passes/` | The RAVEN RR passes (`passes.slang`), the shader build script (`build_spv.py`), the stand-alone runners for Vulkan (`pass_run.cpp`) and D3D12 (`pass_run_d3d12.cpp`), the shared host code, and the Unity native plugin (`nrrr_unity.cpp`) |
| `nn/` | The network kernels: matrix units (`nn_conv_cm.slang`), plain compute (`nn_conv.slang`, `nn_conv_nosmem.slang`), the layer table (`nn_net.h`) |
| `weights/` | The model v1.1 weights (`weights_fp16.bin` 1.4 MB, `weights_fp32.bin` 2.8 MB; `weights.txt` / `weights.json`: layer names, shapes, offsets). In PyTorch's order; the kernels need another order (guide, section 4-1) |
| `unity/Assets/` | The Unity HDRP integration: a custom pass and a DXR 1-spp tracer |
| `kit/` | The GPU check (`run_check.bat`) used with the prebuilt runners |
| `docs/` | The [integration guide](docs/INTEGRATION_GUIDE.md): inputs, outputs, passes, memory, D3D12 and Vulkan bindings, verification, known limits |

## Getting started

1. **Check your GPU (no build, no engine)**: download `raven_rr_check_0.1.1.zip` from the Releases page, unpack it and run
   `run_check.bat`. It runs a 64-frame closed loop on a stored scene with both runners (D3D12 and Vulkan), compares
   every frame with the outputs of the PyTorch model, says PASS or FAIL for each, and writes a `results_<date>.zip` of
   plain text (no PC or user names). Results from GPUs that are not in the table above are welcome as an issue.
2. **Build from source** (Windows; the Vulkan runner also builds on Linux):
   - Shaders: Slang 2026.23.1 (`slangc` on `PATH`, or `SLANGC=<path to slangc>`). `py passes/build_spv.py` builds all
     SPIR-V (the passes, the plain and the matrix-unit network); `spirv-val` of the Vulkan SDK checks it if it is there.
     `py passes/build_spv.py --dxil` builds the DXIL and needs DXC 1.10.2611 (`DXC_DIR=<folder with dxcompiler.dll and
     dxil.dll>`).
   - Runners (CMake 3.20 or newer; the Vulkan runner needs the Vulkan SDK, without it only the D3D12 one is built):
     `cmake -S passes -B passes/_build -G "Visual Studio 17 2022"`, then `cmake --build passes/_build --config Release`. Add `-DUNITY_PLUGIN_API=<Unity>/Editor/Data/PluginAPI` to also
     build the Unity plugin.
   - Reference data: `raven_rr_ref_0.1.1.zip` from the Releases page (the weights and one 64-frame scene; 720 MB, 1.8 GB
     unpacked into `ref/`). Then, for example,
     `pass_run --loop --scene 810001 --device auto --variant auto --net auto --nn-alias --allow-gpu --ref ref`
     (`--nn-alias`: the network's tensors share the passes' memory, the 62 MB of the table above).
3. **Integrate into an engine**: read the [integration guide](docs/INTEGRATION_GUIDE.md).
4. **Unity HDRP** (Unity 6000.3, HDRP 17.3, Windows, D3D12): import `RAVEN_RR_HDRP_0.1.1.unitypackage` from the Releases
   page and add `OpenRRHdrpSetup` to a GameObject (guide chapter 7-4). The sources are in `unity/Assets/`.

## Requirements

- **Hardware ray tracing in your renderer.** RAVEN RR itself is compute only, but it reconstructs the output of a
  1-spp ray tracer, which in practice means DXR or Vulkan ray tracing (the Unity integration uses DXR).
- Vulkan 1.3 (matrix-unit version: `VK_KHR_cooperative_matrix` with a 16×16×16 fp16 shape and subgroup size 32,
  fixed through subgroup size control where the default differs), or D3D12 with shader model 6.2.
  fp16 is used where the device has native 16-bit shader operations, fp32 otherwise. On D3D12 a self-test at start-up also
  decides whether fp16 is safe with the way the Unity plugin binds its buffers (guide, section 7-1).
- Verified: NVIDIA RTX 5070 / 5070 Ti / 3060 Laptop, AMD RX 9060 XT, Intel integrated graphics (Core Ultra 7 155U, correct
  but slow); software implementations (WARP, lavapipe) for correctness. Intel Arc discrete GPUs: not verified.

## Known limits (0.1.1, model v1.1)

- Only 640×360 works: the sizes of the network are fixed in this version.
- The direct light of lamps and the sun must stay out of the input (guide, section 2-1). With it, shadow edges break: in
  five test rooms the error of the picture was 37 times as large.
- Specular on some synthetic scenes is worse than the earlier model v1.0 (not released), the first frame after a light turns on while the camera moves
  can be off by up to 25%, and recovery after a light turns off takes about 7 frames.
- It does not use ray hit distance yet; camera-motion specular is slightly less stable than NRD's.
- Delays are counted in frames, not in seconds: at 30 fps they last twice as long as at 60 fps (guide, section 4-2).
- Mirrors are not tested. Behind glass the error is larger: the hall of the benchmark has glass boxes with plants in 26 to
  35% of the picture, and the numbers above include them (guide, chapter 10).
- Dark rooms lose some indirect light when very bright 1-spp samples are clamped (recommended setting).
- With a still camera, fine dark gaps a few pixels wide are filled with light from their surroundings: for example, the
  thin balusters of a railing glow evenly instead of staying dark with lit edges. In scenes full of such small occluders,
  NRD RELAX is closer to the reference (guide chapter 10).
- On Vulkan, the plain compute version uses a different tile shape for its small layers than on D3D12: the D3D12 tiles
  ended in a device loss on an RTX 5070 under Vulkan (cause unknown). A slower kernel without shared memory
  (`nn/nn_conv_nosmem.slang`) is kept as a fallback.
- Unity: a game player built with HDRP sometimes crashed on quit in one test game (an access violation in
  `D3D12Core.dll` during Unity's own shutdown, after all output had been written; 3 of 18 quits on long runs). The
  native plugin was not on the crashing call stack, and 60 shorter quits (30 with RAVEN RR, 30 without) did not
  crash. Whether RAVEN RR plays any part is not known yet.

## Training data

The network was trained from scratch on procedurally generated scenes rendered with Blender Cycles and Unity. Some of
the textures in those scenes were generated with Krea 2 (Krea 2 Community License). The weights contain no part of
Krea 2, and neither the generated textures nor Krea 2 are distributed here. RAVEN RR is not affiliated with or endorsed
by Krea. The training code is not part of this preview.

## License

Apache-2.0, for the code and the model weights ([LICENSE](LICENSE), [NOTICE](NOTICE)). The Slang compiler is not
included; install it from its official releases.

## 日本語

RAVEN RR は、1 画素 1 サンプルのレイトレースの結果から、ノイズのない間接光（拡散・鏡面）をリアルタイムに作り直す、
オープンで軽い AI のレイ再構成です。どのメーカーの GPU でも、シーンごとの学習なしで動くことを目指しています。
プレビュー版です（モデルとインターフェースはまだ変わることがあります）。入力には、灯りや太陽の直接光を入れないで
ください（説明書の 2-1）。詳しい説明は英語の
[組み込みの説明書](docs/INTEGRATION_GUIDE.md) にあります。
