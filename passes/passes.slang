// Open RR Phase 4-2 (2026-12-06): the per-frame passes of the 3-B2 final model other than the network (P0-P4, P6, P7 of
// docs/OPENRR_PHASE4_PLAN.md) as compute shaders (Vulkan first; the same source for D3D12 in 4-4).
//
// The definitions are those of the engine reference (the reference exporter of the training code (not published) engine_loop):
//   nr/p2/model.py     frame_pre_a24, valid_mask_nrm, aux_fsp_b4 (FSp only; B4 is not used by the rule), aux_es_rgb_dh
//                      (_box_mean_rep), blend_fn ("residual"), the rule and the next state of engine_loop
//   nr/p2/features.py  atrous_light, static_inputs (layout A24, depth D0@33.2), history_inputs_a24 (h_fallback_f)
//   nr/baselines.py    svgf_spatial with SVGF_TUNED (5 passes, sigma_n 4, sigma_z 1, no luminance term, eps_z 0.1)
//   scripts/temporal_eval.py valid_mask; p4_ref_export.pixel_warp (bilinear in pixel coordinates, zero outside)
//   p4_ref_export.engine_stats (P0)
// Everything is fp32 except the network input x_in (NHWC fp16, or fp32 with XIN_F32 for the checks), with LT16 (4-3 speed,
// the variants prod and dbg16) the A-trous light (lightA, lightB, so F; "TL") in fp16, and with ST16 (the variant sall: 4-3,
// 2026-12-07, rejected: the slow averages O, es, es_rgb stall in fp16 and the loop's error grows 12x in 64 frames) also the
// "T16" buffers: the A-trous light (lightA, lightB, so F), the light-like
// planes of the state (stPrev, stNext) and H, v (hv) in fp16. The counts n, N, Nfs and z of the state stay
// fp32 (stPrevS, stNextS), as do the engine's inputs, the statistics, the depth gradient and FSp. With NH16 (4-3 VRAM, the
// variants prod and dbg16) or ST16 the state's normal and geometry (stPrevH, stNextH; "TN": rewritten every frame, not an
// average, and fp16 at the source in the engine's G-buffer) are fp16. With ST16 the state's light
// (O, ef, es, es_rgb) is kept divided by the exposure s of the frame that wrote it (fp16 has no room for absolute radiance in
// physical units; stat holds that s for the next frame), otherwise it is the absolute value as in the reference.
//
// One descriptor set for every pass (storage buffers, planar fp32 [channel][y][x] unless noted):
//   0 inp     the engine's inputs of the frame, 18 planes: 1 spp diffuse 3 + glossy 3 (linear, absolute), albedo 3 (linear;
//             only its luminance is used), roughness, metallic (kept in the layout, read by no pass), normal 3 (view space),
//             z (camera axis), coverage, motion 2 (pixels; the previous frame's pixel of (x, y) is (x + dx, y + dy); 0 means
//             "the same place", not "no history": to drop a pixel's history point it outside the frame, for all see flags 32)
//   1 stat    [0] s (exposure scale), [1] depth mean, [2] exposure before k, [3] geometry pixels; [4 + 4 g ..] P0 partials;
//             [statPrev()] the s of the frame that wrote the state (written by p7_blend, read by p3_assemble; ST16 only)
//   2 guide   2 planes: the depth gradient x, y (written by the 1st A-trous pass; P1 is inside p2_atrous)
//   3 lightA, 4 lightB   (TL) 6 planes each: the A-trous ping-pong (the 1st pass reads the 1 spp of inp); after the 5th
//             pass F (exposure-normalised) is in lightB
//   5 stPrev, 6 stNext   (T16) 16 planes of the state across frames: O 6, ef 2, es 2, es_rgb 6
//   13 stPrevS, 14 stNextS   (fp32) 4 planes of the state: n, N, z, Nfs
//   16 stPrevH, 17 stNextH   (TN) 4 planes of the state: normal 3, geo (the reference's state_in is the 24 planes
//             O_abs 6, n, N, geo, z, normal 3, ef 2, es 2, Nfs, es_rgb 6; pass_run splits and joins them)
//             4-3 VRAM: "prev" and "next" are two regions used in turn (ping-pong, no copy); the previous one is dead once
//             p3_assemble has read it, and the network's output raw (and its first tensor) lives there until p7_blend
//   7 xin     the network input, NHWC 24 ch (static 15 + history 9); guide and lightA (dead after P2) share its memory, as
//             do the network's tensors after its first layer
//   8 work    planes: n_w, fsp 2 (3)
//   15 hv     (T16) planes: H 6, v (7)
//   9 raw     the network output, NHWC 8 ch fp32 (residual 6, alpha logits 2)
//   10 outp   planes: O 6, a 2, v; then for the checks C 6, a_net 2, gate 2, N_w (20)
//   11 dh     2 planes
//   12 dbg    DEBUGOOB only: [0] reports, [1 + kind] reports per kind, [32 + 3 k] the first 8 (kind, index, limit)
//   18 stabPrev, 19 stabNext   (fp32) 7 planes of the display stabilizer's history (p8_stab, optional): S 6 (light units),
//             N; ping-pong like the state, never read by the other passes (2026-12-10, v1.1 plan 4-1)
// Passes (entry points; 32 x 4 threads per group over the frame unless noted: a warp reads one 32-pixel row, fewer cache
// lines per load than 8 x 4 groups; 4-3 speed, P2 0.60 -> 0.29 ms on the 5070):
//   p0_partial (256 threads, one pixel each), p0_final (one group of 256)   P0
//   (P1, the A-trous guide and input: inside p2_atrous since 4-3)
//   p2_atrous      one A-trous pass, built per pass as p2_atrous_s<i> (P2_STEP i, step 2^i; A -> B, B -> A, .., A -> B)
//                  P2 (5 times: 1, 2, 4, 8, 16); 32 x 8 threads per group, see the pass
//   p3_assemble    warp, validity, H, static and history inputs -> xin; FSp / ef / es / Nfs / es_rgb; next state
//                  without O_abs and n                                       P1, P3, P4, P6 (per pixel part)
//   p6_box         the esc distance dh (5 x 5 masked box means, replicate padding)   P6 (since 4-3 for the checks only)
//   p7_blend       dh (P6), C, the blend rate, the rule, O, next O_abs and n  P6 + P7
//   p8_stab        optional, display only: O_abs mixed into the stabilizer's own history (S1m)  P8 (2026-12-10)
// Safety (the development log, not published Phase 4-1): DEBUGOOB 1 checks every buffer access (skipped and reported when out of range).
// Guards (2026-12-11, v1.1 plan 4-1; docs/OPENRR_INTEGRATION_GUIDE.md "the executor's protection"): an uncut 1 spp sample far
// above the frame's mean (Unity HDRP Room 3, no cut: about once in 10^4 frames) overflowed the fp16 A-trous light after
// the division by s, the network turned the Inf into NaN over a large block, and the NaN stayed in the recurrent state
// (warp x 0 of a NaN is NaN) until a reset. Now, in every variant (they change nothing for finite inputs within range):
//   the engine's 1 spp light where it is read (P0, the 1st A-trous pass, P3): non-finite -> 0, |x| <= IN_MAX;
//   the exposure-normalised light (A-trous input and every A-trous output) and x_in: non-finite -> 0, |x| <= F16_SAFE
//   (below fp16's 65504; the same in the fp32 variants, so prod and x32 still agree);
//   the history read by P3 (O, n, N, Nfs; and ef, es, es_rgb): a non-finite O, n, N or Nfs drops the pixel's history
//   (v = 0, as a disocclusion), any non-finite value reads as 0; the network output: a non-finite residual -> 0 and a
//   non-finite blend logit -> 20 (so O = the filter's F); every state value written (stNext, hv, stabNext): non-finite -> 0
//   (and |x| <= F16_SAFE where the buffer is fp16); the stabilizer's own history: non-finite drops it (w = 1).
// The finiteness test is on the bits (exponent all ones), not isnan / isinf: Vulkan lets drivers assume float values are
// never NaN or Inf (no SignedZeroInfNanPreserve here), so a float test may be folded away.

#ifndef DEBUGOOB
#define DEBUGOOB 0
#endif
#ifndef XIN_F32
#define XIN_F32 0
#endif
#ifndef ST16
#define ST16 0
#endif
#ifndef LT16
#define LT16 0
#endif
#if ST16
typedef half T16;
#else
typedef float T16;
#endif
#if ST16 || LT16
typedef half TL;    // the A-trous light (lightA, lightB): fp16 with ST16 or LT16
#else
typedef float TL;
#endif
#ifndef NH16
#define NH16 0
#endif
#if ST16 || NH16
typedef half TN;    // the state's normal and geometry (stPrevH, stNextH): fp16 with NH16 (4-3 VRAM) or ST16
#else
typedef float TN;
#endif

struct Params {
    uint W, H, step, flags;              // step: not read any more (the step is compiled in, P2_STEP). flags: a sum of these values,
                                         //  2: write the outputs that only the checks read (N_w, C, a_net, gate);
                                         //  4: write O, a, v to outp (the comparisons; the engine's output is O_abs of the state);
                                         //  8: the display stabilizer runs (p7_blend leaves a in work for p8_stab);
                                         // 16: the stabilizer's history is valid (not set on the first frame after a reset);
                                         // 32: drop the history this frame (a camera cut; 2027-01-01): v = 0 on every pixel in
                                         //     p3_assemble, and p8_stab as without 16. The frame is then, bit for bit, the first
                                         //     one after a start from the zero state (pass_run --reset-test), with no GPU wait
    float tanx, tany, k, c;              // tan of the half field of view x / y, exposure jitter (1), rule c
    float floor_, lo0, lo1, escTau;      // rule floor, FSp thresholds (diffuse, glossy), esc threshold
    float alphaMin, depthCap, zMiss;
    uint shift;                          // off-centre projection (2027-01-01; lens shift, one eye of a stereo pair): fp16 x | fp16 y << 16,
                                         // added to the view ray's slopes of N.V, x to the right, y up; 0: centred (p3_assemble)
};
// D3D12 (4-4): root constants b0, the buffers u0-u19 (a descriptor table in the runner, root UAVs in the Unity plugin)
[[vk::push_constant]] ConstantBuffer<Params> P : register(b0);

[[vk::binding(0, 0)]] RWStructuredBuffer<float> inp : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> stat : register(u1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> guide : register(u2);
[[vk::binding(3, 0)]] RWStructuredBuffer<TL> lightA : register(u3);
[[vk::binding(4, 0)]] RWStructuredBuffer<TL> lightB : register(u4);
[[vk::binding(5, 0)]] RWStructuredBuffer<T16> stPrev : register(u5);
[[vk::binding(6, 0)]] RWStructuredBuffer<T16> stNext : register(u6);
#if XIN_F32
[[vk::binding(7, 0)]] RWStructuredBuffer<float> xin : register(u7);
#else
[[vk::binding(7, 0)]] RWStructuredBuffer<half> xin : register(u7);
#endif
[[vk::binding(8, 0)]] RWStructuredBuffer<float> work : register(u8);
[[vk::binding(9, 0)]] RWStructuredBuffer<float> raw : register(u9);
[[vk::binding(10, 0)]] RWStructuredBuffer<float> outp : register(u10);
[[vk::binding(11, 0)]] RWStructuredBuffer<float> dhB : register(u11);
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> dbg : register(u12);
[[vk::binding(13, 0)]] RWStructuredBuffer<float> stPrevS : register(u13);
[[vk::binding(14, 0)]] RWStructuredBuffer<float> stNextS : register(u14);
[[vk::binding(15, 0)]] RWStructuredBuffer<T16> hv : register(u15);
[[vk::binding(16, 0)]] RWStructuredBuffer<TN> stPrevH : register(u16);
[[vk::binding(17, 0)]] RWStructuredBuffer<TN> stNextH : register(u17);
[[vk::binding(18, 0)]] RWStructuredBuffer<float> stabPrev : register(u18);   // p8_stab only
[[vk::binding(19, 0)]] RWStructuredBuffer<float> stabNext : register(u19);

// plane indices
static const uint IN_LR = 0, IN_ALB = 6, IN_ROUGH = 9, IN_METAL = 10, IN_NRM = 11, IN_Z = 14, IN_COV = 15, IN_MV = 16;
static const uint SH_O = 0, SH_EF = 6, SH_ES = 8, SH_ESRGB = 10;   // stPrev / stNext (T16, 16 planes)
static const uint SS_N1 = 0, SS_NN = 1, SS_Z = 2, SS_NFS = 3;       // stPrevS / stNextS (fp32, 4 planes)
static const uint SN_NRM = 0, SN_GEO = 3;                           // stPrevH / stNextH (TN, 4 planes)
static const uint G_GX = 0, G_GY = 1;                               // guide (fp32, 2 planes)
static const uint WK_NW = 0, WK_FSP = 1;                            // work (fp32, 3 planes)
static const uint HV_H = 0, HV_V = 6;                               // hv (T16, 7 planes)
static const uint OUT_O = 0, OUT_A = 6, OUT_V = 8, OUT_C = 9, OUT_ANET = 15, OUT_GATE = 17, OUT_NNW = 19;
static const uint SB_S = 0, SB_N = 6;                               // stabPrev / stabNext (fp32, 7 planes)
static const float LUM_R = 0.2126, LUM_G = 0.7152, LUM_B = 0.0722;

// ------------------------------------------------------------------------------------------------ guards (2026-12-11)
static const float F16_SAFE = 60000.0;   // the exposure-normalised light and x_in stay below fp16's maximum 65504
static const float IN_MAX = 1e30;        // the engine's 1 spp light (absolute): the P0 sum of 230400 pixels stays finite
bool fin1(float x) { return (asuint(x) & 0x7f800000u) != 0x7f800000u; }        // finite (not Inf / NaN), on the bits
float fin(float x) { return fin1(x) ? x : 0.0; }                                 // non-finite -> 0
float fin16(float x) { return fin1(x) ? clamp(x, -F16_SAFE, F16_SAFE) : 0.0; }   // and within fp16's range
float inL(float x) { return fin1(x) ? clamp(x, -IN_MAX, IN_MAX) : 0.0; }       // the engine's 1 spp light
// a state value as written: fp16 state (ST16) within fp16's range, fp32 state only finite
float finT(float x) {
#if ST16
    return fin16(x);
#else
    return fin(x);
#endif
}

// ------------------------------------------------------------------------------------------------ checked access
#if DEBUGOOB
void report(uint kind, uint idx, uint lim) {
    uint k;
    InterlockedAdd(dbg[0], 1u, k);
    InterlockedAdd(dbg[1 + kind], 1u);
    if (k < 8) { dbg[32 + 3 * k] = kind; dbg[33 + 3 * k] = idx; dbg[34 + 3 * k] = lim; }
}
uint blen(RWStructuredBuffer<float> b) { uint n, s; b.GetDimensions(n, s); return n; }
float LDf(RWStructuredBuffer<float> b, uint kind, uint i) { uint n = blen(b); if (i >= n) { report(kind, i, n); return 0; } return b[i]; }
void STf(RWStructuredBuffer<float> b, uint kind, uint i, float v) { uint n = blen(b); if (i >= n) { report(kind, i, n); return; } b[i] = v; }
#if XIN_F32
void STx(uint i, float v) { uint n, s; xin.GetDimensions(n, s); if (i >= n) { report(8, i, n); return; } xin[i] = fin16(v); }
#else
void STx(uint i, float v) { uint n, s; xin.GetDimensions(n, s); if (i >= n) { report(8, i, n); return; } xin[i] = half(fin16(v)); }
#endif
uint blenH(RWStructuredBuffer<half> b) { uint n, s; b.GetDimensions(n, s); return n; }
float LDt(RWStructuredBuffer<half> b, uint kind, uint i) { uint n = blenH(b); if (i >= n) { report(kind, i, n); return 0; } return float(b[i]); }
void STt(RWStructuredBuffer<half> b, uint kind, uint i, float v) { uint n = blenH(b); if (i >= n) { report(kind, i, n); return; } b[i] = half(v); }
float LDt(RWStructuredBuffer<float> b, uint kind, uint i) { return LDf(b, kind, i); }
void STt(RWStructuredBuffer<float> b, uint kind, uint i, float v) { STf(b, kind, i, v); }
#define LD(b, kind, i) LDf(b, kind, i)
#define ST(b, kind, i, v) STf(b, kind, i, v)
#define LDT(b, kind, i) LDt(b, kind, i)
#define STT(b, kind, i, v) STt(b, kind, i, v)
#define STL(b, kind, i, v) STt(b, kind, i, v)
#define LDN(b, kind, i) LDt(b, kind, i)
#define STN(b, kind, i, v) STt(b, kind, i, v)
#else
#define LD(b, kind, i) b[i]
#define ST(b, kind, i, v) b[i] = (v)
#define LDT(b, kind, i) float(b[i])
#define STT(b, kind, i, v) b[i] = T16(v)
#define STL(b, kind, i, v) b[i] = TL(v)
#define LDN(b, kind, i) float(b[i])
#define STN(b, kind, i, v) b[i] = TN(v)
#if XIN_F32
void STx(uint i, float v) { xin[i] = fin16(v); }
#else
void STx(uint i, float v) { xin[i] = half(fin16(v)); }
#endif
#endif
// kinds: 1 inp, 2 stat, 3 guide, 4 lightA, 5 lightB, 6 stPrev, 7 stNext, 8 xin, 9 work, 10 raw, 11 outp, 12 dh, 13 groupshared (P2),
//        14 stPrevS, 15 stNextS, 16 hv, 17 stPrevH, 18 stNextH, 19 stabPrev, 20 stabNext

// ------------------------------------------------------------------------------------------------ helpers
// log(1 + x) without the cancellation of log(1 + x) for small x (Goldberg's method); x >= 0 here
float log1p_(float x) {
    float u = 1.0 + x;
    return (u == 1.0) ? x : log(u) * (x / (u - 1.0));
}

float lum3(float r, float g, float b) { return LUM_R * r + LUM_G * g + LUM_B * b; }

// the fp16 in the low half of a uint (P.shift) as fp32. In SPIR-V not with f16tof32: Slang makes a 16-bit integer and a half of it,
// and the all-fp32 variant must do without these (it is for GPUs that have no 16-bit types; build_spv.py checks what every
// module declares). In DXIL f16tof32 is an operation of every shader model, and unpackHalf2x16ToFloat would ask for 6.6
float lowHalf(uint x) {
    __target_switch {
    case spirv: return unpackHalf2x16ToFloat(x).x;
    default: return f16tof32(x);
    }
}

// the slot of stat with the s of the frame that wrote the state (after the P0 partials)
uint statPrev() { return 4 + 4 * ((P.W * P.H + 255) / 256); }
// a light-like state value of the previous frame (already warped) in this frame's exposure: x_abs / s, or with ST16
// x_prev_norm x (s_prev / s) = rs x x_prev_norm
float fromPrev(float x, float s, float rs) {
#if ST16
    return x * rs;
#else
    return x / s;
#endif
}
// this frame's value (exposure-normalised) as stored in the state, and back (p6Load reads this frame's es_rgb)
float toState(float x, float s) {
#if ST16
    return x;
#else
    return x * s;
#endif
}
float fromCur(float x, float s) {
#if ST16
    return x;
#else
    return x / s;
#endif
}

// the 2 x 2 bilinear footprint of the warp (p4_ref_export.pixel_warp): indices clamped into the frame, weights 0 outside
struct Warp { uint i[4]; float w[4]; };

Warp warpAt(uint x, uint y, float mvx, float mvy) {
    Warp r;
    float px = float(x) + mvx, py = float(y) + mvy;
    float x0 = floor(px), y0 = floor(py);
    float fx = px - x0, fy = py - y0;
    int W = int(P.W), H = int(P.H);
    [unroll] for (int k = 0; k < 4; k++) {
        int dy = k >> 1, dx = k & 1;
        float xf = x0 + float(dx), yf = y0 + float(dy);
        float w = (dx != 0 ? fx : 1.0 - fx) * (dy != 0 ? fy : 1.0 - fy);
        bool inside = xf >= 0.0 && xf <= float(W - 1) && yf >= 0.0 && yf <= float(H - 1);
        int xi = int(clamp(xf, 0.0, float(W - 1))), yi = int(clamp(yf, 0.0, float(H - 1)));
        r.i[k] = uint(yi * W + xi);
        r.w[k] = inside ? w : 0.0;
    }
    return r;
}

// warp of plane c of the previous state; same order of the sum as pixel_warp (out = out + img x (w x inside));
// warpPrevT: the T16 planes (stPrev), warpPrevS: the fp32 planes (stPrevS)
float warpPrevT(Warp wp, uint c) {
    uint N = P.W * P.H;
    float o = 0;
    [unroll] for (int k = 0; k < 4; k++) o = o + LDT(stPrev, 6, c * N + wp.i[k]) * wp.w[k];
    return o;
}
float warpPrevS(Warp wp, uint c) {
    uint N = P.W * P.H;
    float o = 0;
    [unroll] for (int k = 0; k < 4; k++) o = o + LD(stPrevS, 14, c * N + wp.i[k]) * wp.w[k];
    return o;
}
float warpPrevN(Warp wp, uint c) {
    uint N = P.W * P.H;
    float o = 0;
    [unroll] for (int k = 0; k < 4; k++) o = o + LDN(stPrevH, 17, c * N + wp.i[k]) * wp.w[k];
    return o;
}

// ------------------------------------------------------------------------------------------------ P0: frame statistics
// exposure = max(sum(lum(1 spp diffuse) x coverage) / max(sum(coverage), 1), 1e-4); depth mean over coverage > 0.5
groupshared float4 sh0[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void p0_partial(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
    uint N = P.W * P.H, i = gid.x * 256 + gi;
    float4 v = float4(0, 0, 0, 0);
    if (i < N) {
        float lum = lum3(inL(LD(inp, 1, (IN_LR + 0) * N + i)), inL(LD(inp, 1, (IN_LR + 1) * N + i)), inL(LD(inp, 1, (IN_LR + 2) * N + i)));
        float cov = fin(LD(inp, 1, IN_COV * N + i));
        float g = cov > 0.5 ? 1.0 : 0.0;
        v = float4(lum * cov, cov, fin(LD(inp, 1, IN_Z * N + i)) * g, g);
    }
    sh0[gi] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128; s > 0; s >>= 1) {
        if (gi < s) sh0[gi] = sh0[gi] + sh0[gi + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0) {
        [unroll] for (uint c = 0; c < 4; c++) ST(stat, 2, 4 + gid.x * 4 + c, sh0[0][c]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void p0_final(uint gi : SV_GroupIndex) {
    uint ng = (P.W * P.H + 255) / 256;
    float4 v = float4(0, 0, 0, 0);
    for (uint g = gi; g < ng; g += 256)
        v = v + float4(LD(stat, 2, 4 + g * 4), LD(stat, 2, 5 + g * 4), LD(stat, 2, 6 + g * 4), LD(stat, 2, 7 + g * 4));
    sh0[gi] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128; s > 0; s >>= 1) {
        if (gi < s) sh0[gi] = sh0[gi] + sh0[gi + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0) {
        float4 t = sh0[0];
        float expo = max(t.x / max(t.y, 1.0), 1e-4);
        ST(stat, 2, 0, max(expo * P.k, 1e-4));
        ST(stat, 2, 1, t.z / max(t.w, 1.0));
        ST(stat, 2, 2, expo);
        ST(stat, 2, 3, t.w);
    }
}

// ------------------------------------------------------------------------------------------------ P1: A-trous guide and input
// depth guide d = z / max(depth mean, 1e-6); geometry = coverage > 0.5; the depth gradient of baselines._depth_grad
// (the one-sided difference with the smaller magnitude, zero outside the frame); the A-trous input = 1 spp x k / s x geometry.
// 4-3 speed: no pass of its own any more; p2_atrous computes these from the engine's inputs (the same expressions)
float dAt(int x, int y, float zm) {
    if (x < 0 || y < 0 || x >= int(P.W) || y >= int(P.H)) return 0;
    return LD(inp, 1, IN_Z * P.W * P.H + uint(y) * P.W + uint(x)) / zm;
}
float gAt(int x, int y) {
    if (x < 0 || y < 0 || x >= int(P.W) || y >= int(P.H)) return 0;
    return LD(inp, 1, IN_COV * P.W * P.H + uint(y) * P.W + uint(x)) > 0.5 ? 1.0 : 0.0;
}
float depthGrad(int x, int y, int ax, int ay, float zm) {
    float zc = dAt(x, y, zm);
    float gf = gAt(x + ax, y + ay), gb = gAt(x - ax, y - ay);
    float fwd = (dAt(x + ax, y + ay, zm) - zc) * gf;
    float bwd = (zc - dAt(x - ax, y - ay, zm)) * gb;
    fwd = gf > 0 ? fwd : bwd;
    bwd = gb > 0 ? bwd : fwd;
    return abs(fwd) < abs(bwd) ? fwd : bwd;
}

// ------------------------------------------------------------------------------------------------ P2: one A-trous pass
// out = sum_q w_q c_q / max(sum_q w_q, 1e-8) x geometry, q over the 5 x 5 B3 footprint at step 2^i (zero outside);
// w = B3 B3 x geometry_q x max(n . n_q, 0)^4 x exp(-|d - d_q| / (|gx dx + gy dy| + 0.1)) (the centre's gradient)
static const float B3[5] = { 1.0 / 16, 1.0 / 4, 3.0 / 8, 1.0 / 4, 1.0 / 16 };

// 4-3 speed (the same arithmetic in the same order, so the same result). One module per pass: P2_STEP = i (step 2^i),
// built as p2_atrous_s<i>. A group of 32 x 8 threads computes 32 pixels of x (contiguous) by 8 rows y0 + j step
// (j = 0..7: a strided sub-grid, so the taps of every step stay on it), after loading its footprint (32 + 4 step) x 12 rows
// (j = -2..9) into shared memory once: (n x geometry, d) as float4 (n = 0 marks weight 0: off the frame or off the
// geometry; a pixel on the geometry has a unit normal), the light as float4 + float2.
// Groups in y: ceil(H / (8 step)) x step (a block of 8 step rows, the residue mod step); see pass_run RecordP2.
// Shared memory: 40 bytes per footprint entry, 17-31 KB for steps 1-8. The last pass (step 16, P2_SPLIT) would need 46 KB,
// over the 32 KB porting rule of 4-0 (D3D12, other vendors' GPUs), so it holds the light 3 channels at a time: round 1
// (n, d) + channels 0-2, the 25 weights kept in registers; round 2 channels 3-5 into the same arrays (31.5 KB). The same
// arithmetic in the same order (each channel's sum runs over the taps in the same order with the same weight).
#ifndef P2_STEP
#define P2_STEP 0
#endif
static const int P2S = 1 << P2_STEP;
static const int P2_FW = 32 + 4 * P2S, P2_SMAX = P2_FW * 12, P2_LOADS = (P2_SMAX + 255) / 256;
static const bool P2_TOA = (P2_STEP & 1) != 0;   // passes 1, 3: B -> A; passes 0, 2, 4: A -> B (F ends in lightB)
#if P2_STEP == 4
#define P2_SPLIT 1
#else
#define P2_SPLIT 0
#endif
groupshared float4 p2GN[P2_SMAX];
#if P2_SPLIT
groupshared float p2L0[P2_SMAX];
groupshared float p2L1[P2_SMAX];
groupshared float p2L2[P2_SMAX];
#else
groupshared float4 p2LA[P2_SMAX];
groupshared float2 p2LB[P2_SMAX];
#endif

#if P2_SPLIT
[shader("compute")]
[numthreads(32, 8, 1)]
void p2_atrous(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    // P2_SPLIT: steps >= 1 only (reads lightA / lightB)
    uint N = P.W * P.H;
    float s = LD(stat, 2, 0), zm = max(LD(stat, 2, 1), 1e-6);
    int x0 = int(gid.x) * 32, ybase = int(gid.y / uint(P2S)) * 8 * P2S + int(gid.y % uint(P2S));
    // ---- round 1: the footprint's (n x geometry, d) and light channels 0-2
    [unroll] for (int r = 0; r < P2_LOADS; r++) {
        int k = int(gi) + r * 256;
        if (k >= P2_SMAX) break;
        int qx = x0 - 2 * P2S + (k % P2_FW), qy = ybase + (k / P2_FW - 2) * P2S;
        if (qx < 0 || qy < 0 || qx >= int(P.W) || qy >= int(P.H)) { p2GN[k] = float4(0, 0, 0, 0); continue; }
        uint q = uint(qy) * P.W + uint(qx);
        if (!(LD(inp, 1, IN_COV * N + q) > 0.5)) { p2GN[k] = float4(0, 0, 0, 0); continue; }   // the guide of P1
        p2GN[k] = float4(LD(inp, 1, (IN_NRM + 0) * N + q), LD(inp, 1, (IN_NRM + 1) * N + q), LD(inp, 1, (IN_NRM + 2) * N + q),
                         LD(inp, 1, IN_Z * N + q) / zm);
        p2L0[k] = P2_TOA ? LDT(lightB, 5, 0 * N + q) : LDT(lightA, 4, 0 * N + q);
        p2L1[k] = P2_TOA ? LDT(lightB, 5, 1 * N + q) : LDT(lightA, 4, 1 * N + q);
        p2L2[k] = P2_TOA ? LDT(lightB, 5, 2 * N + q) : LDT(lightA, 4, 2 * N + q);
    }
    GroupMemoryBarrierWithGroupSync();

    int px = x0 + int(tid.x), py = ybase + int(tid.y) * P2S;
    bool live = px < int(P.W) && py < int(P.H);   // every thread stays for the barriers of round 2
    uint i = live ? uint(py) * P.W + uint(px) : 0u;
    int kc = (int(tid.y) + 2) * P2_FW + int(tid.x) + 2 * P2S;   // the centre in the footprint
    float4 cgn = p2GN[kc];
    float3 n = cgn.xyz;
    bool geo = live && !(n.x == 0.0 && n.y == 0.0 && n.z == 0.0);
    // off the geometry the output is (a finite value) x 0 = 0, so write 0 and skip the 25 taps
    if (live && !geo) {
        [unroll] for (uint c = 0; c < 6; c++) { if (P2_TOA) STL(lightA, 4, c * N + i, 0.0); else STL(lightB, 5, c * N + i, 0.0); }
    }
    float wt[25];
    float num[6] = { 0, 0, 0, 0, 0, 0 };
    float den = 0;
    [unroll] for (int t = 0; t < 25; t++) wt[t] = 0;
    if (geo) {
        float gx = LD(guide, 3, G_GX * N + i), gy = LD(guide, 3, G_GY * N + i);
        float d = cgn.w;
        [unroll] for (int a = 0; a < 5; a++) {
            [unroll] for (int b = 0; b < 5; b++) {
                int dy = (a - 2) * P2S, dx = (b - 2) * P2S;
                int k = (int(tid.y) + a) * P2_FW + int(tid.x) + b * P2S;
#if DEBUGOOB
                if (uint(k) >= uint(P2_SMAX)) { report(13, uint(k), uint(P2_SMAX)); continue; }
#endif
                float4 gn = p2GN[k];
                float3 nq = gn.xyz;
                if (nq.x == 0.0 && nq.y == 0.0 && nq.z == 0.0) continue;   // zero padding and off the geometry: weight 0
                float dq = gn.w;
                float cn = max(n.x * nq.x + n.y * nq.y + n.z * nq.z, 0.0);
                float cn2 = cn * cn;
                float wn = cn2 * cn2;
                float wz = exp(-abs(d - dq) / (1.0 * abs(gx * float(dx) + gy * float(dy)) + 0.1));
                float w = B3[a] * B3[b] * 1.0 * (wn * wz);
                wt[a * 5 + b] = w;
                num[0] = num[0] + w * p2L0[k]; num[1] = num[1] + w * p2L1[k]; num[2] = num[2] + w * p2L2[k];
                den = den + w;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();   // everyone is done with channels 0-2
    // ---- round 2: light channels 3-5 of the same footprint (entries with n = 0 are never read)
    [unroll] for (int r = 0; r < P2_LOADS; r++) {
        int k = int(gi) + r * 256;
        if (k >= P2_SMAX) break;
        float4 gn = p2GN[k];
        if (gn.x == 0.0 && gn.y == 0.0 && gn.z == 0.0) continue;
        int qx = x0 - 2 * P2S + (k % P2_FW), qy = ybase + (k / P2_FW - 2) * P2S;
        uint q = uint(qy) * P.W + uint(qx);
        p2L0[k] = P2_TOA ? LDT(lightB, 5, 3 * N + q) : LDT(lightA, 4, 3 * N + q);
        p2L1[k] = P2_TOA ? LDT(lightB, 5, 4 * N + q) : LDT(lightA, 4, 4 * N + q);
        p2L2[k] = P2_TOA ? LDT(lightB, 5, 5 * N + q) : LDT(lightA, 4, 5 * N + q);
    }
    GroupMemoryBarrierWithGroupSync();
    if (!geo) return;
    [unroll] for (int a = 0; a < 5; a++) {
        [unroll] for (int b = 0; b < 5; b++) {
            int k = (int(tid.y) + a) * P2_FW + int(tid.x) + b * P2S;
#if DEBUGOOB
            if (uint(k) >= uint(P2_SMAX)) { report(13, uint(k), uint(P2_SMAX)); continue; }
#endif
            float4 gn = p2GN[k];
            if (gn.x == 0.0 && gn.y == 0.0 && gn.z == 0.0) continue;   // the same taps as round 1
            float w = wt[a * 5 + b];
            num[3] = num[3] + w * p2L0[k]; num[4] = num[4] + w * p2L1[k]; num[5] = num[5] + w * p2L2[k];
        }
    }
    den = max(den, 1e-8);
    [unroll] for (uint c = 0; c < 6; c++) {
        float o = fin16(num[c] / den * 1.0);
        if (P2_TOA) STL(lightA, 4, c * N + i, o); else STL(lightB, 5, c * N + i, o);
    }
}
#else
[shader("compute")]
[numthreads(32, 8, 1)]
void p2_atrous(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    uint N = P.W * P.H;
    float s = LD(stat, 2, 0), zm = max(LD(stat, 2, 1), 1e-6);
    int x0 = int(gid.x) * 32, ybase = int(gid.y / uint(P2S)) * 8 * P2S + int(gid.y % uint(P2S));
    // ---- the footprint: x0 - 2 step .. x0 + 31 + 2 step, rows ybase + (j - 2) step, j = 0..11
    [unroll] for (int r = 0; r < P2_LOADS; r++) {
        int k = int(gi) + r * 256;
        if (k >= P2_SMAX) break;
        int qx = x0 - 2 * P2S + (k % P2_FW), qy = ybase + (k / P2_FW - 2) * P2S;
        if (qx < 0 || qy < 0 || qx >= int(P.W) || qy >= int(P.H)) { p2GN[k] = float4(0, 0, 0, 0); continue; }
        uint q = uint(qy) * P.W + uint(qx);
        if (!(LD(inp, 1, IN_COV * N + q) > 0.5)) { p2GN[k] = float4(0, 0, 0, 0); continue; }   // the guide of P1
        p2GN[k] = float4(LD(inp, 1, (IN_NRM + 0) * N + q), LD(inp, 1, (IN_NRM + 1) * N + q), LD(inp, 1, (IN_NRM + 2) * N + q),
                         LD(inp, 1, IN_Z * N + q) / zm);
        float l[6];
#if P2_STEP == 0
        [unroll] for (uint c = 0; c < 6; c++) l[c] = fin16(inL(LD(inp, 1, (IN_LR + c) * N + q)) * P.k / s * 1.0);   // P1's input (geometry 1)
#else
        [unroll] for (uint c = 0; c < 6; c++) l[c] = P2_TOA ? LDT(lightB, 5, c * N + q) : LDT(lightA, 4, c * N + q);
#endif
        p2LA[k] = float4(l[0], l[1], l[2], l[3]);
        p2LB[k] = float2(l[4], l[5]);
    }
    GroupMemoryBarrierWithGroupSync();

    int px = x0 + int(tid.x), py = ybase + int(tid.y) * P2S;
    if (px >= int(P.W) || py >= int(P.H)) return;
    uint i = uint(py) * P.W + uint(px);
    int kc = (int(tid.y) + 2) * P2_FW + int(tid.x) + 2 * P2S;   // the centre in the footprint
    float4 cgn = p2GN[kc];
    float3 n = cgn.xyz;
    // off the geometry the output is (a finite value) x 0 = 0, so write 0 and skip the 25 taps
    if (n.x == 0.0 && n.y == 0.0 && n.z == 0.0) {
        [unroll] for (uint c = 0; c < 6; c++) { if (P2_TOA) STL(lightA, 4, c * N + i, 0.0); else STL(lightB, 5, c * N + i, 0.0); }
        return;
    }
    // P1's depth gradient: computed by the 1st pass and kept in guide for the other 4
#if P2_STEP == 0
    float gx = depthGrad(px, py, 1, 0, zm), gy = depthGrad(px, py, 0, 1, zm);
    ST(guide, 3, G_GX * N + i, gx);
    ST(guide, 3, G_GY * N + i, gy);
#else
    float gx = LD(guide, 3, G_GX * N + i), gy = LD(guide, 3, G_GY * N + i);
#endif
    float d = cgn.w;
    float num[6] = { 0, 0, 0, 0, 0, 0 };
    float den = 0;
    [unroll] for (int a = 0; a < 5; a++) {
        [unroll] for (int b = 0; b < 5; b++) {
            int dy = (a - 2) * P2S, dx = (b - 2) * P2S;
            int k = (int(tid.y) + a) * P2_FW + int(tid.x) + b * P2S;
#if DEBUGOOB
            if (uint(k) >= uint(P2_SMAX)) { report(13, uint(k), uint(P2_SMAX)); continue; }
#endif
            float4 gn = p2GN[k];
            float3 nq = gn.xyz;
            if (nq.x == 0.0 && nq.y == 0.0 && nq.z == 0.0) continue;   // zero padding and off the geometry: weight 0
            float dq = gn.w;
            float cn = max(n.x * nq.x + n.y * nq.y + n.z * nq.z, 0.0);
            float cn2 = cn * cn;
            float wn = cn2 * cn2;
            float wz = exp(-abs(d - dq) / (1.0 * abs(gx * float(dx) + gy * float(dy)) + 0.1));
            float w = B3[a] * B3[b] * 1.0 * (wn * wz);
            float4 la = p2LA[k];
            float2 lb = p2LB[k];
            num[0] = num[0] + w * la.x; num[1] = num[1] + w * la.y; num[2] = num[2] + w * la.z;
            num[3] = num[3] + w * la.w; num[4] = num[4] + w * lb.x; num[5] = num[5] + w * lb.y;
            den = den + w;
        }
    }
    den = max(den, 1e-8);
    [unroll] for (uint c = 0; c < 6; c++) {
        float o = fin16(num[c] / den * 1.0);
        if (P2_TOA) STL(lightA, 4, c * N + i, o); else STL(lightB, 5, c * N + i, o);
    }
}
#endif   // P2_SPLIT

// ------------------------------------------------------------------------------------------------ P1 / P3 / P4 / P6: assemble
[shader("compute")]
[numthreads(32, 4, 1)]
void p3_assemble(uint3 id : SV_DispatchThreadID) {
    if (id.x >= P.W || id.y >= P.H) return;
    uint N = P.W * P.H, i = id.y * P.W + id.x;
    float s = LD(stat, 2, 0), zm = max(LD(stat, 2, 1), 1e-6);
    float cov = LD(inp, 1, IN_COV * N + i), z = LD(inp, 1, IN_Z * N + i);
    float3 nrm = float3(LD(inp, 1, (IN_NRM + 0) * N + i), LD(inp, 1, (IN_NRM + 1) * N + i), LD(inp, 1, (IN_NRM + 2) * N + i));
    bool geo = cov > 0.5;
    float F[6];
    [unroll] for (uint c = 0; c < 6; c++) F[c] = max(LDT(lightB, 5, c * N + i), 0.0);

    // ---- P3: warp of the previous state and the history validity (valid_mask_nrm, cos 0.85)
    Warp wp = warpAt(id.x, id.y, LD(inp, 1, (IN_MV + 0) * N + i), LD(inp, 1, (IN_MV + 1) * N + i));
    float rs = LD(stat, 2, statPrev()) / s;   // ST16: s_prev / s (unused otherwise)
    float wg = warpPrevN(wp, SN_GEO);
    float wzg = 0;
    [unroll] for (int k = 0; k < 4; k++)
        wzg = wzg + (LD(stPrevS, 14, SS_Z * N + wp.i[k]) * LDN(stPrevH, 17, SN_GEO * N + wp.i[k])) * wp.w[k];
    float wz = wzg / max(wg, 1e-6);
    bool ok = geo && wg > 0.999 && abs(z - wz) / max(z, 1e-3) < 0.1;
    float3 wn = float3(warpPrevN(wp, SN_NRM + 0), warpPrevN(wp, SN_NRM + 1), warpPrevN(wp, SN_NRM + 2));
    wn = wn / max(sqrt(wn.x * wn.x + wn.y * wn.y + wn.z * wn.z), 1e-6);
    float v = (ok && (nrm.x * wn.x + nrm.y * wn.y + nrm.z * wn.z) > 0.85) ? 1.0 : 0.0;
    float Hn[6];
    [unroll] for (uint c = 0; c < 6; c++) Hn[c] = fromPrev(warpPrevT(wp, SH_O + c), s, rs);
    float hN1 = warpPrevS(wp, SS_N1), hNN = warpPrevS(wp, SS_NN), hNfs = warpPrevS(wp, SS_NFS);
    // guards: a non-finite history (O, n, N, Nfs) is no history (v = 0), nor is any with flags 32 (the engine drops it);
    // every value read as 0 when non-finite
    bool hbad = (P.flags & 32) != 0 || !(fin1(hN1) && fin1(hNN) && fin1(hNfs));
    [unroll] for (uint c = 0; c < 6; c++) hbad = hbad || !fin1(Hn[c]);
    if (hbad) v = 0.0;
    [unroll] for (uint c = 0; c < 6; c++) Hn[c] = fin(Hn[c]) * v;
    float n_w = fin(hN1) * v, N_w = fin(hNN) * v;

    // ---- static inputs (layout A24, depth D0@33.2): log1p F 6, normal 3, roughness, depth, albedo luminance, N.V,
    //      log1p 1 spp luminance 2
    uint o = i * 24;
    [unroll] for (uint c = 0; c < 6; c++) STx(o + c, log1p_(F[c]));
    STx(o + 6, nrm.x); STx(o + 7, nrm.y); STx(o + 8, nrm.z);
    STx(o + 9, LD(inp, 1, IN_ROUGH * N + i));
    float dep = (!geo && z >= P.zMiss) ? 0.0 : min(z / zm, P.depthCap);
    STx(o + 10, dep);
    STx(o + 11, lum3(LD(inp, 1, (IN_ALB + 0) * N + i), LD(inp, 1, (IN_ALB + 1) * N + i), LD(inp, 1, (IN_ALB + 2) * N + i)));
    float ra = (float(id.x) + 0.5) / float(P.W) * 2.0 - 1.0, rb = 1.0 - (float(id.y) + 0.5) / float(P.H) * 2.0;
    float3 r = float3(ra * P.tanx + lowHalf(P.shift), rb * P.tany + lowHalf(P.shift >> 16), -1.0);
    float nov = clamp(-(nrm.x * r.x + nrm.y * r.y + nrm.z * r.z) / sqrt(r.x * r.x + r.y * r.y + r.z * r.z), 0.0, 1.0) * (geo ? 1.0 : 0.0);
    STx(o + 12, nov);
    float lr[6];
    [unroll] for (uint c = 0; c < 6; c++) lr[c] = max(inL(LD(inp, 1, (IN_LR + c) * N + i)), 0.0) * P.k / s;
    STx(o + 13, log1p_(max(lum3(lr[0], lr[1], lr[2]), 0.0)));
    STx(o + 14, log1p_(max(lum3(lr[3], lr[4], lr[5]), 0.0)));

    // ---- history inputs (history_inputs_a24 with h_fallback_f): log1p H x v + log1p F x (1 - v) 6, v, N, n
    const float L64 = log1p_(64.0);
    [unroll] for (uint c = 0; c < 6; c++) STx(o + 15 + c, log1p_(max(Hn[c], 0.0)) * v + log1p_(F[c]) * (1.0 - v));
    STx(o + 21, v);
    STx(o + 22, v * clamp(log1p_(max(N_w, 0.0)) / L64, 0.0, 1.0));
    STx(o + 23, v * clamp(log1p_(max(n_w, 0.0)) / L64, 0.0, 1.0));

    // ---- P6 per pixel: FSp (aux_fsp_b4) and the 6-ch slow EMA es_rgb (aux_es_rgb_dh)
    float Fc[2] = { (F[0] + F[1] + F[2]) / 3.0, (F[3] + F[4] + F[5]) / 3.0 };
    float Nfs = fin(hNfs) * v + 1.0;
    float as_ = max(1.0 / Nfs, 0.1);
    [unroll] for (uint c = 0; c < 2; c++) {
        float ef = v * ((1.0 - 0.5) * fin(fromPrev(warpPrevT(wp, SH_EF + c), s, rs)) + 0.5 * Fc[c]) + (1.0 - v) * Fc[c];
        float es = v * ((1.0 - as_) * fin(fromPrev(warpPrevT(wp, SH_ES + c), s, rs)) + as_ * Fc[c]) + (1.0 - v) * Fc[c];
        ST(work, 9, (WK_FSP + c) * N + i, fin(abs(log1p_(ef) - log1p_(es)) * v));
        STT(stNext, 7, (SH_EF + c) * N + i, finT(toState(ef, s)));
        STT(stNext, 7, (SH_ES + c) * N + i, finT(toState(es, s)));
    }
    // (4-3 speed: log1p H x v, log1p es_rgb x geometry and the geometry are no longer written here; p6_box computes them
    // from H, es_rgb and the coverage. N_w is written for the checks only, flags 2)
    [unroll] for (uint c = 0; c < 6; c++) {
        float e = v * ((1.0 - as_) * fin(fromPrev(warpPrevT(wp, SH_ESRGB + c), s, rs)) + as_ * F[c]) + (1.0 - v) * F[c];
        STT(stNext, 7, (SH_ESRGB + c) * N + i, finT(toState(e, s)));
        STT(hv, 16, (HV_H + c) * N + i, finT(Hn[c]));
    }
    STT(hv, 16, HV_V * N + i, v);
    ST(work, 9, WK_NW * N + i, n_w);
    if ((P.flags & 2) != 0) ST(outp, 11, OUT_NNW * N + i, N_w);

    // ---- next state (O_abs and n come from p7_blend)
    ST(stNextS, 15, SS_NN * N + i, N_w + 1.0);
    STN(stNextH, 18, SN_GEO * N + i, cov);
    ST(stNextS, 15, SS_Z * N + i, z);
    [unroll] for (uint c = 0; c < 3; c++) STN(stNextH, 18, (SN_NRM + c) * N + i, nrm[c]);
    ST(stNextS, 15, SS_NFS * N + i, Nfs);
}

// ------------------------------------------------------------------------------------------------ P6: esc distance
// dh_c = max over RGB of |box5(log1p H; mask v) - box5(log1p es_rgb; mask geometry)| x v, box5 = the masked 5 x 5 mean
// with replicate padding (model._box_mean_rep: sum(x m) / 25 / max(sum(m) / 25, 1e-6))
// 4-3 speed: a group of 32 x 4 threads loads its footprint 36 x 8 (coordinates clamped into the frame = replicate padding)
// once into shared memory, computing log1p(max(H, 0)) x v and log1p(max(es_rgb / s, 0)) x geometry there (es_rgb is the
// state's absolute value e s, so e is recovered to the last bit of fp32), then sums the 25 taps in the same order as before.
static const int P6_FW = 36, P6_SMAX = 36 * 8;
groupshared float4 p6A[P6_SMAX], p6B[P6_SMAX], p6C[P6_SMAX], p6D[P6_SMAX];   // lh 0-3 | lh 4-5, le 0-1 | le 2-5 | v, g

// the footprint of the group (32 x 4 pixels at x0, y0) into shared memory; a barrier must follow
void p6Load(int x0, int y0, uint gi, uint N, float s) {
    [unroll] for (int r = 0; r < 3; r++) {
        int k = int(gi) + r * 128;
        if (k >= P6_SMAX) break;
        uint qx = uint(clamp(x0 - 2 + k % P6_FW, 0, int(P.W) - 1)), qy = uint(clamp(y0 - 2 + k / P6_FW, 0, int(P.H) - 1));
        uint q = qy * P.W + qx;
        float v = LDT(hv, 16, HV_V * N + q);
        float g = LD(inp, 1, IN_COV * N + q) > 0.5 ? 1.0 : 0.0;
        float lh[6], le[6];
        [unroll] for (uint c = 0; c < 6; c++) {
            lh[c] = log1p_(max(LDT(hv, 16, (HV_H + c) * N + q), 0.0)) * v;
            le[c] = log1p_(max(fromCur(LDT(stNext, 7, (SH_ESRGB + c) * N + q), s), 0.0)) * g;
        }
        p6A[k] = float4(lh[0], lh[1], lh[2], lh[3]);
        p6B[k] = float4(lh[4], lh[5], le[0], le[1]);
        p6C[k] = float4(le[2], le[3], le[4], le[5]);
        p6D[k] = float4(v, g, 0, 0);
    }
}

// dh of the thread's pixel (before x v) from the footprint in shared memory
float2 p6Dh(uint3 tid) {
    float nh[6] = { 0, 0, 0, 0, 0, 0 }, ne[6] = { 0, 0, 0, 0, 0, 0 };
    float mh = 0, me = 0;
    [unroll] for (int a = 0; a < 5; a++) {
        [unroll] for (int b = 0; b < 5; b++) {
            int k = (int(tid.y) + a) * P6_FW + int(tid.x) + b;
            float4 A = p6A[k], B = p6B[k], C = p6C[k], D = p6D[k];
            nh[0] = nh[0] + A.x; nh[1] = nh[1] + A.y; nh[2] = nh[2] + A.z; nh[3] = nh[3] + A.w; nh[4] = nh[4] + B.x; nh[5] = nh[5] + B.y;
            ne[0] = ne[0] + B.z; ne[1] = ne[1] + B.w; ne[2] = ne[2] + C.x; ne[3] = ne[3] + C.y; ne[4] = ne[4] + C.z; ne[5] = ne[5] + C.w;
            mh = mh + D.x;
            me = me + D.y;
        }
    }
    const float K = 1.0 / 25.0;
    float dh[2] = { 0, 0 };
    [unroll] for (uint c = 0; c < 6; c++) {
        float d = abs(nh[c] * K / max(mh * K, 1e-6) - ne[c] * K / max(me * K, 1e-6));
        dh[c / 3] = max(dh[c / 3], d);
    }
    return float2(dh[0], dh[1]);
}

// the stand-alone P6 (since 4-3 for the checks only: p7_blend computes dh itself)
[shader("compute")]
[numthreads(32, 4, 1)]
void p6_box(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    uint N = P.W * P.H;
    int x0 = int(gid.x) * 32, y0 = int(gid.y) * 4;
    p6Load(x0, y0, gi, N, LD(stat, 2, 0));
    GroupMemoryBarrierWithGroupSync();
    int px = x0 + int(tid.x), py = y0 + int(tid.y);
    if (px >= int(P.W) || py >= int(P.H)) return;
    uint i = uint(py) * P.W + uint(px);
    float2 dh = p6Dh(tid);
    float v = p6D[(int(tid.y) + 2) * P6_FW + int(tid.x) + 2].x;
    ST(dhB, 12, 0 * N + i, dh.x * v);
    ST(dhB, 12, 1 * N + i, dh.y * v);
}

// ------------------------------------------------------------------------------------------------ P7: blend, rule, state
// C = clamp((1 + F) exp(D(r)) - 1, 0, 1e3), D(r) = 3 tanh(r / 3) (r >= 0), 8 tanh(r / 8) (r < 0);
// a_net = v (a_min + (1 - a_min) sigmoid(q)) + (1 - v); gate = (FSp < lo) (v > 0.5) (dh < esc_tau);
// a = a_net - gate max(a_net - max(c / Nfs, floor), 0); O = (1 - a) H + a C; O_abs = O s; n = (1 - mean a) n_w + 1
// 4-3 speed: P6 (the esc distance dh) is computed here (p6Load, p6Dh; the same arithmetic), not read from dhB
[shader("compute")]
[numthreads(32, 4, 1)]
void p7_blend(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    uint N = P.W * P.H;
    float s = LD(stat, 2, 0);
    int x0 = int(gid.x) * 32, y0 = int(gid.y) * 4;
    p6Load(x0, y0, gi, N, s);
    GroupMemoryBarrierWithGroupSync();
    uint2 id = uint2(uint(x0) + tid.x, uint(y0) + tid.y);
    if (id.x >= P.W || id.y >= P.H) return;
    uint i = id.y * P.W + id.x;
    float v = p6D[(int(tid.y) + 2) * P6_FW + int(tid.x) + 2].x;
    float2 dhv = p6Dh(tid) * v;
    float Nfs = LD(stNextS, 15, SS_NFS * N + i);
    float a[2];
    [unroll] for (uint c = 0; c < 2; c++) {
        float q = LD(raw, 10, i * 8 + 6 + c);
        if (!fin1(q)) q = 20.0;   // guard: a non-finite blend logit takes the current frame (a = 1, O = C)
        float an = v * (P.alphaMin + (1.0 - P.alphaMin) * (1.0 / (1.0 + exp(-q)))) + (1.0 - v);
        float lo = c == 0 ? P.lo0 : P.lo1;
        float gate = ((LD(work, 9, (WK_FSP + c) * N + i) < lo) ? 1.0 : 0.0) * (v > 0.5 ? 1.0 : 0.0) *
                     ((dhv[c] < P.escTau) ? 1.0 : 0.0);
        a[c] = an - gate * max(an - max(P.c / Nfs, P.floor_), 0.0);
        if ((P.flags & 2) != 0) {   // the checks only
            ST(outp, 11, (OUT_ANET + c) * N + i, an);
            ST(outp, 11, (OUT_GATE + c) * N + i, gate);
        }
        if ((P.flags & 4) != 0) ST(outp, 11, (OUT_A + c) * N + i, a[c]);   // the comparisons only
        // the display stabilizer reads a (p8_stab): written over this pixel's FSp, which only this thread read, just above
        if ((P.flags & 8) != 0) ST(work, 9, (WK_FSP + c) * N + i, a[c]);
    }
    [unroll] for (uint c = 0; c < 6; c++) {
        float r = fin(LD(raw, 10, i * 8 + c));   // guard: a non-finite residual -> 0 (C = F)
        float D = r >= 0 ? 3.0 * tanh(r / 3.0) : 8.0 * tanh(r / 8.0);
        float C = clamp((1.0 + max(LDT(lightB, 5, c * N + i), 0.0)) * exp(D) - 1.0, 0.0, 1e3);
        float A = a[c / 3];
        float O = (1.0 - A) * LDT(hv, 16, (HV_H + c) * N + i) + A * C;
        if ((P.flags & 2) != 0) ST(outp, 11, (OUT_C + c) * N + i, C);   // the checks only
        if ((P.flags & 4) != 0) ST(outp, 11, (OUT_O + c) * N + i, O);   // the comparisons only (the engine reads O_abs)
        STT(stNext, 7, (SH_O + c) * N + i, finT(toState(O, s)));
    }
    if ((P.flags & 4) != 0) ST(outp, 11, OUT_V * N + i, v);
    ST(stNextS, 15, SS_N1 * N + i, fin((1.0 - (a[0] + a[1]) / 2.0) * LD(work, 9, WK_NW * N + i) + 1.0));
#if ST16
    if (i == 0) ST(stat, 2, statPrev(), s);   // the s of the state just written, for the next frame's p3_assemble
#endif
}

// ------------------------------------------------------------------------------------------------ P8: display stabilizer
// (2026-12-10, v1.1 plan 4-1, at the user's request) Optional and for display only: Open RR's output O_abs is mixed into a history
// of the stabilizer's own (stabPrev -> stabNext: S in light units 6, N), which is never fed back into Open RR. The S1m of
// the development log, not published 2026-12-10 (the offline stabilizer check (not published) stab_step; the demo's NRLiveDemo.compute Stab):
//   H = warp(S_prev, mv) (bilinear, zero outside: pixel_warp), N = min(warp(N_prev) v + 1, 1 / w_min)
//   Hc = clamp(H, mu(O) - gamma sigma(O), mu(O) + gamma sigma(O)), mu / sigma over O's 5 x 5 window inside the image
//   w_c = max(1 / N, w_min, smooth((a_c - a_lo) / (a_hi - a_lo)), smooth((|mv| - mv_lo) / (mv_hi - mv_lo))),
//   smooth(x) = 3 x^2 - 2 x^3 of x clamped to [0, 1]; where v <= 0.5 (no valid history in Open RR): w = 1, N = 1
//   S = Hc + w (O - Hc); without flags 16 (the first frame, or after a reset) or with flags 32: S = O, N = 1
// a (the blend rate of P7, diffuse / glossy) comes from p7_blend (flags 8, in work), v from hv. The engine shows S
// (stabNext planes 0-5) instead of O_abs.
#ifndef STAB_GAMMA
#define STAB_GAMMA 1.0
#endif
#ifndef STAB_WMIN
#define STAB_WMIN 0.0625
#endif
#ifndef STAB_ALO
#define STAB_ALO 0.2
#endif
#ifndef STAB_AHI
#define STAB_AHI 0.6
#endif
#ifndef STAB_MVLO
#define STAB_MVLO 0.25
#endif
#ifndef STAB_MVHI
#define STAB_MVHI 2.0
#endif
float smooth01(float x) { x = clamp(x, 0.0, 1.0); return x * x * (3.0 - 2.0 * x); }
// the state's O as light (absolute) values: with ST16 the state holds O / s
float absOfState(float x, float s) {
#if ST16
    return x * s;
#else
    return x;
#endif
}
// a group of 32 x 4 pixels loads O_abs of its footprint 36 x 8 (0 outside the image, flag 0) once into shared memory
groupshared float4 p8A[P6_SMAX], p8B[P6_SMAX];   // O_abs 0-2, inside | O_abs 3-5

[shader("compute")]
[numthreads(32, 4, 1)]
void p8_stab(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    uint N = P.W * P.H;
    float s = LD(stat, 2, 0);
    int x0 = int(gid.x) * 32, y0 = int(gid.y) * 4;
    [unroll] for (int r = 0; r < 3; r++) {
        int k = int(gi) + r * 128;
        if (k >= P6_SMAX) break;
        int qx = x0 - 2 + k % P6_FW, qy = y0 - 2 + k / P6_FW;
        bool inside = qx >= 0 && qx < int(P.W) && qy >= 0 && qy < int(P.H);
        float o[6] = { 0, 0, 0, 0, 0, 0 };
        if (inside) {
            uint q = uint(qy) * P.W + uint(qx);
            [unroll] for (uint c = 0; c < 6; c++) o[c] = absOfState(LDT(stNext, 7, (SH_O + c) * N + q), s);
        }
        p8A[k] = float4(o[0], o[1], o[2], inside ? 1.0 : 0.0);
        p8B[k] = float4(o[3], o[4], o[5], 0.0);
    }
    GroupMemoryBarrierWithGroupSync();
    uint2 id = uint2(uint(x0) + tid.x, uint(y0) + tid.y);
    if (id.x >= P.W || id.y >= P.H) return;
    uint i = id.y * P.W + id.x;
    int kc = (int(tid.y) + 2) * P6_FW + int(tid.x) + 2;
    float O[6] = { p8A[kc].x, p8A[kc].y, p8A[kc].z, p8B[kc].x, p8B[kc].y, p8B[kc].z };
    if ((P.flags & (16 | 32)) != 16) {   // no history: S = O, N = 1
        [unroll] for (uint c = 0; c < 6; c++) ST(stabNext, 20, (SB_S + c) * N + i, O[c]);
        ST(stabNext, 20, SB_N * N + i, 1.0);
        return;
    }
    // O's mean and spread over the 5 x 5 window inside the image (avg_pool2d with count_include_pad False)
    float m1[6] = { 0, 0, 0, 0, 0, 0 }, m2[6] = { 0, 0, 0, 0, 0, 0 };
    float cnt = 0;
    [unroll] for (int a = 0; a < 5; a++) {
        [unroll] for (int b = 0; b < 5; b++) {
            int k = (int(tid.y) + a) * P6_FW + int(tid.x) + b;
            float4 A = p8A[k], B = p8B[k];
            float x[6] = { A.x, A.y, A.z, B.x, B.y, B.z };
            [unroll] for (uint c = 0; c < 6; c++) { m1[c] = m1[c] + x[c]; m2[c] = m2[c] + x[c] * x[c]; }
            cnt = cnt + A.w;
        }
    }
    // the stabilizer's previous history at (x + mv.x, y + mv.y)
    float mvx = LD(inp, 1, (IN_MV + 0) * N + i), mvy = LD(inp, 1, (IN_MV + 1) * N + i);
    Warp wp = warpAt(id.x, id.y, mvx, mvy);
    float H[7];
    bool hbad = false;   // guard: a non-finite history of the stabilizer is no history (w = 1, N = 1)
    [unroll] for (uint c = 0; c < 7; c++) {
        float h = 0;
        [unroll] for (int k = 0; k < 4; k++) h = h + LD(stabPrev, 19, c * N + wp.i[k]) * wp.w[k];
        hbad = hbad || !fin1(h);
        H[c] = fin(h);
    }
    float v = LDT(hv, 16, HV_V * N + i);
    bool valid = v > 0.5 && !hbad;
    float n = min(H[SB_N] * v + 1.0, 1.0 / STAB_WMIN);
    float fm = smooth01((sqrt(mvx * mvx + mvy * mvy) - STAB_MVLO) / (STAB_MVHI - STAB_MVLO));
    float a2[2] = { LD(work, 9, (WK_FSP + 0) * N + i), LD(work, 9, (WK_FSP + 1) * N + i) };
    [unroll] for (uint c = 0; c < 6; c++) {
        float mu = m1[c] / cnt;
        float sg = sqrt(max(m2[c] / cnt - mu * mu, 0.0));
        float hc = clamp(H[SB_S + c], mu - STAB_GAMMA * sg, mu + STAB_GAMMA * sg);
        float w = max(max(max(1.0 / n, STAB_WMIN), smooth01((a2[c / 3] - STAB_ALO) / (STAB_AHI - STAB_ALO))), fm);
        if (!valid) w = 1.0;
        ST(stabNext, 20, (SB_S + c) * N + i, fin(hc + w * (O[c] - hc)));
    }
    ST(stabNext, 20, SB_N * N + i, valid ? n : 1.0);
}
