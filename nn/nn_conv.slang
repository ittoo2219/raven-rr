// Open RR Phase 4-1 (2026-12-06): one convolution layer of the 3-B2 final network (stem1_b8_d4_h16, 24 -> 8 ch) as a
// plain compute shader (no matrix units): 3x3 (or 1x1) convolution, stride 1 or 2, zero padding, + bias, + LeakyReLU
// 0.1 (ACT); with C1 > 0 the input is concat(bilinear upsample of `inLo` (C1 ch) to this resolution, `inA` (CIN - C1
// ch)), PyTorch F.interpolate(size=..., mode="bilinear", align_corners=False) then torch.cat([up, skip], 1).
//
// Tensors: NHWC fp16 in raw buffers (the head may write fp32: OUTF32). Weights: fp32, per layer
// [chunk of 8 input channels][cout][tap][8], then the bias [cout]. Accumulation in fp32.
// Each group computes a TW x TH output tile for COUTG output channels (grid z = COUT / COUTG); each thread PX pixels
// (strided by TW / PX in x, so that neighbouring threads read neighbouring pixels) x K output channels. The input tile
// is staged in groupshared memory 8 channels at a time (as fp32, two float4 planes), with the weights of the chunk.
//
// Compile-time defines: CIN C1 COUT STRIDE KS ACT OUTF32 TW TH PX K COUTG [TF32] [IN_UAV] [DEBUGOOB]
// DEBUGOOB 1 (release preparation, 2026-12-16; Vulkan only): every buffer access is checked against the buffer's size first;
// one out of range is skipped (a read gives 0) and recorded in binding 4 as nn_conv_cm.slang does ([0] count, 16 x {kind,
// byte offset, size, group | thread}, [65 + kind] per kind; kinds 1 inLo, 2 inA, 3 weights, 5 bias, 6 output). For the
// first runs of this kernel on a Vulkan GPU (the 4-1 fault). Default 0: the kernel is unchanged.
// TF32 1 (Phase 4-2, 2026-12-06): every tensor is fp32 NHWC instead of fp16 (the "fp32 build" of the plan's criterion 1,
// for the closed-loop checks on software implementations); default 0 = the 4-1 kernel unchanged.

#ifndef TF32
#define TF32 0
#endif
#ifndef IN_UAV
#define IN_UAV 0
#endif
#ifndef DEBUGOOB
#define DEBUGOOB 0
#endif
#if TF32
#define ESZ 4
#else
#define ESZ 2
#endif

#define CC 8
#define TX (TW / PX)
#define TK (COUTG / K)
#define NT (TX * TH * TK)
#define IW ((TW - 1) * STRIDE + KS)
#define IH ((TH - 1) * STRIDE + KS)
#define NPIX (IW * IH)
#define TAPS (KS * KS)
#define PADK (KS / 2)
#define CS (CIN - C1)

struct Params
{
    uint Win;   // input (and skip) resolution; with C1 > 0 also the upsampled resolution
    uint Hin;
    uint Wout;
    uint Hout;
    uint Wlo;   // upsample source resolution (C1 > 0)
    uint Hlo;
    uint wofs;  // first weight of the layer (in floats)
    uint bofs;  // first bias (in floats)
    float sx;   // Wlo / Win (PyTorch: input size / output size)
    float sy;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<Params> gP : register(b0);
#if IN_UAV
// IN_UAV 1 (Phase 4-4, 2026-12-07, D3D12): the inputs as UAVs (u1, u2), because x_in and, with --nn-alias, the tensors live
// in the passes' arena, one buffer resource that stays in the UAV state (D3D12 cannot read it through an SRV meanwhile)
typedef RWByteAddressBuffer InBuf;
[[vk::binding(0, 0)]] RWByteAddressBuffer inA : register(u1);
[[vk::binding(1, 0)]] RWByteAddressBuffer inLo : register(u2);
#else
typedef ByteAddressBuffer InBuf;
[[vk::binding(0, 0)]] ByteAddressBuffer inA : register(t0);
[[vk::binding(1, 0)]] ByteAddressBuffer inLo : register(t1);
#endif
[[vk::binding(2, 0)]] ByteAddressBuffer wts : register(t2);
[[vk::binding(3, 0)]] RWByteAddressBuffer outB : register(u0);

#if DEBUGOOB
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> dbg : register(u7);
static uint3 gGid;
static uint gGi;
// byte range [ofs, ofs + n) inside a buffer of `size` bytes?
bool chk(uint kind, uint ofs, uint n, uint size)
{
    if (ofs + n <= size && ofs + n >= ofs)
        return true;
    uint old;
    InterlockedAdd(dbg[65 + kind], 1u);
    InterlockedAdd(dbg[0], 1u, old);
    if (old < 16)
    {
        dbg[1 + old * 4] = kind;
        dbg[2 + old * 4] = ofs;
        dbg[3 + old * 4] = size;
        dbg[4 + old * 4] = (gGid.x & 0xffu) | ((gGid.y & 0xffu) << 8) | ((gGid.z & 0xffu) << 16) | (gGi << 24);
    }
    return false;
}
uint sizeOf(InBuf b) { uint n; b.GetDimensions(n); return n; }
#endif

groupshared float4 sIn[2][NPIX];
groupshared float4 sW[2][COUTG * TAPS];

#if DEBUGOOB
#define KIND(k) , k
void load8(InBuf b, uint byteOfs, out float4 lo, out float4 hi, uint kind)
#else
#define KIND(k)
void load8(InBuf b, uint byteOfs, out float4 lo, out float4 hi)
#endif
{
#if DEBUGOOB
    if (!chk(kind, byteOfs, 8 * ESZ, sizeOf(b)))
    {
        lo = 0.0f;
        hi = 0.0f;
        return;
    }
#endif
#if TF32
    lo = asfloat(b.Load4(byteOfs));
    hi = asfloat(b.Load4(byteOfs + 16));
#else
    uint4 u = b.Load4(byteOfs);
    lo = float4(f16tof32(u.x), f16tof32(u.x >> 16), f16tof32(u.y), f16tof32(u.y >> 16));
    hi = float4(f16tof32(u.z), f16tof32(u.z >> 16), f16tof32(u.w), f16tof32(u.w >> 16));
#endif
}

// half(): a standard conversion (DXIL fptrunc, round to nearest even). f32tof16 becomes DXIL's LegacyF32ToF16, which
// measured as biased on the RTX 5070 (2026-12-06: per-layer error ~ input + output rounding added up, and a network
// error 2.5x PyTorch fp16's)
uint pack2(float a, float b)
{
    return uint(asuint16(half(a))) | (uint(asuint16(half(b))) << 16);
}

float act(float v)
{
#if ACT
    return v > 0.0f ? v : 0.1f * v;
#else
    return v;
#endif
}

[shader("compute")]
[numthreads(NT, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const Params P = gP;
#if DEBUGOOB
    gGid = gid;
    gGi = gi;
    uint wSize, oSize;
    wts.GetDimensions(wSize);
    outB.GetDimensions(oSize);
#endif
    uint tk = gi / (TX * TH);
    uint r = gi - tk * (TX * TH);
    uint ty = r / TX;
    uint tx = r - ty * TX;
    int ox0 = int(gid.x) * TW;
    int oy0 = int(gid.y) * TH;
    uint co0 = gid.z * COUTG;
    int ix0 = ox0 * STRIDE - PADK;
    int iy0 = oy0 * STRIDE - PADK;

    float acc[PX][K];
    [unroll] for (int j = 0; j < PX; j++)
        [unroll] for (int k = 0; k < K; k++)
            acc[j][k] = 0.0f;

    for (uint ch = 0; ch < CIN / CC; ch++)
    {
        uint c0 = ch * CC;
        for (uint i = gi; i < NPIX; i += NT)
        {
            int iy = int(i / IW);
            int ix = int(i) - iy * IW;
            int gx = ix0 + ix;
            int gy = iy0 + iy;
            float4 a = 0.0f;
            float4 b = 0.0f;
            if (gx >= 0 && gy >= 0 && gx < int(P.Win) && gy < int(P.Hin))
            {
#if C1 > 0
                if (c0 < C1)
                {
                    float fx = max((float(gx) + 0.5f) * P.sx - 0.5f, 0.0f);
                    float fy = max((float(gy) + 0.5f) * P.sy - 0.5f, 0.0f);
                    int x0 = int(fx);
                    int y0 = int(fy);
                    float lx = fx - float(x0);
                    float ly = fy - float(y0);
                    int x1 = x0 + (x0 < int(P.Wlo) - 1 ? 1 : 0);
                    int y1 = y0 + (y0 < int(P.Hlo) - 1 ? 1 : 0);
                    float4 a00, b00, a01, b01, a10, b10, a11, b11;
                    load8(inLo, ((uint(y0) * P.Wlo + uint(x0)) * C1 + c0) * ESZ, a00, b00 KIND(1));
                    load8(inLo, ((uint(y0) * P.Wlo + uint(x1)) * C1 + c0) * ESZ, a01, b01 KIND(1));
                    load8(inLo, ((uint(y1) * P.Wlo + uint(x0)) * C1 + c0) * ESZ, a10, b10 KIND(1));
                    load8(inLo, ((uint(y1) * P.Wlo + uint(x1)) * C1 + c0) * ESZ, a11, b11 KIND(1));
                    a = (1.0f - ly) * ((1.0f - lx) * a00 + lx * a01) + ly * ((1.0f - lx) * a10 + lx * a11);
                    b = (1.0f - ly) * ((1.0f - lx) * b00 + lx * b01) + ly * ((1.0f - lx) * b10 + lx * b11);
                }
                else
#endif
                {
                    load8(inA, ((uint(gy) * P.Win + uint(gx)) * CS + (c0 - C1)) * ESZ, a, b KIND(2));
                }
            }
            sIn[0][i] = a;
            sIn[1][i] = b;
        }
        uint wbase = P.wofs * 4 + (ch * COUT + co0) * TAPS * 2 * 16;
        for (uint i = gi; i < COUTG * TAPS * 2; i += NT)
#if DEBUGOOB
            sW[i & 1][i >> 1] = chk(3, wbase + i * 16, 16, wSize) ? asfloat(wts.Load4(wbase + i * 16)) : float4(0.0f);
#else
            sW[i & 1][i >> 1] = asfloat(wts.Load4(wbase + i * 16));
#endif
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (int ky = 0; ky < KS; ky++)
        {
            [unroll] for (int kx = 0; kx < KS; kx++)
            {
                float4 xa[PX];
                float4 xb[PX];
                [unroll] for (int j = 0; j < PX; j++)
                {
                    uint pi = (ty * STRIDE + ky) * IW + (tx + j * TX) * STRIDE + kx;
                    xa[j] = sIn[0][pi];
                    xb[j] = sIn[1][pi];
                }
                [unroll] for (int k = 0; k < K; k++)
                {
                    uint wi = (tk * K + k) * TAPS + ky * KS + kx;
                    float4 wa = sW[0][wi];
                    float4 wb = sW[1][wi];
                    [unroll] for (int j = 0; j < PX; j++)
                    {
                        float s = acc[j][k];
                        s = mad(xa[j].x, wa.x, s); s = mad(xa[j].y, wa.y, s); s = mad(xa[j].z, wa.z, s); s = mad(xa[j].w, wa.w, s);
                        s = mad(xb[j].x, wb.x, s); s = mad(xb[j].y, wb.y, s); s = mad(xb[j].z, wb.z, s); s = mad(xb[j].w, wb.w, s);
                        acc[j][k] = s;
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint cb = co0 + tk * K;
    float bias[K];
    [unroll] for (int k = 0; k < K; k++)
#if DEBUGOOB
        bias[k] = chk(5, (P.bofs + cb + k) * 4, 4, wSize) ? asfloat(wts.Load((P.bofs + cb + k) * 4)) : 0.0f;
#else
        bias[k] = asfloat(wts.Load((P.bofs + cb + k) * 4));
#endif
    [unroll] for (int j = 0; j < PX; j++)
    {
        int ox = ox0 + int(tx) + j * TX;
        int oy = oy0 + int(ty);
        if (ox < int(P.Wout) && oy < int(P.Hout))
        {
            float v[K];
            [unroll] for (int k = 0; k < K; k++)
                v[k] = act(acc[j][k] + bias[k]);
            uint pix = uint(oy) * P.Wout + uint(ox);
#if OUTF32 || TF32
            [unroll] for (int q = 0; q < K / 4; q++)
#if DEBUGOOB
                if (chk(6, (pix * COUT + cb + q * 4) * 4, 16, oSize))
#endif
                outB.Store4((pix * COUT + cb + q * 4) * 4, asuint(float4(v[q * 4], v[q * 4 + 1], v[q * 4 + 2], v[q * 4 + 3])));
#else
            [unroll] for (int q = 0; q < K / 8; q++)
#if DEBUGOOB
                if (chk(6, (pix * COUT + cb + q * 8) * 2, 16, oSize))
#endif
                outB.Store4((pix * COUT + cb + q * 8) * 2,
                            uint4(pack2(v[q * 8], v[q * 8 + 1]), pack2(v[q * 8 + 2], v[q * 8 + 3]),
                                  pack2(v[q * 8 + 4], v[q * 8 + 5]), pack2(v[q * 8 + 6], v[q * 8 + 7])));
#endif
        }
    }
}
