// Open RR release preparation (2026-12-16): the plain network's layers with PX 1 (45 x 80 and 23 x 40) on Vulkan, without
// shared memory or barriers. The usual kernel (nn_conv.slang) lost the RTX 5070 at down.2.0 on Vulkan
// (VK_ERROR_DEVICE_LOST; fine on D3D12 and lavapipe, cause unknown). Written by the outside review: first W2
// (an outside review), then this faster S1 (its speed review): 128-bit loads and stores
// (StructuredBuffer<uint4 / float4>), each thread two pixels side by side, 64 threads. The same Params, bindings 0..4 and
// dispatch grid as nn_conv.slang, so the runners need no change. build_spv.py runs spirv-opt -O on it (as checked on the
// GPU). 5070: network 2.70 -> 1.62 ms (fp16), 3.96 -> 1.70 ms (fp32); D3D12 1.02 ms.
#ifndef TF32
#define TF32 0
#endif
#ifndef IN_UAV
#define IN_UAV 0
#endif
#ifndef DEBUGOOB
#define DEBUGOOB 0
#endif

#define CC 8
#define PXB 2
#define TXB (TW / PXB)
#define TK (COUTG / K)
#define NTB (TXB * TH * TK)
#define TAPS (KS * KS)
#define PADK (KS / 2)
#define CS (CIN - C1)

struct Params
{
    uint Win;
    uint Hin;
    uint Wout;
    uint Hout;
    uint Wlo;
    uint Hlo;
    uint wofs;
    uint bofs;
    float sx;
    float sy;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<Params> gP : register(b0);
#if IN_UAV
typedef RWStructuredBuffer<uint4> InBuf;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint4> inA : register(u1);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> inLo : register(u2);
#else
typedef StructuredBuffer<uint4> InBuf;
[[vk::binding(0, 0)]] StructuredBuffer<uint4> inA : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint4> inLo : register(t1);
#endif
[[vk::binding(2, 0)]] StructuredBuffer<float4> wts : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint4> outB : register(u0);

#if DEBUGOOB
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> dbg : register(u7);
static uint3 gGid;
static uint gGi;
bool chkV4(uint kind, uint idx4, uint n4, uint len4)
{
    if (idx4 + n4 <= len4 && idx4 + n4 >= idx4)
        return true;
    uint old;
    InterlockedAdd(dbg[65 + kind], 1u);
    InterlockedAdd(dbg[0], 1u, old);
    if (old < 16)
    {
        dbg[1 + old * 4] = kind;
        dbg[2 + old * 4] = idx4 * 16;
        dbg[3 + old * 4] = len4 * 16;
        dbg[4 + old * 4] = (gGid.x & 0xffu) | ((gGid.y & 0xffu) << 8) | ((gGid.z & 0xffu) << 16) | (gGi << 24);
    }
    return false;
}
uint lenOf(InBuf b) { uint n, s; b.GetDimensions(n, s); return n; }
#endif

#if DEBUGOOB
#define KIND(k) , k
void load8(InBuf b, uint elem8Idx, out float4 lo, out float4 hi, uint kind)
#else
#define KIND(k)
void load8(InBuf b, uint elem8Idx, out float4 lo, out float4 hi)
#endif
{
#if TF32
    uint idx4 = elem8Idx * 2;
#if DEBUGOOB
    if (!chkV4(kind, idx4, 2u, lenOf(b)))
    {
        lo = float4(0.0f);
        hi = float4(0.0f);
        return;
    }
#endif
    lo = asfloat(b[idx4]);
    hi = asfloat(b[idx4 + 1]);
#else
    uint idx4 = elem8Idx;
#if DEBUGOOB
    if (!chkV4(kind, idx4, 1u, lenOf(b)))
    {
        lo = float4(0.0f);
        hi = float4(0.0f);
        return;
    }
#endif
    uint4 u = b[idx4];
    lo = float4(f16tof32(u.x), f16tof32(u.x >> 16), f16tof32(u.y), f16tof32(u.y >> 16));
    hi = float4(f16tof32(u.z), f16tof32(u.z >> 16), f16tof32(u.w), f16tof32(u.w >> 16));
#endif
}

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

void fetchInA(int gx, int gy, uint Win, uint Hin, uint cOff8, out float4 xa, out float4 xb)
{
    if (gx >= 0 && gy >= 0 && gx < int(Win) && gy < int(Hin))
        load8(inA, (uint(gy) * Win + uint(gx)) * (CS / 8) + cOff8, xa, xb KIND(2));
    else
    {
        xa = float4(0.0f);
        xb = float4(0.0f);
    }
}

#if C1 > 0
void fetchInLo(int gx, int gy, uint Win, uint Hin, uint Wlo, uint Hlo, float sx, float sy,
               int y0, int y1, float ly, uint c8, out float4 xa, out float4 xb)
{
    if (gx >= 0 && gy >= 0 && gx < int(Win) && gy < int(Hin))
    {
        float fx = max((float(gx) + 0.5f) * sx - 0.5f, 0.0f);
        int x0 = int(fx);
        float lx = fx - float(x0);
        int x1 = x0 + (x0 < int(Wlo) - 1 ? 1 : 0);
        uint row0 = uint(y0) * Wlo;
        uint row1 = uint(y1) * Wlo;
        uint stride8 = C1 / 8;
        float4 a00, b00, a01, b01, a10, b10, a11, b11;
        load8(inLo, (row0 + uint(x0)) * stride8 + c8, a00, b00 KIND(1));
        load8(inLo, (row0 + uint(x1)) * stride8 + c8, a01, b01 KIND(1));
        load8(inLo, (row1 + uint(x0)) * stride8 + c8, a10, b10 KIND(1));
        load8(inLo, (row1 + uint(x1)) * stride8 + c8, a11, b11 KIND(1));
        float omlx = 1.0f - lx;
        float omly = 1.0f - ly;
        xa = omly * (omlx * a00 + lx * a01) + ly * (omlx * a10 + lx * a11);
        xb = omly * (omlx * b00 + lx * b01) + ly * (omlx * b10 + lx * b11);
    }
    else
    {
        xa = float4(0.0f);
        xb = float4(0.0f);
    }
}
#endif

void macTap2(uint w4base, float4 x0a, float4 x0b, float4 x1a, float4 x1b,
             inout float4 p0_0, inout float4 p0_1, inout float4 p1_0, inout float4 p1_1
#if DEBUGOOB
             , uint wLen4
#endif
)
{
    // Weights layout: [ch][cout][tap][2 float4]. Consecutive output channels are TAPS * 2 float4 apart.
    const uint wstep4 = TAPS * 2;
#if DEBUGOOB
#define LW4(idx) (chkV4(3, (idx), 1u, wLen4) ? wts[(idx)] : float4(0.0f))
#else
#define LW4(idx) (wts[(idx)])
#endif
    float4 wa, wb;
    wa = LW4(w4base + 0 * wstep4); wb = LW4(w4base + 0 * wstep4 + 1);
    p0_0.x += dot(x0a, wa) + dot(x0b, wb); p1_0.x += dot(x1a, wa) + dot(x1b, wb);

    wa = LW4(w4base + 1 * wstep4); wb = LW4(w4base + 1 * wstep4 + 1);
    p0_0.y += dot(x0a, wa) + dot(x0b, wb); p1_0.y += dot(x1a, wa) + dot(x1b, wb);

    wa = LW4(w4base + 2 * wstep4); wb = LW4(w4base + 2 * wstep4 + 1);
    p0_0.z += dot(x0a, wa) + dot(x0b, wb); p1_0.z += dot(x1a, wa) + dot(x1b, wb);

    wa = LW4(w4base + 3 * wstep4); wb = LW4(w4base + 3 * wstep4 + 1);
    p0_0.w += dot(x0a, wa) + dot(x0b, wb); p1_0.w += dot(x1a, wa) + dot(x1b, wb);

    wa = LW4(w4base + 4 * wstep4); wb = LW4(w4base + 4 * wstep4 + 1);
    p0_1.x += dot(x0a, wa) + dot(x0b, wb); p1_1.x += dot(x1a, wa) + dot(x1b, wb);

    wa = LW4(w4base + 5 * wstep4); wb = LW4(w4base + 5 * wstep4 + 1);
    p0_1.y += dot(x0a, wa) + dot(x0b, wb); p1_1.y += dot(x1a, wa) + dot(x1b, wb);

    wa = LW4(w4base + 6 * wstep4); wb = LW4(w4base + 6 * wstep4 + 1);
    p0_1.z += dot(x0a, wa) + dot(x0b, wb); p1_1.z += dot(x1a, wa) + dot(x1b, wb);

    wa = LW4(w4base + 7 * wstep4); wb = LW4(w4base + 7 * wstep4 + 1);
    p0_1.w += dot(x0a, wa) + dot(x0b, wb); p1_1.w += dot(x1a, wa) + dot(x1b, wb);
#undef LW4
}

void storeOut8(int ox, int oy, uint Wout, uint cb, float4 v0, float4 v1
#if DEBUGOOB
               , uint oLen4
#endif
)
{
    if (ox < int(Wout))
    {
        uint pix = uint(oy) * Wout + uint(ox);
#if OUTF32 || TF32
        uint idx4 = (pix * COUT + cb) >> 2;
#if DEBUGOOB
        if (chkV4(6, idx4, 2u, oLen4))
#endif
        {
            outB[idx4] = asuint(v0);
            outB[idx4 + 1] = asuint(v1);
        }
#else
        uint idx4 = (pix * COUT + cb) >> 3;
#if DEBUGOOB
        if (chkV4(6, idx4, 1u, oLen4))
#endif
        {
            outB[idx4] = uint4(pack2(v0.x, v0.y), pack2(v0.z, v0.w), pack2(v1.x, v1.y), pack2(v1.z, v1.w));
        }
#endif
    }
}

[shader("compute")]
[numthreads(NTB, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const Params P = gP;
#if DEBUGOOB
    gGid = gid;
    gGi = gi;
    uint wLen4, wStride, oLen4, oStride;
    wts.GetDimensions(wLen4, wStride);
    outB.GetDimensions(oLen4, oStride);
#define WLENARG , wLen4
#else
#define WLENARG
#endif
    uint tk = gi / (TXB * TH);
    uint r = gi - tk * (TXB * TH);
    uint ty = r / TXB;
    uint tx = r - ty * TXB;
    int ox0 = int(gid.x) * TW + int(tx) * PXB;
    int oy = int(gid.y) * TH + int(ty);
    uint cb = gid.z * COUTG + tk * K;

    if (oy < int(P.Hout) && ox0 < int(P.Wout))
    {
        float4 p0_0 = float4(0.0f), p0_1 = float4(0.0f);
        float4 p1_0 = float4(0.0f), p1_1 = float4(0.0f);
        const uint wofs4 = P.wofs >> 2;
        const int gx0 = ox0 * STRIDE - PADK;

#if C1 > 0
        for (uint ch = 0; ch < C1 / CC; ch++)
        {
            uint chW4 = wofs4 + (ch * COUT + cb) * TAPS * 2;
            for (int ky = 0; ky < KS; ky++)
            {
                int gy = oy * STRIDE - PADK + ky;
                float fy = max((float(gy) + 0.5f) * P.sy - 0.5f, 0.0f);
                int y0 = int(fy);
                float ly = fy - float(y0);
                int y1 = y0 + (y0 < int(P.Hlo) - 1 ? 1 : 0);
                float4 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
                fetchInLo(gx0 + 0, gy, P.Win, P.Hin, P.Wlo, P.Hlo, P.sx, P.sy, y0, y1, ly, ch, r0a, r0b);
                fetchInLo(gx0 + 1, gy, P.Win, P.Hin, P.Wlo, P.Hlo, P.sx, P.sy, y0, y1, ly, ch, r1a, r1b);
                fetchInLo(gx0 + 2, gy, P.Win, P.Hin, P.Wlo, P.Hlo, P.sx, P.sy, y0, y1, ly, ch, r2a, r2b);
                fetchInLo(gx0 + 3, gy, P.Win, P.Hin, P.Wlo, P.Hlo, P.sx, P.sy, y0, y1, ly, ch, r3a, r3b);
                uint tap0 = uint(ky * KS);
                macTap2(chW4 + (tap0 + 0) * 2, r0a, r0b, r1a, r1b, p0_0, p0_1, p1_0, p1_1 WLENARG);
                macTap2(chW4 + (tap0 + 1) * 2, r1a, r1b, r2a, r2b, p0_0, p0_1, p1_0, p1_1 WLENARG);
                macTap2(chW4 + (tap0 + 2) * 2, r2a, r2b, r3a, r3b, p0_0, p0_1, p1_0, p1_1 WLENARG);
            }
        }
#endif
        for (uint ch = C1 / CC; ch < CIN / CC; ch++)
        {
            uint cOff8 = ch - (C1 / CC);
            uint chW4 = wofs4 + (ch * COUT + cb) * TAPS * 2;
            for (int ky = 0; ky < KS; ky++)
            {
                int gy = oy * STRIDE - PADK + ky;
                uint tap0 = uint(ky * KS);
#if STRIDE == 1
                float4 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
                fetchInA(gx0 + 0, gy, P.Win, P.Hin, cOff8, r0a, r0b);
                fetchInA(gx0 + 1, gy, P.Win, P.Hin, cOff8, r1a, r1b);
                fetchInA(gx0 + 2, gy, P.Win, P.Hin, cOff8, r2a, r2b);
                fetchInA(gx0 + 3, gy, P.Win, P.Hin, cOff8, r3a, r3b);
                macTap2(chW4 + (tap0 + 0) * 2, r0a, r0b, r1a, r1b, p0_0, p0_1, p1_0, p1_1 WLENARG);
                macTap2(chW4 + (tap0 + 1) * 2, r1a, r1b, r2a, r2b, p0_0, p0_1, p1_0, p1_1 WLENARG);
                macTap2(chW4 + (tap0 + 2) * 2, r2a, r2b, r3a, r3b, p0_0, p0_1, p1_0, p1_1 WLENARG);
#else
                float4 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, r4a, r4b;
                fetchInA(gx0 + 0, gy, P.Win, P.Hin, cOff8, r0a, r0b);
                fetchInA(gx0 + 1, gy, P.Win, P.Hin, cOff8, r1a, r1b);
                fetchInA(gx0 + 2, gy, P.Win, P.Hin, cOff8, r2a, r2b);
                fetchInA(gx0 + 3, gy, P.Win, P.Hin, cOff8, r3a, r3b);
                fetchInA(gx0 + 4, gy, P.Win, P.Hin, cOff8, r4a, r4b);
                macTap2(chW4 + (tap0 + 0) * 2, r0a, r0b, r2a, r2b, p0_0, p0_1, p1_0, p1_1 WLENARG);
                macTap2(chW4 + (tap0 + 1) * 2, r1a, r1b, r3a, r3b, p0_0, p0_1, p1_0, p1_1 WLENARG);
                macTap2(chW4 + (tap0 + 2) * 2, r2a, r2b, r4a, r4b, p0_0, p0_1, p1_0, p1_1 WLENARG);
#endif
            }
        }

        uint b4 = (P.bofs + cb) >> 2;
#if DEBUGOOB
        float4 bias0 = chkV4(5, b4, 1u, wLen4) ? wts[b4] : float4(0.0f);
        float4 bias1 = chkV4(5, b4 + 1, 1u, wLen4) ? wts[b4 + 1] : float4(0.0f);
#else
        float4 bias0 = wts[b4];
        float4 bias1 = wts[b4 + 1];
#endif
        float4 v0_0 = float4(act(p0_0.x + bias0.x), act(p0_0.y + bias0.y), act(p0_0.z + bias0.z), act(p0_0.w + bias0.w));
        float4 v0_1 = float4(act(p0_1.x + bias1.x), act(p0_1.y + bias1.y), act(p0_1.z + bias1.z), act(p0_1.w + bias1.w));
        float4 v1_0 = float4(act(p1_0.x + bias0.x), act(p1_0.y + bias0.y), act(p1_0.z + bias0.z), act(p1_0.w + bias0.w));
        float4 v1_1 = float4(act(p1_1.x + bias1.x), act(p1_1.y + bias1.y), act(p1_1.z + bias1.z), act(p1_1.w + bias1.w));
#if DEBUGOOB
        storeOut8(ox0,     oy, P.Wout, cb, v0_0, v0_1, oLen4);
        storeOut8(ox0 + 1, oy, P.Wout, cb, v1_0, v1_1, oLen4);
#else
        storeOut8(ox0,     oy, P.Wout, cb, v0_0, v0_1);
        storeOut8(ox0 + 1, oy, P.Wout, cb, v1_0, v1_1);
#endif
    }
#undef WLENARG
}
