// Open RR Phase 4-1 (2026-12-06): one convolution layer of the 3-B2 final network on the matrix units (Vulkan
// VK_KHR_cooperative_matrix through Slang's linalg.CoopMat; D3D12 has no usable matrix ops yet). Same layer semantics as
// nn_conv.slang: 3x3 (or 1x1) conv, stride 1 or 2, zero padding, + bias, + LeakyReLU 0.1 (ACT); with C1 > 0 the input
// is concat(bilinear upsample of `inLo` (C1 ch, align_corners=False), `inA` (CIN - C1 ch)).
//
// As a matrix product (implicit GEMM): rows = output pixels (16-pixel runs along x), columns = output channels, the
// sum over taps x input channels. Per group: a TW x TH output tile (TW a multiple of 16) and COUTG output channels;
// WM subgroups (32 lanes), each MW = (TW / 16 * TH) / WM runs of 16 pixels x all COUTG channels. Per chunk of KC input
// channels, the input tile (with the halo, fp16, pixel-major [pixel][KC]) and the chunk's weights (fp16 [tap][KC][COUTG])
// are staged in groupshared memory; the matrix units read only groupshared memory (A of one tap is a strided load, row
// stride = STRIDE pixels). Accumulation in fp32. Epilogue through groupshared memory: + bias, activation, fp16 NHWC
// stores (pixels outside the image are skipped). FUSEHEAD: the 1x1 head (16 -> 8, no activation) runs on the result
// in groupshared memory (a second matrix product) and the layer writes the network output (fp32) instead.
//
// v2 (2026-12-06): v1 loaded B (the weights) with cooperative-matrix loads straight from the buffer. On the RTX 5070
// (driver 621.24) v1's up.0.convs.0 (12 chunks, upsample input) hit an MMU fault, reproducibly, with robust buffer access
// on, while the same code with every access checked (DEBUGOOB) ran clean and found no access out of range: the fault
// came from code the driver generated, not from an index of the shader. The first fault left the GPU hung until a
// reboot. v2 has no cooperative-matrix loads from buffers, and clamps every buffer index into its buffer. v2 with the
// chunk loop left to the driver still went wrong on up.0.convs.0 (12 chunks): wrong output and a stray write into the
// DEBUGOOB buffer (no access of the shader out of range, per-kind counts all zero) - a code-generation fault of the driver
// when it unrolls that loop. With the loop kept rolled ([loop], CHUNKLOOP 1, the default) every layer is right, chained
// and end to end, with and without DEBUGOOB, and no driver errors.
//
// v3 (2026-12-06): the staging is the cost on the small layers (in v2 every chunk added ~3 us: each thread's global
// loads were issued one after another, each waiting for the last). v3 issues all of a thread's loads of a chunk at once
// into registers (Stage), then writes them to groupshared memory; with DBUF 1 (default) the loads of chunk k + 1 are in
// flight while chunk k is computed from the other half of a double buffer, and there is one barrier per chunk.
//
// Shapes (RTX 5070, fp16 in, fp32 accumulators): KC 16 & NN 16 -> 16x16x16, KC 16 & NN 8 -> 16x8x16, KC 8 -> 16x8x8.
// Compile-time defines: CIN C1 COUT STRIDE KS ACT OUTF32 TW TH WM COUTG KC NN FUSEHEAD [DEBUGOOB] [CHUNKLOOP: keep the
// loop over input-channel chunks rolled] [DBUF: double-buffered staging] [CINP CG HN: padding, below]
// Subgroup size 32 (checked by the host; where the default differs, the host requires 32 through subgroup size control).
//
// Release work (2026-12-16, docs/OPENRR_RELEASE_PLAN.md ch.3): devices whose only fp16 shape is 16x16x16 (AMD RDNA 3/4
// as far as known) run every layer with KC 16 and NN 16, padded with zeros:
//   CINP: the input channels rounded up to KC (inc.convs.0 24 -> 32, up.3.convs.0 24 -> 32); the extra channels read as 0
//         and the host packs zero weights for them (C1 stays a multiple of KC, so no chunk mixes upsample and skip)
//   CG:   the matrix columns per group, COUTG rounded up to NN (inc.convs.0: 8 -> 16); the extra columns get zero weights
//         in groupshared memory and are never stored
//   HN:   the fused head's matrix columns (8, or 16 with columns 8..15 zero)
// Their defaults (CIN, COUTG, 8) leave the kernel as it was (the RTX 5070's SPIR-V is unchanged, checked byte for byte).

using namespace linalg;

#ifndef DEBUGOOB
#define DEBUGOOB 0
#endif
#ifndef CHUNKLOOP
#define CHUNKLOOP 1
#endif
#ifndef DBUF
#define DBUF 1
#endif
#ifndef CINP
#define CINP CIN
#endif
#ifndef CG
#define CG COUTG
#endif
#ifndef HN
#define HN 8
#endif

#define KU (KC / 8)
#define NTILE (CG / NN)
#define MTR (TW / 16)
#define MTILES (MTR * TH)
#define MW (MTILES / WM)
#define NTH (32 * WM)
#define IW ((TW - 1) * STRIDE + KS)
#define IH ((TH - 1) * STRIDE + KS)
#define NPIX (IW * IH)
#define TAPS (KS * KS)
#define PADK (KS / 2)
#define CS (CIN - C1)
#define NCH (CINP / KC)
#define G8 (CG / 8)         // staged / accumulated columns, in 8s
#define GR8 (COUTG / 8)     // real (stored) columns, in 8s
#define IN_U4 (NPIX * KU)
#define SW_U4 (TAPS * KC * G8)
#define BUF_U4 (IN_U4 + SW_U4)
#define NIN ((IN_U4 + NTH - 1) / NTH)   // input elements staged per thread
#define NWS ((SW_U4 + NTH - 1) / NTH)   // weight elements staged per thread
#define ACC_U4 (MW * 16 * CG / 4)
#define Z_U4 (MW * 16 * 2)
#define H_U4 (MW * 16 * HN / 4)
#define HW_U4 (16 * HN / 8)
#define WARP_U4 (ACC_U4 + FUSEHEAD * (Z_U4 + H_U4))
#define HW_OFS (WM * WARP_U4)
#define EPI_U4 (HW_OFS + FUSEHEAD * HW_U4)
#define MAIN_U4 ((1 + DBUF) * BUF_U4)
#define SMEM_U4 (MAIN_U4 > EPI_U4 ? MAIN_U4 : EPI_U4)

typealias MatA = CoopMat<half, MemoryScope.Subgroup, 16, KC, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, KC, NN, CoopMatMatrixUse.MatrixB>;
typealias MatC = CoopMat<float, MemoryScope.Subgroup, 16, NN, CoopMatMatrixUse.MatrixAccumulator>;
typealias MatAH = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatBH = CoopMat<half, MemoryScope.Subgroup, 16, HN, CoopMatMatrixUse.MatrixB>;
typealias MatCH = CoopMat<float, MemoryScope.Subgroup, 16, HN, CoopMatMatrixUse.MatrixAccumulator>;

struct Params
{
    uint Win;    // input (and skip) resolution; with C1 > 0 also the upsampled resolution
    uint Hin;
    uint Wout;
    uint Hout;
    uint Wlo;    // upsample source resolution (C1 > 0)
    uint Hlo;
    uint wofs;   // first weight of the layer (in halves, a multiple of 8)
    uint bofs;   // first bias (in floats)
    float sx;    // Wlo / Win
    float sy;
    uint hwofs;  // FUSEHEAD: head weights (halves, a multiple of 8), [16][8]
    uint hbofs;  // FUSEHEAD: head bias (floats)
};

[[vk::push_constant]] ConstantBuffer<Params> gP;
[[vk::binding(0, 0)]] StructuredBuffer<uint4> inA;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> inLo;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> wts;   // fp16, 8 per element
[[vk::binding(3, 0)]] RWStructuredBuffer<uint4> outB;
[[vk::binding(4, 0)]] StructuredBuffer<float> bias;

groupshared uint4 sm[SMEM_U4];

// DEBUGOOB: every buffer access is checked first; an access out of range is skipped (reads give 0) and recorded in dbg:
// [0] count, then up to 16 x {kind, index, limit, group x | y << 8 | z << 16 | thread << 24}, then [65 + kind] counts.
// kinds: 1 inLo, 2 inA, 3 weights, 4 head weights, 5 bias, 6 output
#if DEBUGOOB
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> dbg;
static uint3 gGid;
static uint gGi;
bool chk(uint kind, uint idx, uint lim)
{
    if (idx < lim)
        return true;
    uint old;
    InterlockedAdd(dbg[65 + kind], 1u);   // per kind
    InterlockedAdd(dbg[0], 1u, old);
    if (old < 16)
    {
        dbg[1 + old * 4] = kind;
        dbg[2 + old * 4] = idx;
        dbg[3 + old * 4] = lim;
        dbg[4 + old * 4] = (gGid.x & 0xffu) | ((gGid.y & 0xffu) << 8) | ((gGid.z & 0xffu) << 16) | (gGi << 24);
    }
    return false;
}
#define OK(kind, idx, lim) chk(kind, idx, lim)
#else
#define OK(kind, idx, lim) true
#endif

uint lenU4(StructuredBuffer<uint4> b) { uint n, s; b.GetDimensions(n, s); return n; }

void unpack8(uint4 u, out float4 a, out float4 b)
{
    a = float4(f16tof32(u.x), f16tof32(u.x >> 16), f16tof32(u.y), f16tof32(u.y >> 16));
    b = float4(f16tof32(u.z), f16tof32(u.z >> 16), f16tof32(u.w), f16tof32(u.w >> 16));
}

// half(): round to nearest even (f32tof16 is biased on DXIL, see nn_conv.slang)
uint pack2(float a, float b)
{
    return uint(asuint16(half(a))) | (uint(asuint16(half(b))) << 16);
}

uint4 pack8(float4 a, float4 b)
{
    return uint4(pack2(a.x, a.y), pack2(a.z, a.w), pack2(b.x, b.y), pack2(b.z, b.w));
}

float4 act4(float4 v)
{
#if ACT
    return select(v > 0.0f, v, 0.1f * v);
#else
    return v;
#endif
}

// element i of the staged input tile -> image position (gx, gy) and the 8-channel part; false outside the image
bool tilePix(uint i, int ix0, int iy0, uint Win, uint Hin, out int gx, out int gy, out uint part)
{
    uint pix = i / KU;
    part = i - pix * KU;
    int iy = int(pix / IW);
    int ix = int(pix) - iy * IW;
    gx = ix0 + ix;
    gy = iy0 + iy;
    return gx >= 0 && gy >= 0 && gx < int(Win) && gy < int(Hin);
}

// bilinear source of (gx, gy) in the upsample source (align_corners=False, clamped at the edges)
void upCoords(int gx, int gy, Params P, out uint x0, out uint y0, out uint x1, out uint y1, out float lx, out float ly)
{
    float fx = max((float(gx) + 0.5f) * P.sx - 0.5f, 0.0f);
    float fy = max((float(gy) + 0.5f) * P.sy - 0.5f, 0.0f);
    x0 = min(uint(fx), P.Wlo - 1);
    y0 = min(uint(fy), P.Hlo - 1);
    lx = fx - float(x0);
    ly = fy - float(y0);
    x1 = min(x0 + 1, P.Wlo - 1);
    y1 = min(y0 + 1, P.Hlo - 1);
}

// one chunk's global data of this thread, in registers between the loads and the groupshared stores
struct Stage
{
    uint4 a[NIN];   // the input value, or the upsample's corner (x0, y0)
#if C1 > 0
    uint4 b[NIN];   // corners (x1, y0), (x0, y1), (x1, y1)
    uint4 c[NIN];
    uint4 d[NIN];
#endif
    uint4 w[NWS];
};

// issue all global loads of chunk ch (no use of the results here, so they are in flight together)
void stageLoad(inout Stage S, uint ch, Params P, int ix0, int iy0, uint co0, uint gi, uint nA, uint nLo, uint nW)
{
    const uint c0 = ch * KC;
    [ForceUnroll] for (int k = 0; k < NIN; k++)
    {
        const uint i = gi + uint(k) * NTH;
        S.a[k] = uint4(0);
#if C1 > 0
        S.b[k] = uint4(0);
        S.c[k] = uint4(0);
        S.d[k] = uint4(0);
#endif
        int gx, gy;
        uint part;
        if (i < IN_U4 && tilePix(i, ix0, iy0, P.Win, P.Hin, gx, gy, part))
        {
            const uint c = c0 + part * 8;
#if C1 > 0
            if (c0 < C1)
            {
                uint x0, y0, x1, y1;
                float lx, ly;
                upCoords(gx, gy, P, x0, y0, x1, y1, lx, ly);
                uint i00 = ((y0 * P.Wlo + x0) * C1 + c) / 8, i01 = ((y0 * P.Wlo + x1) * C1 + c) / 8;
                uint i10 = ((y1 * P.Wlo + x0) * C1 + c) / 8, i11 = ((y1 * P.Wlo + x1) * C1 + c) / 8;
                if (OK(1, i00, nLo))
                    S.a[k] = inLo[min(i00, nLo - 1)];
                if (OK(1, i01, nLo))
                    S.b[k] = inLo[min(i01, nLo - 1)];
                if (OK(1, i10, nLo))
                    S.c[k] = inLo[min(i10, nLo - 1)];
                if (OK(1, i11, nLo))
                    S.d[k] = inLo[min(i11, nLo - 1)];
            }
            else
#endif
            {
                uint ia = ((uint(gy) * P.Win + uint(gx)) * CS + (c - C1)) / 8;
#if CINP != CIN
                if (c - C1 < CS && OK(2, ia, nA))   // the padding channels (c >= CIN) stay 0
#else
                if (OK(2, ia, nA))
#endif
                    S.a[k] = inA[min(ia, nA - 1)];
            }
        }
    }
    // the chunk's weights: global [chunk][tap][KC][COUT] -> groupshared [tap][KC][COUTG]
    const uint wbase = (P.wofs + ch * TAPS * KC * COUT + co0) / 8;
    [ForceUnroll] for (int k = 0; k < NWS; k++)
    {
        const uint i = gi + uint(k) * NTH;
        S.w[k] = uint4(0);
        if (i < SW_U4)
        {
            uint row = i / G8;   // tap * KC + k
            uint j = i - row * G8;
            uint iw = wbase + row * (COUT / 8) + j;
#if CG != COUTG
            if (j < GR8 && OK(3, iw, nW))   // the padding columns stay 0
#else
            if (OK(3, iw, nW))
#endif
                S.w[k] = wts[min(iw, nW - 1)];
        }
    }
}

// write chunk ch from the registers to the groupshared buffer at `base` (input tile, then the weights)
void stageStore(Stage S, uint ch, uint base, Params P, int ix0, int iy0, uint gi)
{
    [ForceUnroll] for (int k = 0; k < NIN; k++)
    {
        const uint i = gi + uint(k) * NTH;
        if (i < IN_U4)
        {
            uint4 v = S.a[k];
#if C1 > 0
            if (ch * KC < C1)
            {
                // outside the image all four corners are 0, so the blend is 0 too
                int gx, gy;
                uint part;
                tilePix(i, ix0, iy0, P.Win, P.Hin, gx, gy, part);
                uint x0, y0, x1, y1;
                float lx, ly;
                upCoords(gx, gy, P, x0, y0, x1, y1, lx, ly);
                float4 a00, b00, a01, b01, a10, b10, a11, b11;
                unpack8(S.a[k], a00, b00);
                unpack8(S.b[k], a01, b01);
                unpack8(S.c[k], a10, b10);
                unpack8(S.d[k], a11, b11);
                float4 a = (1.0f - ly) * ((1.0f - lx) * a00 + lx * a01) + ly * ((1.0f - lx) * a10 + lx * a11);
                float4 b = (1.0f - ly) * ((1.0f - lx) * b00 + lx * b01) + ly * ((1.0f - lx) * b10 + lx * b11);
                v = pack8(a, b);
            }
#endif
            sm[base + i] = v;
        }
    }
    [ForceUnroll] for (int k = 0; k < NWS; k++)
    {
        const uint i = gi + uint(k) * NTH;
        if (i < SW_U4)
            sm[base + IN_U4 + i] = S.w[k];
    }
}

[shader("compute")]
[numthreads(NTH, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const Params P = gP;
    const uint warp = gi / 32;
    const uint lane = gi - warp * 32;
    const int ox0 = int(gid.x) * TW;
    const int oy0 = int(gid.y) * TH;
    const uint co0 = gid.z * COUTG;
    const int ix0 = ox0 * STRIDE - PADK;
    const int iy0 = oy0 * STRIDE - PADK;
#if DEBUGOOB
    gGid = gid;
    gGi = gi;
#endif
    // buffer lengths (elements): every index is clamped into its buffer, so no access can leave it
    const uint nA = lenU4(inA);
    const uint nLo = lenU4(inLo);
    const uint nW = lenU4(wts);
    uint nB, nO, st_;
    bias.GetDimensions(nB, st_);
    outB.GetDimensions(nO, st_);

    MatC acc[MW * NTILE];
    [ForceUnroll] for (int t = 0; t < MW * NTILE; t++)
        acc[t] = MatC(0.0f);

    Stage S;
    stageLoad(S, 0, P, ix0, iy0, co0, gi, nA, nLo, nW);
    stageStore(S, 0, 0, P, ix0, iy0, gi);
    GroupMemoryBarrierWithGroupSync();

#if CHUNKLOOP
    [loop]
#endif
    for (uint ch = 0; ch < NCH; ch++)
    {
#if DBUF
        const uint cur = (ch & 1) * BUF_U4;
        const bool more = ch + 1 < NCH;
        if (more)
            stageLoad(S, ch + 1, P, ix0, iy0, co0, gi, nA, nLo, nW);   // in flight during the products below
#else
        const uint cur = 0;
#endif
        [ForceUnroll] for (int ky = 0; ky < KS; ky++)
        {
            [ForceUnroll] for (int kx = 0; kx < KS; kx++)
            {
                const uint tap = uint(ky * KS + kx);
                MatB b[NTILE];
                [ForceUnroll] for (int nt = 0; nt < NTILE; nt++)
                    b[nt] = MatB.Load<CoopMatMatrixLayout.RowMajor, uint4>(sm, cur + IN_U4 + tap * KC * G8 + uint(nt * NN / 8), G8);
                [ForceUnroll] for (int m = 0; m < MW; m++)
                {
                    uint mt = warp * MW + uint(m);
                    uint r = mt / MTR;
                    uint s = mt - r * MTR;
                    uint p0 = (r * STRIDE + uint(ky)) * IW + s * 16 * STRIDE + uint(kx);
                    MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor, uint4>(sm, cur + p0 * KU, STRIDE * KU);
                    [ForceUnroll] for (int nt = 0; nt < NTILE; nt++)
                        acc[m * NTILE + nt] = coopMatMulAdd<float, false>(a, b[nt], acc[m * NTILE + nt]);
                }
            }
        }
#if DBUF
        // the other half was last read in chunk ch - 1, before the previous barrier
        if (more)
            stageStore(S, ch + 1, ((ch + 1) & 1) * BUF_U4, P, ix0, iy0, gi);
        GroupMemoryBarrierWithGroupSync();
#else
        GroupMemoryBarrierWithGroupSync();   // everyone is done with the buffer (also before the epilogue)
        if (ch + 1 < NCH)
        {
            stageLoad(S, ch + 1, P, ix0, iy0, co0, gi, nA, nLo, nW);
            stageStore(S, ch + 1, 0, P, ix0, iy0, gi);
            GroupMemoryBarrierWithGroupSync();
        }
#endif
    }

    // epilogue: accumulators -> groupshared (per subgroup: [MW * 16 pixels][COUTG] fp32)
    const uint wb = warp * WARP_U4;
    [ForceUnroll] for (int m = 0; m < MW; m++)
        [ForceUnroll] for (int nt = 0; nt < NTILE; nt++)
            acc[m * NTILE + nt].Store<CoopMatMatrixLayout.RowMajor, uint4>(sm, wb + uint(m * 16 * CG + nt * NN) / 4, CG / 4);
#if FUSEHEAD
    // the head's weights ([16][8] fp16 = 16 x uint4; with HN 16 each row padded with 8 zeros), staged once by the first subgroup
    if (warp == 0 && lane < 16)
    {
        uint ih = P.hwofs / 8 + lane;
        uint4 w = 0;
        if (OK(4, ih, nW))
            w = wts[min(ih, nW - 1)];
#if HN == 8
        sm[HW_OFS + lane] = w;
#else
        sm[HW_OFS + lane * 2] = w;
        sm[HW_OFS + lane * 2 + 1] = uint4(0);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
#else
    GroupMemoryBarrierWithWaveSync();
#endif

    for (uint i = lane; i < MW * 16 * GR8; i += 32)
    {
        uint p = i / GR8;
        uint q = i - p * GR8;
        uint m = p / 16;
        uint px = p - m * 16;
        uint mt = warp * MW + m;
        uint r = mt / MTR;
        uint s = mt - r * MTR;
        int ox = ox0 + int(s * 16 + px);
        int oy = oy0 + int(r);
        float4 va = asfloat(sm[wb + p * (CG / 4) + q * 2]);
        float4 vb = asfloat(sm[wb + p * (CG / 4) + q * 2 + 1]);
        uint cb = P.bofs + co0 + q * 8;
        if (!OK(5, cb + 7, nB) || cb + 7 >= nB)
            cb = 0;
        va = act4(va + float4(bias[cb], bias[cb + 1], bias[cb + 2], bias[cb + 3]));
        vb = act4(vb + float4(bias[cb + 4], bias[cb + 5], bias[cb + 6], bias[cb + 7]));
#if FUSEHEAD
        sm[wb + ACC_U4 + p * 2 + q] = pack8(va, vb);   // Z (16 ch, fp16) for the head
#else
        if (ox < int(P.Wout) && oy < int(P.Hout))
        {
            uint o = (uint(oy) * P.Wout + uint(ox)) * COUT + co0 + q * 8;
#if OUTF32
            if (OK(6, o / 4 + 1, nO) && o / 4 + 1 < nO)
            {
                outB[o / 4] = asuint(va);
                outB[o / 4 + 1] = asuint(vb);
            }
#else
            if (OK(6, o / 8, nO) && o / 8 < nO)
                outB[o / 8] = pack8(va, vb);
#endif
        }
#endif
    }

#if FUSEHEAD
    // the head: out (16 px x 8) = Z (16 px x 16) x Wh (16 x 8) + bias, fp32 NHWC
    GroupMemoryBarrierWithWaveSync();
    MatBH bh = MatBH.Load<CoopMatMatrixLayout.RowMajor, uint4>(sm, HW_OFS, HN / 8);
    [ForceUnroll] for (int m = 0; m < MW; m++)
    {
        MatAH a = MatAH.Load<CoopMatMatrixLayout.RowMajor, uint4>(sm, wb + ACC_U4 + uint(m * 16 * 2), 2);
        MatCH c = MatCH(0.0f);
        c = coopMatMulAdd<float, false>(a, bh, c);
        c.Store<CoopMatMatrixLayout.RowMajor, uint4>(sm, wb + ACC_U4 + Z_U4 + uint(m * 16 * HN / 4), HN / 4);
    }
    GroupMemoryBarrierWithWaveSync();
    for (uint i = lane; i < MW * 16 * 2; i += 32)
    {
        uint p = i / 2;
        uint q = i - p * 2;
        uint m = p / 16;
        uint px = p - m * 16;
        uint mt = warp * MW + m;
        uint r = mt / MTR;
        uint s = mt - r * MTR;
        int ox = ox0 + int(s * 16 + px);
        int oy = oy0 + int(r);
        if (ox < int(P.Wout) && oy < int(P.Hout))
        {
            uint hb = P.hbofs + q * 4;
            if (!OK(5, hb + 3, nB) || hb + 3 >= nB)
                hb = 0;
            float4 v = asfloat(sm[wb + ACC_U4 + Z_U4 + p * (HN / 4) + q]) + float4(bias[hb], bias[hb + 1], bias[hb + 2], bias[hb + 3]);
            uint oi = (uint(oy) * P.Wout + uint(ox)) * 2 + q;
            if (OK(6, oi, nO) && oi < nO)
                outB[oi] = asuint(v);
        }
    }
#endif
}
