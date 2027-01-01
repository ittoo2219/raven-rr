// Open RR Phase 4-4 (2026-12-07): the backend-free host side of the passes' runners, shared by pass_run.cpp (Vulkan)
// and pass_run_d3d12.cpp (D3D12), moved out of pass_run.cpp unchanged: the reference files, the numbers, the passes'
// buffers and arena layout (PassesCore), the network's weights and the VRAM plan, and the check / closed loop / timing
// runs (Drive). See pass_run.cpp for what the runs do.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <chrono>
#include <vector>

#include "../nn/nn_net.h"   // the network's tensors and layers (portable: <string>, <vector>)
#include "version.h"        // release, model, the weights' hash

namespace fs = std::filesystem;

#ifdef PASS_HOST_THROW   // 4-5: the Unity plugin must not end the Editor's process
#include <stdexcept>
[[noreturn]] static void Die(const std::string& m) { throw std::runtime_error(m); }
#else
static void Die(const std::string& m) { std::fprintf(stderr, "%s\n", m.c_str()); std::exit(1); }
#endif

// The runners' exit codes (2027-01-01; before, a failed check or loop ended with 0). When several apply: 1 and 3 end the run
// at once, else the smallest. RC_HELP is part of the usage text
enum RunnerExit { RC_OK = 0, RC_CANNOT_RUN = 1, RC_LOOP = 2, RC_DEVICE_LOST = 3, RC_CHECK = 4, RC_RESET = 5, RC_REPORTS = 6 };
static const char* const RC_HELP =
    "\nexit codes: 0 everything asked for ran and passed; 1 it could not run (arguments, files, frame size, device, API error); "
    "2 closed loop FAIL; 3 the GPU device was lost; 4 check FAIL; 5 reset test FAIL; 6 out-of-range accesses (dbg variants) or "
    "validation / debug layer errors";

// the value of the option argv[i]; i moves on to it (2027-01-01; before, an option without its value at the end of the line crashed)
static const char* ArgValue(int argc, char** argv, int& i) {
    if (i + 1 >= argc) Die(std::string(argv[i]) + " needs a value");
    return argv[++i];
}

// ---------------------------------------------------------------------------------------------------- reference files
struct Index { std::map<std::string, std::pair<std::vector<int>, size_t>> e; fs::path bin; };

static Index ReadIndex(const fs::path& txt) {   // "name c h w offset" (f32, CHW)
    Index ix; ix.bin = fs::path(txt).replace_extension(".bin");
    std::ifstream f(txt);
    if (!f) Die("cannot open " + txt.string());
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream s(line); std::string n; int c, h, w; size_t off;
        if (s >> n >> c >> h >> w >> off) ix.e[n] = {{c, h, w}, off};
    }
    return ix;
}

static std::vector<float> ReadAt(const fs::path& bin, size_t off, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(bin, std::ios::binary);
    if (!f) Die("cannot open " + bin.string());
    f.seekg((std::streamoff)off);
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
    if ((size_t)f.gcount() != n * 4) Die("short read " + bin.string());
    return v;
}

static std::vector<float> ReadTensor(const Index& ix, const std::string& name) {
    auto it = ix.e.find(name);
    if (it == ix.e.end()) Die(ix.bin.string() + ": no tensor " + name);
    auto& [shape, off] = it->second;
    return ReadAt(ix.bin, off, (size_t)shape[0] * shape[1] * shape[2]);
}

static std::string ReadText(const fs::path& p) {
    std::ifstream f(p);
    if (!f) Die("cannot open " + p.string());
    std::stringstream s; s << f.rdbuf(); return s.str();
}

// all numbers of the value of "key" (a number or nested arrays), in order
static std::vector<double> JsonNumbers(const std::string& t, const std::string& key) {
    size_t p = t.find("\"" + key + "\"");
    if (p == std::string::npos) Die("json: no key " + key);
    p = t.find(':', p) + 1;
    while (p < t.size() && std::isspace((unsigned char)t[p])) p++;
    std::vector<double> out;
    if (t[p] != '[') { out.push_back(std::strtod(t.c_str() + p, nullptr)); return out; }
    int depth = 0;
    for (size_t i = p; i < t.size(); i++) {
        char ch = t[i];
        if (ch == '[') depth++;
        else if (ch == ']') { if (--depth == 0) break; }
        else if (ch == '-' || std::isdigit((unsigned char)ch)) {
            char* e; out.push_back(std::strtod(t.c_str() + i, &e)); i = (size_t)(e - t.c_str()) - 1;
        }
    }
    return out;
}

// planes [c0, c0 + nc) of a planar buffer of N floats per plane; of an NHWC buffer of C channels
static std::vector<float> Planes(const std::vector<float>& b, size_t N, int c0, int nc) {
    return std::vector<float>(b.begin() + (size_t)c0 * N, b.begin() + (size_t)(c0 + nc) * N);
}
static std::vector<float> FromNHWC(const std::vector<float>& b, size_t N, int C, int c0, int nc) {
    std::vector<float> o((size_t)nc * N);
    for (int c = 0; c < nc; c++)
        for (size_t p = 0; p < N; p++) o[(size_t)c * N + p] = b[p * C + c0 + c];
    return o;
}
static float H2F(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (m == 0) f = s << 31; else { float v = std::ldexp((float)m, -24); return s ? -v : v; } }
    else if (e == 31) f = (s << 31) | 0x7f800000u | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; std::memcpy(&r, &f, 4); return r;
}
// float -> fp16, round to nearest even (as DirectXMath's XMConvertFloatToHalf of nn_run_vk.cpp)
static uint16_t F2H(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u, e8 = (u >> 23) & 0xffu;
    uint32_t mant = u & 0x7fffffu;
    if (e8 == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    const int e = (int)e8 - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {   // fp16 subnormal or zero
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e), h = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        return (uint16_t)(sign | (h + ((rem > half || (rem == half && (h & 1))) ? 1u : 0u)));
    }
    uint32_t h = ((uint32_t)e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;   // a carry into the exponent is right (up to inf)
    return (uint16_t)(sign | h);
}

struct Cmp { double rel = 0, maxAbs = 0; long long nonfinite = 0; };
static Cmp Compare(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0, r = 0, m = 0; long long nf = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (!std::isfinite(a[i])) { nf++; continue; }
        double d = std::fabs((double)a[i] - b[i]);
        s += d; r += std::fabs((double)b[i]); m = std::max(m, d);
    }
    return {s / std::max(r, 1e-30), m, nf};
}
static long long CountDiff(const std::vector<float>& a, const std::vector<float>& b, double tol) {   // (a NaN of ours differs)
    long long n = 0;
    for (size_t i = 0; i < a.size(); i++) n += std::fabs((double)a[i] - b[i]) <= tol ? 0 : 1;
    return n;
}
// a number of the JSON files: null when it is not finite (JSON has no nan, and a run that went wrong is the one to look at)
struct Num { double x; };
static std::ostream& operator<<(std::ostream& o, Num n) { return std::isfinite(n.x) ? o << n.x : o << "null"; }

// ---------------------------------------------------------------------------------------------------- the passes
struct Params {
    uint32_t W, H, step, flags;              // flags: passes.slang Params
    float tanx, tany, k, c;
    float floor_, lo0, lo1, escTau;
    float alphaMin, depthCap, zMiss;
    uint32_t shift;                          // PackShift; 0: the optical axis is in the middle of the frame
};
static_assert(sizeof(Params) == 64, "push constants");

// an off-centre projection (lens shift, one eye of a stereo pair; 2027-01-01): what is added to the view ray's slopes, so the
// ray of pixel (x, y) is (a tanx + sx, b tany + sy, -1) with a = 2 (x + 0.5) / W - 1 (to the right) and
// b = 1 - 2 (y + 0.5) / H (up); two fp16 in one constant
static uint32_t PackShift(float sx, float sy) {
    return (uint32_t)F2H(std::isfinite(sx) ? sx : 0.0f) | ((uint32_t)F2H(std::isfinite(sy) ? sy : 0.0f) << 16);
}

// the network exists for one frame size (nn_net.h), so every other is refused before anything is created
static void RequireNetSize(long long W, long long H, const std::string& whose = "") {
    if (W != NET_WIDTH || H != NET_HEIGHT)
        Die(whose + "frame size " + std::to_string(W) + " x " + std::to_string(H) + " is not supported: RAVEN RR " RAVEN_RR_RELEASE " runs at " +
            std::to_string(NET_WIDTH) + " x " + std::to_string(NET_HEIGHT) + " only (the network's tables are made for that size)");
}

// the largest groupshared memory of a pass (bytes) and the threads per group: p2_atrous, footprints of (32 + 4 step) x 12
// entries of 40 bytes (step 8: 30720), 28 in the split pass of step 16; 32 x 8 threads
constexpr uint32_t PASSES_SMEM = 96 * 12 * 28, PASSES_THREADS = 256;

// the model's rule and depth input (the same numbers in v1.0 and v1.1)
static Params BaseParams(uint32_t W, uint32_t H) {
    Params p{};
    p.W = W; p.H = H; p.k = 1.0f; p.c = 0.7f; p.floor_ = 0.03f; p.lo0 = 0.0102919340133667f; p.lo1 = 0.011625498533248901f;
    p.escTau = 0.05f; p.alphaMin = 0.015625f; p.depthCap = 33.2f; p.zMiss = 1e3f;
    return p;
}

enum Bind { B_INP, B_STAT, B_GUIDE, B_LA, B_LB, B_STP, B_STN, B_XIN, B_WORK, B_RAW, B_OUT, B_DH, B_DBG, B_STPS, B_STNS, B_HV, B_STPH, B_STNH,
            B_SBP, B_SBN, N_BIND };   // B_SBP / B_SBN: the display stabilizer's history (p8_stab, 2026-12-10)
// p2_atrous is one module per pass (p2_atrous_s<i>, entry point p2_atrous); the other modules are named as their entry
static const char* ENTRIES[] = {"p0_partial", "p0_final", "p2_atrous_s0", "p2_atrous_s1", "p2_atrous_s2", "p2_atrous_s3",
                                "p2_atrous_s4", "p3_assemble", "p6_box", "p7_blend", "p8_stab"};
static const char* KINDS[] = {"?", "inp", "stat", "guide", "lightA", "lightB", "stPrev", "stNext", "xin", "work", "raw", "outp", "dh",
                              "groupshared (P2)", "stPrevS", "stNextS", "hv", "stPrevH", "stNextH", "stabPrev", "stabNext"};
constexpr uint32_t N_KINDS = 20;
static const char* BUF_NAMES[N_BIND] = {"inp", "stat", "guide", "lightA", "lightB", "stPrev", "stNext", "xin", "work", "raw", "outp", "dh", "dbg",
                                        "stPrevS", "stNextS", "hv", "stPrevH", "stNextH", "stabPrev", "stabNext"};
// passes.slang: the 24 planes of the reference's state (O_abs 6, n, N, geo, z, normal 3, ef 2, es 2, Nfs, es_rgb 6) are kept
// as 16 "T16" planes (stPrev / stNext: O 6, ef 2, es 2, es_rgb 6; fp16 with ST16, then divided by the s of the frame that
// wrote them), 4 fp32 planes (stPrevS / stNextS: n, N, z, Nfs) and 4 "TN" planes (stPrevH / stNextH: normal 3, geo; fp16
// with NH16 or ST16; 4-3 VRAM)
static const int ST_T16_FROM[16] = {0, 1, 2, 3, 4, 5, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23};
static const int ST_S_FROM[4] = {6, 7, 9, 17};
static const int ST_N_FROM[4] = {10, 11, 12, 8};
constexpr int NG = 7;   // P8 (the display stabilizer) only with PassesCore::stab
static const char* GROUPS[NG] = {"P0 stats", "P1 (in P2)", "P1+P2 A-trous x5", "P3 assemble", "P6 box (esc)", "P7 blend", "P8 stabilizer"};

static double Pct(std::vector<double> x, double p) {
    if (x.empty()) return 0;
    std::sort(x.begin(), x.end());
    return x[std::min(x.size() - 1, (size_t)(p * (double)(x.size() - 1) + 0.5))];
}

// ---------------------------------------------------------------------------------------------------- the passes (common)
// The backend-free part of the passes' host side (Phase 4-4, 2026-12-07: shared by pass_run (Vulkan) and pass_run_d3d12):
// the buffers and their arena layout, the state's ping-pong, the uploads / downloads of the checks and the order of the
// dispatches. A backend gives the buffer type (VBuf, DBuf: .off, .size), the device (Upload, Download, DownloadF) and
// Dispatch / Time.
struct Timing { std::vector<std::string> names; std::vector<std::vector<double>> seg, iso; std::vector<double> total; };

template <class Dev, class BufT>
struct PassesCore {
    Dev& v;
    uint32_t W, H, N;
    bool x32, debugOob, st16, lt16, nh16;   // passes.slang ST16 (the variant sall: state, H, v and light fp16), LT16 (prod, dbg16:
                                            // the light fp16), NH16 (prod, dbg16: the state's normal and geometry fp16)
    // 4-3 VRAM (2026-12-07): b holds the buffers that do not alternate: inp, outp, dh, dbg in their own memory (the engine's
    // inputs and the check-only outputs, not counted), stat, guide, lightA, lightB, xin, work, hv in one arena (Vulkan: a single
    // VkDeviceMemory; D3D12: a single buffer resource; buffers at offsets). The state alternates between two regions of the
    // arena (stT / stS / stH [r]): frame parity p reads region p ^ 1 (prev) and writes region p (next), no copy. raw of parity
    // p (the network's output) and the network's tensors alive at its first layer (scratch[p]) live in region p ^ 1, dead
    // once p3_assemble has read it; guide and lightA (P2 only) live in xin's memory, which p3_assemble writes after P2, and so
    // do the network's later tensors.
    BufT b[N_BIND], stT[2], stS[2], stH[2], rawP[2], scratch[2];
    int par = 0;   // this frame's parity
    uint64_t arenaSize = 0, regBase[2] = {0, 0}, regSize = 0, xinBase = 0, statNeed = 0, align = 256;
    Params base;
    long long oobTotal = 0;
    size_t ownBytes = 0;    // inp, outp, dh, dbg
    bool splitP2 = false;   // --time-split-p2: time the 5 A-trous passes as separate steps
    // 2026-12-10 (v1.1 plan 4-1): the display stabilizer (p8_stab after P7; flags 8, and 16 once its history is
    // valid). Its history sb[2] (7 planes fp32 each: S 6, N) alternates with the frame parity like the state; without it the
    // two bindings get a 256-byte placeholder each
    bool stab = false;
    BufT sb[2];

    PassesCore(Dev& d, uint32_t w, uint32_t h, const std::string& variant, bool stab_ = false)
        : v(d), W(w), H(h), N(w * h), x32(variant == "x32" || variant == "dbg"), debugOob(variant.rfind("dbg", 0) == 0),
          st16(variant == "sall"), lt16(variant == "prod" || variant == "dbg16"), nh16(variant == "prod" || variant == "dbg16"), stab(stab_) {
        RequireNetSize(W, H);   // (the derived classes create their buffers after this)
        base = BaseParams(W, H);
    }
    virtual ~PassesCore() {}
    virtual void Dispatch(const char* e, uint32_t gx, uint32_t gy, const Params& p) = 0;   // followed by a barrier
    // timestamps (ms): (a) the whole frame, `per` frames back to back in one submission, a timestamp after each step;
    // (b) each step alone, `per` times back to back between two timestamps (the mean per run; 4-1's layer timing).
    // Steps: the pass groups, with the network (netRec, if given) between P6 and P7 as in a frame of the loop. In (a) the
    // frames alternate the parity as in the loop (each reads the state the previous one wrote); (b) keeps the parity.
    virtual Timing Time(const Params& fp, int sets, int per, const std::function<void()>& netRec) = 0;

    static constexpr size_t BIND_PLANES[N_BIND] = {18, 0, 2, 6, 6, 16, 16, 0, 3, 8, 20, 2, 0, 4, 4, 7, 4, 4, 7, 7};
    uint64_t BytesOf(int k) const {
        size_t bytes = BIND_PLANES[k] * (size_t)N * (IsT16(k) ? 2 : 4);
        if ((k == B_SBP || k == B_SBN) && !stab) bytes = 256;
        if (k == B_STAT) bytes = (StatPrev() + 4) * 4;
        if (k == B_XIN) bytes = (size_t)N * 24 * (x32 ? 4 : 2);
        if (k == B_DBG) bytes = 64 * 4;
        return bytes;
    }
    // the element size of binding k in passes.slang (D3D12's structured views)
    uint32_t StrideOf(int k) const {
        if (k == B_XIN) return x32 ? 4 : 2;
        return IsT16(k) ? 2 : 4;
    }
    // the arena's layout: need(x) = the bytes the backend reserves for buffer x (>= x.size); offsets aligned to `align`
    void Place(const std::function<uint64_t(const BufT&)>& need) {
        auto up = [&](uint64_t x) { return (x + align - 1) / align * align; };
        uint64_t off = 0;
        auto put = [&](BufT& x) { x.off = off; off = up(off + need(x)); };
        for (int p = 0; p < 2; p++) { regBase[p] = off; put(stT[p]); put(stS[p]); put(stH[p]); regSize = off - regBase[p]; }
        xinBase = off; put(b[B_XIN]);
        b[B_GUIDE].off = xinBase; b[B_LA].off = up(xinBase + need(b[B_GUIDE]));
        if (b[B_LA].off + need(b[B_LA]) > xinBase + need(b[B_XIN])) Die("arena: guide + lightA do not fit in xin's memory");
        put(b[B_LB]); put(b[B_HV]); put(b[B_WORK]);
        const uint64_t statOff = off; put(b[B_STAT]); statNeed = off - statOff;
        arenaSize = off;
        for (int p = 0; p < 2; p++) {
            rawP[p].off = regBase[p ^ 1];
            if (need(rawP[p]) > regSize) Die("arena: raw does not fit in a state region");
            scratch[p].off = up(regBase[p ^ 1] + need(rawP[p]));
            scratch[p].size = regBase[p ^ 1] + regSize - scratch[p].off;
        }
        const double M = 1048576.0;
        std::printf("pass buffers: arena %.2f MB = 2 state regions x %.2f (normal + geometry %s) + xin %.2f (guide, lightA in it) + lightB %.2f "
                    "+ hv %.2f + work %.2f + stat %.3f; raw %.2f + network scratch %.2f in the previous region (alignment %llu); "
                    "own memory (engine inputs, check-only) %.2f MB\n",
                    arenaSize / M, regSize / M, IsT16(B_STPH) ? "fp16" : "fp32", need(b[B_XIN]) / M, need(b[B_LB]) / M, need(b[B_HV]) / M,
                    need(b[B_WORK]) / M, statNeed / M, need(rawP[0]) / M, scratch[0].size / M, (unsigned long long)align, ownBytes / M);
    }

    // the T16 / TL / TN buffers of passes.slang (fp16 with ST16; the light with LT16; the normal and geometry with NH16)
    bool IsT16(int k) const {
        if (k == B_LA || k == B_LB) return st16 || lt16;
        if (k == B_STPH || k == B_STNH) return st16 || nh16;
        return st16 && (k == B_STP || k == B_STN || k == B_HV);
    }
    // the buffer of binding k at frame parity p: the state's prev / next and raw alternate
    BufT& BufP(int k, int p) {
        switch (k) {
        case B_STP: return stT[p ^ 1];
        case B_STN: return stT[p];
        case B_STPS: return stS[p ^ 1];
        case B_STNS: return stS[p];
        case B_STPH: return stH[p ^ 1];
        case B_STNH: return stH[p];
        case B_RAW: return rawP[p];
        case B_SBP: return sb[p ^ 1];
        case B_SBN: return sb[p];
        default: return b[k];
        }
    }
    BufT& Buf(int k) { return BufP(k, par); }
    void Flip() { par ^= 1; }   // after a frame: the next one reads what this one wrote
    uint32_t StatPrev() const { return 4 + 4 * ((N + 255) / 256); }   // passes.slang statPrev()
    std::vector<float> Get(int k) {
        if (!IsT16(k)) return v.DownloadF(Buf(k));
        auto d = v.Download(Buf(k));
        std::vector<float> f(d.size() / 2);
        for (size_t i = 0; i < f.size(); i++) { uint16_t h; std::memcpy(&h, d.data() + i * 2, 2); f[i] = H2F(h); }
        return f;
    }
    void Put(int k, const float* d, size_t n) {
        if (!IsT16(k)) { v.Upload(Buf(k), d, n * 4); return; }
        std::vector<uint16_t> h(n);
        for (size_t i = 0; i < n; i++) h[i] = F2H(d[i]);
        v.Upload(Buf(k), h.data(), n * 2);
    }
    // the reference's 24-plane state (absolute light) into this frame's prev region (stPrev / stPrevS / stPrevH); with ST16
    // the light-like planes divided by sUp, which goes to stat[StatPrev()] as the s that wrote them (any s > 0 gives the same
    // history up to rounding)
    void PutState(const std::vector<float>& st24, float sUp) {
        std::vector<float> t((size_t)16 * N), s4((size_t)4 * N), n4((size_t)4 * N);
        for (int c = 0; c < 16; c++)
            for (size_t i = 0; i < N; i++) {
                float x = st24[(size_t)ST_T16_FROM[c] * N + i];
                t[(size_t)c * N + i] = st16 ? x / sUp : x;
            }
        for (int c = 0; c < 4; c++) {
            std::memcpy(&s4[(size_t)c * N], &st24[(size_t)ST_S_FROM[c] * N], (size_t)N * 4);
            std::memcpy(&n4[(size_t)c * N], &st24[(size_t)ST_N_FROM[c] * N], (size_t)N * 4);
        }
        Put(B_STP, t.data(), t.size());
        Put(B_STPS, s4.data(), s4.size());
        Put(B_STPH, n4.data(), n4.size());
        v.Upload(b[B_STAT], &sUp, 4, (size_t)StatPrev() * 4);
    }
    // this frame's next region as the reference's 24 planes (absolute light: with ST16 times this frame's s, stat[0])
    std::vector<float> StateNext() {
        auto t = Get(B_STN), s4 = Get(B_STNS), n4 = Get(B_STNH);
        float s = st16 ? v.DownloadF(b[B_STAT])[0] : 1.0f;
        std::vector<float> st24((size_t)24 * N, 0.0f);
        for (int c = 0; c < 16; c++)
            for (size_t i = 0; i < N; i++) {
                float x = t[(size_t)c * N + i];
                st24[(size_t)ST_T16_FROM[c] * N + i] = st16 ? x * s : x;
            }
        for (int c = 0; c < 4; c++) {
            std::memcpy(&st24[(size_t)ST_S_FROM[c] * N], &s4[(size_t)c * N], (size_t)N * 4);
            std::memcpy(&st24[(size_t)ST_N_FROM[c] * N], &n4[(size_t)c * N], (size_t)N * 4);
        }
        return st24;
    }
    // the planes of 4-2's work buffer for the checks: H 6, v, n_w, N_w, fsp 2 (from hv, work and outp: N_w is written to
    // outp plane 19 for the checks only)
    std::vector<float> WorkView() {
        auto h = Get(B_HV), w = Get(B_WORK), o19 = v.DownloadF(b[B_OUT]);
        std::vector<float> o((size_t)11 * N);
        std::memcpy(o.data(), h.data(), (size_t)7 * N * 4);
        std::memcpy(&o[(size_t)7 * N], w.data(), (size_t)N * 4);
        std::memcpy(&o[(size_t)8 * N], &o19[(size_t)19 * N], (size_t)N * 4);
        std::memcpy(&o[(size_t)9 * N], &w[(size_t)N], (size_t)2 * N * 4);
        return o;
    }

    void ClearDbg() { std::vector<uint32_t> z(64, 0); v.Upload(b[B_DBG], z.data(), z.size() * 4); }
    // reports of the DEBUGOOB build since the last call (0 for the other variants)
    long long TakeDbg(const char* what) {
        if (!debugOob) return 0;
        auto d = v.Download(b[B_DBG]);
        const uint32_t* u = reinterpret_cast<const uint32_t*>(d.data());
        if (!u[0]) return 0;
        std::printf("  !! DEBUGOOB (%s): %u out-of-range accesses (skipped); per buffer:", what, u[0]);
        for (uint32_t k = 1; k <= N_KINDS; k++) if (u[1 + k]) std::printf(" %s %u", KINDS[k], u[1 + k]);
        std::printf("\n");
        for (uint32_t k = 0; k < std::min<uint32_t>(u[0], 8); k++)
            std::printf("     %s index %u limit %u\n", KINDS[std::min<uint32_t>(u[32 + 3 * k], N_KINDS)], u[33 + 3 * k], u[34 + 3 * k]);
        oobTotal += u[0];
        ClearDbg();
        return u[0];
    }

    uint32_t GX() const { return (W + 31) / 32; }   // the per-pixel passes: numthreads(32, 4, 1)
    uint32_t GY() const { return (H + 3) / 4; }

    // the pass groups (also the timing segments): 0 P0, 1 P1, 2 P2 (the 5 A-trous passes; F ends in lightB), 3 P3, 4 P6, 5 P7,
    // 6 P8 (the display stabilizer: with flags 8 only)
    void RecordGroup(int g, const Params& fp) {
        switch (g) {
        case 0: Dispatch("p0_partial", (N + 255) / 256, 1, fp); Dispatch("p0_final", 1, 1, fp); break;
        case 1: break;   // P1 (the A-trous guide and input) is computed inside p2_atrous since 4-3
        case 2: for (uint32_t i = 0; i < 5; i++) RecordP2(i, fp); break;
        case 3: Dispatch("p3_assemble", GX(), GY(), fp); break;
        case 4: if (fp.flags & 2u) Dispatch("p6_box", GX(), GY(), fp); break;   // the checks only: p7_blend computes dh
        case 5: Dispatch("p7_blend", GX(), GY(), fp); break;
        case 6: if (fp.flags & 8u) Dispatch("p8_stab", GX(), GY(), fp); break;
        }
    }
    // one A-trous pass i (step 2^i): A -> B, B -> A, ..., A -> B (the direction is fixed in each module p2_atrous_s<i>).
    // passes.slang p2_atrous: 32 x (8 rows strided by the step) per group, ceil(H / (8 step)) x step groups in y
    void RecordP2(uint32_t i, const Params& fp) {
        Params p = fp; p.step = i; p.flags = (i & 1) ? 1u : 0u;
        const uint32_t st = 1u << i;
        static const char* names[5] = {"p2_atrous_s0", "p2_atrous_s1", "p2_atrous_s2", "p2_atrous_s3", "p2_atrous_s4"};
        Dispatch(names[i], GX(), (H + 8 * st - 1) / (8 * st) * st, p);
    }
    void RecordPre(const Params& fp) { for (int g = 0; g < 3; g++) RecordGroup(g, fp); }
    void RecordAssemble(const Params& fp) { RecordGroup(3, fp); RecordGroup(4, fp); }
    void RecordBlend(const Params& fp) { RecordGroup(5, fp); }
    // the timing steps of Time(): the pass groups, with the network between P6 and P7 (and the A-trous passes split)
    void TimingSteps(const Params& fp, const std::function<void()>& netRec, std::vector<std::function<void()>>& steps, Timing& t) {
        for (int g = 0; g < NG; g++) {
            if (g == 6 && !stab) continue;
            if (g == 5 && netRec) { steps.push_back(netRec); t.names.push_back("P5 network"); }
            if (g == 2 && splitP2) {
                for (uint32_t i = 0; i < 5; i++) {
                    steps.push_back([this, i, &fp] { RecordP2(i, fp); });
                    t.names.push_back("P2 step " + std::to_string(1u << i));
                }
                continue;
            }
            steps.push_back([this, g, &fp] { RecordGroup(g, fp); });
            t.names.push_back(GROUPS[g]);
        }
    }

    std::vector<float> Xin() {
        auto d = v.Download(b[B_XIN]);
        std::vector<float> f((size_t)N * 24);
        if (x32) std::memcpy(f.data(), d.data(), f.size() * 4);
        else for (size_t i = 0; i < f.size(); i++) { uint16_t h; std::memcpy(&h, d.data() + i * 2, 2); f[i] = H2F(h); }
        return f;
    }
};

// ---------------------------------------------------------------------------------------------------- the network (common)
struct NetParams { uint32_t Win, Hin, Wout, Hout, Wlo, Hlo, wofs, bofs; float sx, sy; uint32_t pad0, pad1; };
static_assert(sizeof(NetParams) == 48, "the plain kernel's push constants");

// PyTorch weights (OIHW) and biases, fp32: weights.txt ("name dims... off32 off16") and weights_fp32.bin of the reference
struct NetWeights {
    uint64_t fnv = 0;   // of weights_fp32.bin as read (version.h: which model it is)
    std::vector<float> all;
    std::map<std::string, std::pair<std::vector<int>, size_t>> ix;   // name -> shape, float offset
    explicit NetWeights(const fs::path& ref) {
        std::ifstream f(ref / "weights.txt");
        if (!f) Die("cannot open " + (ref / "weights.txt").string());
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream s(line); std::string nm; std::vector<long long> x; long long y;
            s >> nm; while (s >> y) x.push_back(y);
            if (x.size() < 3) continue;
            std::vector<int> shape;
            for (size_t k = 0; k + 2 < x.size(); k++) shape.push_back((int)x[k]);
            ix[nm] = {shape, (size_t)x[x.size() - 2] / 4};
        }
        std::ifstream fb(ref / "weights_fp32.bin", std::ios::binary);
        if (!fb) Die("cannot open weights_fp32.bin");
        std::vector<char> b((std::istreambuf_iterator<char>(fb)), {});
        all.resize(b.size() / 4); std::memcpy(all.data(), b.data(), all.size() * 4);
        fnv = Fnv1a64(b.data(), b.size());
    }
    // tensor `nm` of n floats: it must be in weights.txt and lie inside the file (a half-copied file was read past its end)
    const std::pair<std::vector<int>, size_t>& At(const std::string& nm, size_t n) const {
        auto it = ix.find(nm);
        if (it == ix.end()) Die("weights.txt: no tensor " + nm);
        if (it->second.second + n > all.size()) Die("weights_fp32.bin is too short: " + std::to_string(all.size() * 4) + " bytes, " + nm + " ends at " + std::to_string((it->second.second + n) * 4));
        return it->second;
    }
    const float* W(const LayerDef& Ld) const {
        auto& [shape, wo] = At(std::string(Ld.name) + ".weight", (size_t)Ld.cout * Ld.cin * Ld.ks * Ld.ks);
        if (shape.size() != 4 || shape[0] != Ld.cout || shape[1] != Ld.cin || shape[2] != Ld.ks) Die(std::string("weight shape ") + Ld.name);
        return all.data() + wo;
    }
    const float* B(const LayerDef& Ld) const { return all.data() + At(std::string(Ld.name) + ".bias", (size_t)Ld.cout).second; }
};

// Phase 4 completion criterion 3 (VRAM): what Open RR itself allocates in production, by part. The passes' arena as
// allocated (4-3 VRAM): state = the two state regions + stat; pass intermediates = the rest (xin, which also holds guide,
// lightA and the network's later tensors, lightB, hv, work; raw and the network's first tensor live in the previous state
// region). Not counted: inp (the engine's inputs), outp / dh / dbg (written for the checks only; the engine reads O from the
// state, with ST16 times s = stat[0]). The network's tensors: nnOwn is what the network of this run allocates itself (with
// --nn-alias nothing: all in the arena); nnAll / nnPeak (without reuse / the peak alive at once over the layers, head fused)
// are given for reference. stab: the display stabilizer's history (two 7-plane fp32 buffers) when it runs (2026-12-10).
struct VramPlan { double state, inter, nnAll, nnPeak, weights, nnOwn = -1, stab = 0; double Total() const { return state + inter + (nnOwn >= 0 ? nnOwn : nnAll) + weights + stab; } };
template <class PassesT> VramPlan PlanVram(const PassesT& P) {
    const double M = 1048576.0;
    VramPlan r{};
    r.state = (2.0 * (double)P.regSize + (double)P.statNeed) / M;
    r.inter = (double)(P.arenaSize - 2 * P.regSize - P.statNeed) / M;
    if (P.stab) r.stab = 2.0 * (double)P.BytesOf(B_SBP) / M;
    auto T = NetTensors(); auto L = NetLayers();
    std::vector<int> first(T.size(), 1 << 30), last(T.size(), -1);
    int step = 0;
    for (size_t i = 0; i < L.size(); i++) {
        if (std::string(L[i].name) == "head") continue;   // fused into up.3.convs.0: its output is the raw buffer
        const int out = (std::string(L[i].name) == "up.3.convs.0") ? (int)NET_OUT : L[i].out;
        for (int id : {L[i].in, L[i].lo, out}) if (id >= 0) { first[id] = std::min(first[id], step); last[id] = std::max(last[id], step); }
        step++;
    }
    double peak = 0;
    for (int s = 0; s < step; s++) {
        double live = 0;
        for (size_t id = 0; id < T.size(); id++)
            if (id != NET_X && id != NET_OUT && first[id] <= s && s <= last[id]) live += (double)T[id].c * T[id].h * T[id].w * 2;
        peak = std::max(peak, live);
    }
    for (size_t id = 0; id < T.size(); id++)
        if (id != NET_X && id != NET_OUT && last[id] >= 0) r.nnAll += (double)T[id].c * T[id].h * T[id].w * 2 / M;
    r.nnPeak = peak / M;
    for (const LayerDef& Ld : L) r.weights += ((double)Ld.cout * Ld.cin * Ld.ks * Ld.ks * 2 + Ld.cout * 4) / M;
    return r;
}

// the network between P6 and P7 of a frame: reads x_in from the passes' xin buffer, writes their raw buffer
struct NetBase {
    virtual ~NetBase() {}
    virtual void Record(int par) = 0;                            // all dispatches at frame parity par (raw alternates), each followed by a barrier
    virtual long long TakeDbg(const char*) { return 0; }        // DEBUGOOB reports since the last call
    virtual std::string Desc() const = 0;
    virtual size_t OwnTensorBytes() const = 0;                  // the tensors this network allocates itself
    virtual double WeightsMB() const { return -1; }            // the weights as allocated (MB), or -1: the VRAM plan's fp16 count
    long long oobTotal = 0;
    uint64_t weightsFnv = 0;                                    // of the weight file it was made from (version.h)
};

// ---------------------------------------------------------------------------------------------------- check
struct Row { std::string scene; int frame; std::map<std::string, double> m; };

static std::string Fmt(double x) { char s[32]; std::snprintf(s, sizeof s, "%.2e", x); return s; }

// --check's limit for each of its numbers (2027-01-01; before, they were printed and not judged), n values per plane: relative
// and absolute errors as the closed loop's criterion (fp32 1e-4, fp16 5e-3), the thresholds' flips as a share of the
// values. At least twice the worst value measured so far (RTX 5070 on Vulkan and D3D12, WARP, lavapipe)
static double CheckLimit(const std::string& k, bool f32, double n) {
    auto has = [&](const char* x) { return k.find(x) != std::string::npos; };
    if (k == "nonfinite" || k == "oob" || has(" v px")) return 0;
    if (has("fsp") && !has("maxabs")) return HUGE_VAL;   // a difference of two nearly equal logs: only its absolute error says something
    if (has("flip px") || has("gate px")) return (f32 ? 1e-4 : 5e-3) * 2 * n;   // diffuse and glossy
    if (has("flip margin")) return f32 ? 1e-5 : 1e-3;
    if (has(" dh") && !has("maxabs")) return f32 ? 1e-4 : 5e-2;   // (WARP truncates to fp16: 2.1e-2)
    return f32 ? 1e-4 : 5e-3;
}

// ---------------------------------------------------------------------------------------------------- check, loop, timing
// The runs of both runners (Phase 4-4: moved here from pass_run.cpp's main unchanged, so that D3D12 runs the same checks).
struct DriveCfg {
    bool check = false, loop = false, splitP2 = false, nnAlias = false;
    bool partNet = false;         // --nn-upto: an incomplete network, so the closed loop's verdict is not in the exit code
    bool cpuImpl = true;          // a software implementation (lavapipe, WARP): the times say nothing about a GPU
    int timeSets = 0, timePer = 25, timeFrame = 2, loopFrames = 64;
    int resetTest = 0;            // --reset-test K (2027-01-01): flags 32 after K frames against a fresh start, bit for bit
    std::string timeScene, netArg, variant, jsonOut, sceneOnly, devName;   // timeScene "": 10048 where the reference has it, else the first scene
    std::vector<int> frames;
    fs::path ref;
    bool validation = false;                 // the API's validation (Vulkan layer / D3D12 debug layer) was on
    const long long* valErrors = nullptr;    // its messages so far (read at the end)
    const long long* valWarnings = nullptr;
    std::function<std::string()> extraJson;  // more fields for the JSON ("key": value, ...), read at the end
    // 4-6 M4: the closed loop also writes every frame's O (exposure-normalised, 6 planes f32, frames one after another) to
    // <dumpO>/<scene>/O.bin and the frame's exposure s (P0, stat[0]) to <dumpO>/<scene>/s.json: O x s = the absolute light
    fs::path dumpO;
    // 2026-12-10 (v1.1 plan 4-1): the display stabilizer (p8_stab) after P7 in the loop and the timing (--stab). dumpStab: the
    // loop also writes per frame what the offline stabilizer check (not published) stabcheck reads, <dumpStab>/<scene>/: o_NNNN.bin (O_abs,
    // 6 planes, from the state: what p8_stab read), av_ (a 2, v), in_ (coverage, motion 2), s_ (S 6, N) and dump.json
    bool stab = false;
    fs::path dumpStab;
};

template <class Dev, class BufT>
int Drive(Dev& v, DriveCfg& c, const std::function<PassesCore<Dev, BufT>*(uint32_t, uint32_t)>& makePasses,
          const std::function<NetBase*(PassesCore<Dev, BufT>&)>& makeNetFor) {
    using PassesT = PassesCore<Dev, BufT>;
    const fs::path& ref = c.ref;
    const std::string& variant = c.variant;
    const bool check = c.check, loop = c.loop, nnAlias = c.nnAlias;
    const int timeSets = c.timeSets, timePer = c.timePer, timeFrame = c.timeFrame, loopFrames = c.loopFrames;
    const std::string& netArg = c.netArg;
    const std::vector<int>& frames = c.frames;
    if (loop && loopFrames < 1) Die("--loop-frames: at least 1");
    if (timeSets > 0 && timePer < 1) Die("--time-per: at least 1");
    const fs::path jsonDir = fs::path(c.jsonOut).parent_path();
    if (!jsonDir.empty() && !fs::is_directory(jsonDir)) Die("--json: no folder " + jsonDir.string());   // (now, not after the run)

    // ---------------------------------------------------------------- scenes
    std::vector<std::string> scenes;
    if (!fs::is_directory(ref)) Die("--ref: no folder " + ref.string());
    for (auto& e : fs::directory_iterator(ref))
        if (e.is_directory() && fs::exists(e.path() / "frames.json")) scenes.push_back(e.path().filename().string());
    std::sort(scenes.begin(), scenes.end());
    if (!c.sceneOnly.empty()) scenes = {c.sceneOnly};
    if (scenes.empty()) Die("no scenes under " + ref.string());
    const std::string timeScene = !c.timeScene.empty() ? c.timeScene : fs::exists(ref / "10048" / "frames.json") ? std::string("10048") : scenes[0];

    PassesT* P = nullptr;
    std::vector<Row> rows;
    std::map<std::string, double> worst;   // over every scene and frame
    auto keep = [&](Row& r, const std::string& k, double x) {
        r.m[k] = x;
        double& w = worst[k];
        if (std::isnan(x) || x > w) w = x;   // (a NaN stays; std::max would drop it)
    };

    for (const std::string& sid : scenes) {
        if (!check) break;
        fs::path sd = ref / sid;
        std::string fj = ReadText(sd / "frames.json");
        const int nReal = (int)JsonNumbers(fj, "n_real")[0];
        auto sPer = JsonNumbers(fj, "s_per_frame");
        auto stE = JsonNumbers(fj, "stats_engine");
        auto tanv = JsonNumbers(fj, "tan_half_fov");
        const size_t stRow = stE.size() / nReal;
        for (int f : frames) {
            fs::path st = sd / (std::string("stage_f") + (f < 10 ? "0" : "") + std::to_string(f) + ".txt");
            if (!fs::exists(st)) continue;
            Index ix = ReadIndex(st);
            const auto& shp = ix.e.at("F").first;
            const uint32_t H = (uint32_t)shp[1], W = (uint32_t)shp[2], N = W * H;
            if (!P) P = makePasses(W, H);
            if (P->W != W || P->H != H) Die("scenes of different sizes");
            const int r = std::min(f - 1, nReal - 1);
            auto inp = ReadAt(sd / "inputs.bin", (size_t)r * 18 * N * 4, (size_t)18 * N);
            if (f - 1 >= nReal) std::fill(inp.begin() + (size_t)16 * N, inp.end(), 0.0f);   // held frames: motion 0
            auto stIn = ReadTensor(ix, "state_in");
            Params fp = P->base;
            fp.tanx = (float)tanv[(size_t)r * 2]; fp.tany = (float)tanv[(size_t)r * 2 + 1];
            fp.flags |= 6u;   // passes.slang: write the outputs that only the checks read (N_w, C, a_net, gate) and O, a, v
            Row row{sid, f, {}};
            // every value that the passes wrote must be finite: Compare leaves the others out of its sums, so a picture of NaN would have
            // the relative error 0 (2027-01-01; before, only F was looked at)
            auto finite = [&](const std::vector<float>& a) {
                keep(row, "nonfinite", row.m["nonfinite"] + (double)std::count_if(a.begin(), a.end(), [](float x) { return !std::isfinite(x); }));
            };

            // ---- chained: P0 .. P6 on our own F
            v.Upload(P->b[B_INP], inp.data(), inp.size() * 4);
            P->PutState(stIn, (float)sPer[f - 1]);
            v.Begin(); P->RecordPre(fp); v.Submit();
            P->TakeDbg("P0-P2");
            auto stat = v.DownloadF(P->b[B_STAT]);
            keep(row, "P0 s rel", std::fabs(stat[0] - sPer[f - 1]) / sPer[f - 1]);
            keep(row, "P0 zmean rel", std::fabs(stat[1] - stE[(size_t)r * stRow + 1]) / std::max(1e-12, std::fabs(stE[(size_t)r * stRow + 1])));
            auto F = P->Get(B_LB);
            auto Fref = ReadTensor(ix, "F");
            finite(F);
            keep(row, "P2 F", Compare(F, Fref).rel);

            auto checkAssemble = [&](const std::string& tag) {
                v.Begin(); P->RecordAssemble(fp); v.Submit();
                P->TakeDbg(("P3-P6 " + tag).c_str());
                auto xin = P->Xin();
                auto work = P->WorkView();
                auto stN = P->StateNext();
                auto dh = v.DownloadF(P->b[B_DH]);
                finite(xin); finite(work); finite(dh);
                finite(Planes(stN, N, 7, 17));   // (O and n of the next state are P7's)
                keep(row, tag + " static", Compare(FromNHWC(xin, N, 24, 0, 15), ReadTensor(ix, "static")).rel);
                keep(row, tag + " x_in", Compare(FromNHWC(xin, N, 24, 0, 24), ReadTensor(ix, "x_in")).rel);
                keep(row, tag + " H", Compare(Planes(work, N, 0, 6), ReadTensor(ix, "H")).rel);
                keep(row, tag + " v px", (double)CountDiff(Planes(work, N, 6, 1), ReadTensor(ix, "v"), 0.5));
                keep(row, tag + " n_w", Compare(Planes(work, N, 7, 1), ReadTensor(ix, "n_w")).rel);
                keep(row, tag + " N_w", Compare(Planes(work, N, 8, 1), ReadTensor(ix, "N_w")).rel);
                // FSp is a difference of two nearly equal logs (0 at frame 2, tiny when the light is steady): its relative
                // error is dominated by rounding where it is tiny, so the absolute error (against the thresholds ~0.01) is kept
                Cmp cf = Compare(Planes(work, N, 9, 2), ReadTensor(ix, "fsp"));
                keep(row, tag + " fsp", cf.rel);
                keep(row, tag + " fsp maxabs", cf.maxAbs);
                keep(row, tag + " ef", Compare(Planes(stN, N, 13, 2), ReadTensor(ix, "ef")).rel);
                keep(row, tag + " es", Compare(Planes(stN, N, 15, 2), ReadTensor(ix, "es")).rel);
                keep(row, tag + " Nfs", Compare(Planes(stN, N, 17, 1), ReadTensor(ix, "Nfs")).rel);
                keep(row, tag + " es_rgb", Compare(Planes(stN, N, 18, 6), ReadTensor(ix, "es_rgb")).rel);
                Cmp cd = Compare(dh, ReadTensor(ix, "dh"));
                keep(row, tag + " dh", cd.rel);
                keep(row, tag + " dh maxabs", cd.maxAbs);
            };
            checkAssemble("chain");

            // ---- iso: the reference's F in lightB, then P3 .. P7 (P7 on the reference's network output)
            P->Put(B_LB, Fref.data(), Fref.size());
            P->PutState(stIn, (float)sPer[f - 1]);
            checkAssemble("iso");
            auto rawRef = ReadTensor(ix, "raw");
            std::vector<float> rawN((size_t)N * 8);
            for (int ch = 0; ch < 8; ch++) for (size_t p = 0; p < N; p++) rawN[p * 8 + ch] = rawRef[(size_t)ch * N + p];
            v.Upload(P->Buf(B_RAW), rawN.data(), rawN.size() * 4);   // raw is in the prev region: only after P3 has read it
            v.Begin(); P->RecordBlend(fp); v.Submit();
            P->TakeDbg("P7");
            auto out = v.DownloadF(P->b[B_OUT]);
            auto stN = P->StateNext();
            finite(out); finite(stN);
            keep(row, "P7 C", Compare(Planes(out, N, 9, 6), ReadTensor(ix, "C")).rel);
            keep(row, "P7 a_net", Compare(Planes(out, N, 15, 2), ReadTensor(ix, "a_net")).rel);
            auto gOurs = Planes(out, N, 17, 2), gRef = ReadTensor(ix, "gate");
            keep(row, "P7 gate px", (double)CountDiff(gOurs, gRef, 0.5));
            {   // at each pixel where the rule's gate differs: how close the reference's FSp or dh is to its threshold
                // (v never differs, so a flip is FSp crossing lo or dh crossing esc_tau)
                auto fspRef = ReadTensor(ix, "fsp"), dhRef = ReadTensor(ix, "dh");
                double margin = 0;
                for (size_t i = 0; i < gOurs.size(); i++) {
                    if (std::fabs(gOurs[i] - gRef[i]) <= 0.5) continue;
                    const double lo = i < N ? fp.lo0 : fp.lo1;
                    margin = std::max(margin, std::min(std::fabs(fspRef[i] - lo), std::fabs(dhRef[i] - (double)fp.escTau)));
                }
                keep(row, "P7 gate flip margin", margin);
            }
            auto aOurs = Planes(out, N, 6, 2), aRef = ReadTensor(ix, "a");
            keep(row, "P7 a flip px", (double)CountDiff(aOurs, aRef, 1e-2));
            keep(row, "P7 a rel", Compare(aOurs, aRef).rel);
            keep(row, "P7 O", Compare(Planes(out, N, 0, 6), ReadTensor(ix, "O")).rel);
            keep(row, "P7 n", Compare(Planes(stN, N, 6, 1), ReadTensor(ix, "n")).rel);
            keep(row, "P7 N", Compare(Planes(stN, N, 7, 1), ReadTensor(ix, "N")).rel);
            {   // N.V with an off-centre projection (Params.shift): the reference has none, so against the formula computed here
                Params off = fp;
                const double sx = 0.125, sy = -0.0625;   // exact in fp16
                off.shift = PackShift((float)sx, (float)sy);
                v.Begin(); P->RecordGroup(3, off); v.Submit();   // (the last run on this frame: it overwrites the next state)
                P->TakeDbg("P3 shift");
                std::vector<float> want(N);
                for (uint32_t i = 0; i < N; i++) {
                    const double rx = ((i % W + 0.5) / W * 2 - 1) * fp.tanx + sx, ry = (1 - (i / W + 0.5) / H * 2) * fp.tany + sy;
                    const double d = -((double)inp[(size_t)11 * N + i] * rx + (double)inp[(size_t)12 * N + i] * ry - inp[(size_t)13 * N + i]);
                    want[i] = inp[(size_t)15 * N + i] > 0.5f ? (float)std::min(std::max(d / std::sqrt(rx * rx + ry * ry + 1), 0.0), 1.0) : 0.0f;
                }
                const auto nv = FromNHWC(P->Xin(), N, 24, 12, 1);
                finite(nv);
                keep(row, "P3 shifted N.V", Compare(nv, want).rel);
            }
            keep(row, "oob", (double)P->oobTotal);
            rows.push_back(row);
            std::printf("%s f%02d: s %s zm %s | F %s | chain x_in %s H %s v %d px dh %s | iso x_in %s es_rgb %s dh %s | "
                        "P7 C %s O %s a flips %d gate %d n %s\n", sid.c_str(), f, Fmt(row.m["P0 s rel"]).c_str(),
                        Fmt(row.m["P0 zmean rel"]).c_str(), Fmt(row.m["P2 F"]).c_str(), Fmt(row.m["chain x_in"]).c_str(),
                        Fmt(row.m["chain H"]).c_str(), (int)row.m["chain v px"], Fmt(row.m["chain dh"]).c_str(),
                        Fmt(row.m["iso x_in"]).c_str(), Fmt(row.m["iso es_rgb"]).c_str(), Fmt(row.m["iso dh"]).c_str(),
                        Fmt(row.m["P7 C"]).c_str(), Fmt(row.m["P7 O"]).c_str(), (int)row.m["P7 a flip px"], (int)row.m["P7 gate px"],
                        Fmt(row.m["P7 n"]).c_str());
        }
    }
    bool checkPass = true;
    if (check) {
        if (rows.empty()) Die("--check: none of the frames asked for has intermediates (stage_fNN) under " + ref.string());
        std::printf("\nworst over %zu scene-frames (relative L1 unless 'px', 'maxabs' or 'margin'):\n", rows.size());
        std::string over;
        for (auto& [k, x] : worst) {
            const double lim = CheckLimit(k, P->x32, P->N);
            const bool ok = x <= lim;   // (false for NaN)
            std::printf("  %-20s %s%s\n", k.c_str(), Fmt(x).c_str(), ok ? "" : ("  > limit " + Fmt(lim)).c_str());
            if (!ok) over += (over.empty() ? "" : ", ") + k + " " + Fmt(x) + " (limit " + Fmt(lim) + ")";
        }
        checkPass = over.empty();
        std::printf("check: %s (%zu scene-frames)%s%s\n", checkPass ? "PASS" : "FAIL", rows.size(), checkPass ? "" : ": ", over.c_str());
    }

    // ---------------------------------------------------------------- closed loop: the passes + the network, 64 frames
    // From the reference's state before frame 1, every frame runs P0..P6, the network, P7 on the frame's inputs, and the
    // next state becomes the history of the following frame (own output, no reference fed back). Each frame's O, alpha and
    // v are compared with the PyTorch fp32 loop (ref.bin) as in 3-Z (the ONNX-era loop): O rel L1, the brightness
    // ratio per component (sum of O / sum of the reference's), |alpha difference|, v mismatches, non-finite values.
    std::string loopJson;
    bool loopPass = true;
    // the network: --net cm (4-1 matrix units) or plain; the loop uses the plain one when --net is not given
    std::unique_ptr<NetBase> net;
    auto makeNet = [&]() {
        if (net) return;
        net.reset(makeNetFor(*P));
        std::printf("%s\n", WeightsLine(net->weightsFnv).c_str());
    };
    auto makeP = [&]() {   // the passes; the size of every scene is looked at before the first one runs (2027-01-01; before, only the first's)
        for (const std::string& sid : scenes) {
            Index ix0 = ReadIndex(ref / sid / "stage_f01.txt");
            const auto& s0 = ix0.e.at("F").first;
            RequireNetSize(s0[2], s0[1], "scene " + sid + ": ");
            if (!P) P = makePasses((uint32_t)s0[2], (uint32_t)s0[1]);
        }
    };
    if (loop) {
        makeP();
        makeNet();
        const uint32_t N = P->W * P->H;
        const double thr = P->x32 ? 1e-4 : 5e-3;
        std::printf("\nclosed loop: passes %s + network %s, %d frames; criteria: O rel L1 <= %g on every frame, frame 64 / frame 16 <= 1.5 "
                    "(waived when frame 64 <= %g, a tenth of the limit), no non-finite value, brightness within 0.5%%, the history test v as the "
                    "reference's on all but 0.01%% of the pixels\n",
                    variant.c_str(), net->Desc().c_str(), loopFrames, thr, thr / 10);
        std::ostringstream js;
        js << "\"loop\": {\"network\": \"" << net->Desc() << "\", \"frames\": " << loopFrames << ", \"threshold\": " << thr
           << ", \"scenes\": [";
        int si = 0;
        for (const std::string& sid : scenes) {
            fs::path sd = ref / sid;
            std::string fj = ReadText(sd / "frames.json");
            const int nReal = (int)JsonNumbers(fj, "n_real")[0];
            auto tanv = JsonNumbers(fj, "tan_half_fov");
            auto sPer = JsonNumbers(fj, "s_per_frame");
            auto st0 = ReadTensor(ReadIndex(sd / "stage_f01.txt"), "state_in");
            P->par = 0;
            P->PutState(st0, (float)sPer[0]);
            std::vector<double> rel, brD, brG;
            double maxA = 0, wall = 0;
            long long vMis = 0, aPx01 = 0, aFlip = 0, nonfin = 0;
            std::ostringstream stj;   // at the frames with intermediates: our x_in and network output vs the reference loop's
            int nst = 0;
            std::ofstream dumpBin;
            std::vector<double> dumpS;
            fs::path stabDir;
            if (!c.dumpStab.empty()) {
                stabDir = c.dumpStab / sid;
                if (fs::exists(stabDir / "dump.json") || fs::exists(stabDir / "in_0001.bin")) Die("--dump-stab: " + stabDir.string() + " has a dump (never overwritten)");
                fs::create_directories(stabDir);
            }
            auto wrF = [](const fs::path& f, const float* d, size_t n) {
                std::ofstream o(f, std::ios::binary);
                if (!o.write(reinterpret_cast<const char*>(d), (std::streamsize)(n * 4))) Die("cannot write " + f.string());
            };
            if (!c.dumpO.empty()) {
                fs::create_directories(c.dumpO / sid);
                if (fs::exists(c.dumpO / sid / "O.bin")) Die("--dump-o: " + (c.dumpO / sid / "O.bin").string() + " exists (never overwritten)");
                dumpBin.open(c.dumpO / sid / "O.bin", std::ios::binary);
                if (!dumpBin) Die("--dump-o: cannot write " + (c.dumpO / sid / "O.bin").string());
            }
            for (int t = 1; t <= loopFrames; t++) {
                const int r = std::min(t - 1, nReal - 1);
                auto inp = ReadAt(sd / "inputs.bin", (size_t)r * 18 * N * 4, (size_t)18 * N);
                if (t - 1 >= nReal) std::fill(inp.begin() + (size_t)16 * N, inp.end(), 0.0f);   // held frames: motion 0
                v.Upload(P->b[B_INP], inp.data(), inp.size() * 4);
                Params fp = P->base;
                fp.tanx = (float)tanv[(size_t)r * 2]; fp.tany = (float)tanv[(size_t)r * 2 + 1];
                fp.flags |= 4u;   // passes.slang: write O, a, v to outp for the comparison
                if (c.stab) fp.flags |= 8u | (t > 1 ? 16u : 0u);   // the display stabilizer; its history from frame 2 on
                fs::path stp = sd / (std::string("stage_f") + (t < 10 ? "0" : "") + std::to_string(t) + ".txt");
                const bool stage = fs::exists(stp);
                std::vector<float> xinStage;
                auto c0 = std::chrono::steady_clock::now();
                v.Begin();
                for (int g = 0; g < 5; g++) P->RecordGroup(g, fp);
                if (stage && nnAlias) { v.Submit(); xinStage = P->Xin(); v.Begin(); }   // the network's tensors overwrite xin
                net->Record(P->par);
                P->RecordGroup(5, fp);
                P->RecordGroup(6, fp);   // the display stabilizer (nothing without flags 8)
                v.Submit();
                wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
                P->TakeDbg("loop");
                net->TakeDbg("loop");
                auto out = v.DownloadF(P->b[B_OUT]);
                auto rf = ReadAt(sd / "ref.bin", (size_t)(t - 1) * 9 * N * 4, (size_t)9 * N);
                auto O = Planes(out, N, 0, 6), Or = Planes(rf, N, 0, 6);
                if (dumpBin.is_open()) {
                    dumpBin.write(reinterpret_cast<const char*>(O.data()), (std::streamsize)O.size() * 4);
                    dumpS.push_back(v.DownloadF(P->b[B_STAT])[0]);
                }
                Cmp cm = Compare(O, Or);
                rel.push_back(cm.rel);
                nonfin += cm.nonfinite;
                double s[4] = {0, 0, 0, 0};
                for (size_t i = 0; i < 6 * (size_t)N; i++) { s[i < 3 * (size_t)N ? 0 : 1] += O[i]; s[i < 3 * (size_t)N ? 2 : 3] += Or[i]; }
                brD.push_back(s[0] / std::max(s[2], 1e-30)); brG.push_back(s[1] / std::max(s[3], 1e-30));
                for (size_t i = 0; i < 2 * (size_t)N; i++) {
                    const float a = out[6 * (size_t)N + i];
                    if (!std::isfinite(a)) { nonfin++; continue; }
                    const double d = std::fabs((double)a - rf[6 * (size_t)N + i]);
                    maxA = std::max(maxA, d); aPx01 += d > 0.1; aFlip += d > 1e-2;
                }
                const auto vOut = Planes(out, N, 8, 1);
                vMis += CountDiff(vOut, Planes(rf, N, 8, 1), 0.5);
                for (float x : vOut) nonfin += !std::isfinite(x);
                if (stage) {
                    Index ix = ReadIndex(stp);
                    double dx = Compare(FromNHWC(nnAlias ? xinStage : P->Xin(), N, 24, 0, 24), ReadTensor(ix, "x_in")).rel;
                    double dr = Compare(FromNHWC(v.DownloadF(P->Buf(B_RAW)), N, 8, 0, 8), ReadTensor(ix, "raw")).rel;
                    stj << (nst++ ? ", " : "") << "\"" << t << "\": {\"x_in\": " << dx << ", \"raw\": " << dr << "}";
                    std::printf("  %s f%02d: O %.2e  x_in %.2e  network output %.2e\n", sid.c_str(), t, cm.rel, dx, dr);
                }
                if (!stabDir.empty()) {   // outp planes 6, 7: a; 8: v. inp planes 15: coverage; 16, 17: motion
                    char tg[16]; std::snprintf(tg, sizeof tg, "%04d", t);
                    auto st24 = P->StateNext();
                    wrF(stabDir / (std::string("o_") + tg + ".bin"), st24.data(), (size_t)6 * N);
                    wrF(stabDir / (std::string("av_") + tg + ".bin"), &out[(size_t)6 * N], (size_t)3 * N);
                    wrF(stabDir / (std::string("in_") + tg + ".bin"), &inp[(size_t)15 * N], (size_t)3 * N);
                    auto sg = v.DownloadF(P->Buf(B_SBN));
                    wrF(stabDir / (std::string("s_") + tg + ".bin"), sg.data(), (size_t)7 * N);
                }
                P->Flip();   // the next state becomes the history (ping-pong, no copy)
            }
            if (!stabDir.empty()) {
                std::ofstream dj(stabDir / "dump.json");
                dj << "{\"scene\": \"" << sid << "\", \"frames\": " << loopFrames << ", \"W\": " << P->W << ", \"H\": " << P->H
                   << ", \"device\": \"" << c.devName << "\", \"variant\": \"" << variant << "\", \"stab\": " << (c.stab ? 1 : 0)
                   << ", \"layout\": \"planar f32 H x W; o_ O_abs 6 (the state), av_ a 2 + v, in_ coverage + motion 2, s_ S 6 + N (p8_stab)\"}\n";
            }
            if (dumpBin.is_open()) {
                dumpBin.close();
                std::ofstream sj(c.dumpO / sid / "s.json");
                sj << "{\"scene\": \"" << sid << "\", \"frames\": " << dumpS.size() << ", \"W\": " << P->W << ", \"H\": " << P->H
                   << ", \"layout\": \"O.bin: frames x 6 x H x W f32, exposure-normalised; s per frame\", \"s\": [";
                for (size_t i = 0; i < dumpS.size(); i++) { char b_[32]; std::snprintf(b_, sizeof b_, "%.9g", dumpS[i]); sj << (i ? ", " : "") << (std::isfinite(dumpS[i]) ? b_ : "null"); }
                sj << "]}\n";
            }
            double wst = *std::max_element(rel.begin(), rel.end());
            const int i16 = std::min(16, loopFrames) - 1, iL = loopFrames - 1;
            double growth = rel[iL] / std::max(rel[i16], 1e-30);
            double br = 0;
            for (size_t i = 0; i < brD.size(); i++) br = std::max(br, std::max(std::fabs(brD[i] - 1), std::fabs(brG[i] - 1)));
            bool okRel = wst <= thr, okGrowth = loopFrames < 64 || growth <= 1.5 || rel[iL] <= thr / 10, okNf = nonfin == 0, okBr = br <= 0.005;
            bool okV = (double)vMis <= 1e-4 * N * loopFrames;   // (2027-01-01; single pixels flip: the RTX 5070 has 1 in one of 8 scenes)
            bool ok = okRel && okGrowth && okNf && okBr && okV;
            loopPass &= ok;
            std::printf("%s: worst O rel L1 %.2e (frame 16 %.2e, frame %d %.2e, growth %.2f%s), brightness max |ratio - 1| %.5f%%, "
                        "max |a diff| %.3g, |a diff| > 0.1: %lld px, > 1e-2: %lld px, v mismatches %lld, non-finite %lld, %.2f s/frame -> %s%s%s%s%s%s\n",
                        sid.c_str(), wst, rel[i16], loopFrames, rel[iL], growth, (growth > 1.5 && rel[iL] <= thr / 10) ? ", waived: tiny" : "", 100 * br, maxA, aPx01, aFlip, vMis, nonfin, wall / loopFrames,
                        ok ? "PASS" : "FAIL", okRel ? "" : " (rel L1)", okGrowth ? "" : " (growth)", okNf ? "" : " (non-finite)", okBr ? "" : " (brightness)",
                        okV ? "" : " (history test)");
            std::printf("   O rel L1 by frame:");
            for (int t : {1, 2, 4, 8, 16, 17, 24, 32, 40, 48, 56, 64}) if (t <= loopFrames) std::printf(" %d:%.2e", t, rel[t - 1]);
            std::printf("\n");
            js << (si++ ? ", " : "") << "{\"scene\": \"" << sid << "\", \"n_real\": " << nReal << ", \"worst_rel_l1_O\": " << wst
               << ", \"growth_64_16\": " << growth << ", \"brightness_max_dev\": " << Num{br} << ", \"max_abs_a\": " << maxA << ", \"a_px_over_0.1\": " << aPx01
               << ", \"a_px_over_1e-2\": " << aFlip << ", \"v_mismatch\": " << vMis << ", \"nonfinite\": " << nonfin << ", \"pass\": " << (ok ? "true" : "false")
               << ", \"cpu_s_per_frame\": " << wall / loopFrames << ", \"stage\": {" << stj.str() << "}, \"rel_l1_O\": [";
            for (size_t i = 0; i < rel.size(); i++) js << (i ? ", " : "") << rel[i];
            js << "], \"bright_diffuse\": [";
            for (size_t i = 0; i < brD.size(); i++) js << (i ? ", " : "") << Num{brD[i]};
            js << "], \"bright_glossy\": [";
            for (size_t i = 0; i < brG.size(); i++) js << (i ? ", " : "") << Num{brG[i]};
            js << "]}";
        }
        js << "], \"pass\": " << (loopPass ? "true" : "false") << "}";
        loopJson = js.str();
        std::printf("closed loop: %s (%zu scenes)\n", loopPass ? "PASS" : "FAIL", scenes.size());
    }

    // ---------------------------------------------------------------- the history drop (--reset-test K, 2027-01-01)
    // A frame with flags 32 (passes.slang) must be the first frame after a start. From the zero state the scene's frames 1 and 2
    // give A and B; then, after the frames 3 .. K, frame 1's inputs with flags 32 must give A again and frame 2 B, bit for
    // bit: O, a and v, the exposure, and all that a next frame reads (the state; with --stab the stabilizer's S and N, which are
    // also what the engine shows; the 16 stays set, as in an engine that only adds the 32). Control: after K frames once more,
    // frame 1's inputs without flags 32 must not give A (else the test would prove nothing).
    std::string resetJson;
    bool resetPass = true;
    if (c.resetTest > 0) {
        makeP();
        makeNet();
        const uint32_t N = P->W * P->H;
        const int K = std::max(c.resetTest, 2);
        using Snap = std::vector<std::pair<std::string, std::vector<uint8_t>>>;
        std::printf("\nreset test: passes %s + network %s%s, flags 32 after %d frames\n", variant.c_str(), net->Desc().c_str(), c.stab ? " + stabilizer" : "", K);
        std::ostringstream js;
        js << "\"reset_test\": {\"frames\": " << K << ", \"scenes\": [";
        int si = 0;
        for (const std::string& sid : scenes) {
            fs::path sd = ref / sid;
            std::string fj = ReadText(sd / "frames.json");
            const int nReal = (int)JsonNumbers(fj, "n_real")[0];
            auto tanv = JsonNumbers(fj, "tan_half_fov");
            auto frame = [&](int t, uint32_t flags) {   // the scene's frame t with these flags; what it wrote
                const int r = std::min(t - 1, nReal - 1);
                auto inp = ReadAt(sd / "inputs.bin", (size_t)r * 18 * N * 4, (size_t)18 * N);
                if (t - 1 >= nReal) std::fill(inp.begin() + (size_t)16 * N, inp.end(), 0.0f);
                v.Upload(P->b[B_INP], inp.data(), inp.size() * 4);
                Params fp = P->base;
                fp.tanx = (float)tanv[(size_t)r * 2]; fp.tany = (float)tanv[(size_t)r * 2 + 1];
                fp.flags |= 4u | flags | (c.stab ? 8u : 0u);
                v.Begin();
                for (int g = 0; g < 5; g++) P->RecordGroup(g, fp);
                net->Record(P->par);
                P->RecordGroup(5, fp);
                P->RecordGroup(6, fp);
                v.Submit();
                P->TakeDbg("reset test");
                net->TakeDbg("reset test");
                Snap w;
                auto out = v.Download(P->b[B_OUT]);
                out.resize((size_t)9 * N * 4);   // O 6, a 2, v; the other planes belong to the checks
                w.push_back({"O a v", out});
                auto st = v.Download(P->b[B_STAT]);
                st.resize(16);
                w.push_back({"exposure", st});
                w.push_back({"state light", v.Download(P->Buf(B_STN))});
                w.push_back({"state n N z Nfs", v.Download(P->Buf(B_STNS))});
                w.push_back({"state normal geometry", v.Download(P->Buf(B_STNH))});
                if (c.stab) w.push_back({"stabilizer S N", v.Download(P->Buf(B_SBN))});
                P->Flip();
                return w;
            };
            auto differ = [&](const Snap& a, const Snap& b) {   // the bytes that differ, by part; "" when none does
                std::string d;
                for (size_t k = 0; k < a.size(); k++) {
                    long long n = 0;
                    for (size_t i = 0; i < a[k].second.size(); i++) n += a[k].second[i] != b[k].second[i];
                    if (n) d += (d.empty() ? "" : ", ") + a[k].first + " " + std::to_string(n) + " bytes";
                }
                return d;
            };
            const uint32_t on = c.stab ? 16u : 0u;
            P->par = 0;
            P->PutState(std::vector<float>((size_t)24 * N, 0.0f), 1.0f);
            const Snap A = frame(1, 0), B = frame(2, on);
            for (int t = 3; t <= K; t++) frame(t, on);
            const std::string d1 = differ(A, frame(1, on | 32u)), d2 = differ(B, frame(2, on));
            for (int t = 3; t <= K; t++) frame(t, on);
            const std::string ctl = differ(A, frame(1, on));
            const bool ok = d1.empty() && d2.empty() && !ctl.empty();
            resetPass &= ok;
            std::printf("  %s: frame 1 with flags 32 %s; the frame after it %s; without flags 32 %s -> %s\n", sid.c_str(),
                        d1.empty() ? "= a fresh start, bit for bit" : ("DIFFERS from a fresh start (" + d1 + ")").c_str(),
                        d2.empty() ? "too" : ("DIFFERS (" + d2 + ")").c_str(),
                        ctl.empty() ? "the same: the history did not matter here, so this proves nothing" : ("it differs (" + ctl + "), as it must").c_str(),
                        ok ? "PASS" : "FAIL");
            js << (si++ ? ", " : "") << "{\"scene\": \"" << sid << "\", \"pass\": " << (ok ? "true" : "false") << ", \"frame1\": \"" << d1
               << "\", \"frame2\": \"" << d2 << "\", \"without_the_flag\": \"" << ctl << "\"}";
        }
        js << "], \"pass\": " << (resetPass ? "true" : "false") << "}";
        resetJson = js.str();
        std::printf("reset test: %s (%zu scenes)\n", resetPass ? "PASS" : "FAIL", scenes.size());
    }

    // ---------------------------------------------------------------- timing (one frame of one scene, repeated)
    Timing tm;
    if (timeSets > 0) {
        fs::path sd = ref / timeScene;
        std::string fj = ReadText(sd / "frames.json");
        const int nReal = (int)JsonNumbers(fj, "n_real")[0];
        auto tanv = JsonNumbers(fj, "tan_half_fov");
        auto sPer = JsonNumbers(fj, "s_per_frame");
        fs::path st = sd / (std::string("stage_f") + (timeFrame < 10 ? "0" : "") + std::to_string(timeFrame) + ".txt");
        Index ix = ReadIndex(st);
        const auto& shp = ix.e.at("F").first;
        const uint32_t H = (uint32_t)shp[1], W = (uint32_t)shp[2], N = W * H;
        if (!P) P = makePasses(W, H);
        if (P->W != W || P->H != H) Die("the timing scene has another size");
        const int r = std::min(timeFrame - 1, nReal - 1);
        auto inp = ReadAt(sd / "inputs.bin", (size_t)r * 18 * N * 4, (size_t)18 * N);
        if (timeFrame - 1 >= nReal) std::fill(inp.begin() + (size_t)16 * N, inp.end(), 0.0f);
        auto stIn = ReadTensor(ix, "state_in");
        v.Upload(P->b[B_INP], inp.data(), inp.size() * 4);
        P->par = 0;
        P->PutState(stIn, (float)sPer[timeFrame - 1]);
        // (raw shares the previous state region since 4-3 VRAM, so it is not uploaded: with --net the network writes it; without
        // it, P7 reads that region's stale contents, which only the passes-only timing does)
        Params fp = P->base;
        fp.tanx = (float)tanv[(size_t)r * 2]; fp.tany = (float)tanv[(size_t)r * 2 + 1];
        if (c.stab) fp.flags |= 8u | 16u;   // the display stabilizer with a valid history (its buffers start as the device gave them)
        std::printf("\ntiming: %s frame %d, %d sets x %d frames (%s)\n", timeScene.c_str(), timeFrame, timeSets, timePer,
                    c.cpuImpl ? "CPU implementation: the times say nothing about a GPU" : c.devName.c_str());
        std::function<void()> netRec;   // with --net, the network is timed between P6 and P7 (the whole frame of the loop)
        if (!netArg.empty()) {
            makeNet();
            netRec = [&] { net->Record(P->par); };
            std::printf("  with the network: %s\n", net->Desc().c_str());
        }
        P->splitP2 = c.splitP2;
        tm = P->Time(fp, timeSets, timePer, netRec);
        P->TakeDbg("timing");
        if (net) net->TakeDbg("timing");
        std::printf("  %-16s %10s %10s %12s\n", "pass", "median ms", "p90 ms", "alone ms");
        double sumIso = 0;
        for (size_t g = 0; g < tm.seg.size(); g++) {
            std::printf("  %-16s %10.4f %10.4f %12.4f\n", tm.names[g].c_str(), Pct(tm.seg[g], 0.5), Pct(tm.seg[g], 0.9), Pct(tm.iso[g], 0.5));
            sumIso += Pct(tm.iso[g], 0.5);
        }
        std::printf("  %-16s %10.4f %10.4f %12.4f\n", "total", Pct(tm.total, 0.5), Pct(tm.total, 0.9), sumIso);
    }
    VramPlan vr{};
    if (P) {
        vr = PlanVram(*P);
        if (net) {
            vr.nnOwn = net->OwnTensorBytes() / 1048576.0;
            if (net->WeightsMB() >= 0) vr.weights = net->WeightsMB();
        }
        std::printf("VRAM (production, MB = 2^20 bytes): state %.2f + pass intermediates %.2f + network tensors %.2f (%s; all without reuse %.2f, "
                    "peak alive at once %.2f) + weights %.2f + display stabilizer %.2f%s = %.2f; not counted: engine inputs %.2f, check-only %.2f\n",
                    vr.state, vr.inter, vr.nnOwn >= 0 ? vr.nnOwn : vr.nnAll, net ? "this run's own" : "no network in this run: all without reuse",
                    vr.nnAll, vr.nnPeak, vr.weights, vr.stab, P->stab ? "" : " (off)", vr.Total(), P->b[B_INP].size / 1048576.0,
                    (P->b[B_OUT].size + P->b[B_DH].size + P->b[B_DBG].size) / 1048576.0);
    }
    const long long valErrors = c.valErrors ? *c.valErrors : 0, valWarnings = c.valWarnings ? *c.valWarnings : 0;
    if (c.validation) std::printf("validation: %lld errors, %lld warnings\n", valErrors, valWarnings);
    if (P && P->debugOob) std::printf("DEBUGOOB: %lld reports in the passes, %lld in the network\n", P->oobTotal, net ? net->oobTotal : 0LL);

    if (!c.jsonOut.empty()) {
        std::ofstream o(c.jsonOut);
        o << "{\"release\": \"" RAVEN_RR_RELEASE "\", \"model\": \"" << (net ? ModelOf(net->weightsFnv) : "no weights loaded")
          << "\", \"weights_fnv1a\": \"" << (net ? HashHex(net->weightsFnv) : std::string()) << "\", \"device\": \"" << c.devName << "\", \"variant\": \""
          << variant << "\", \"oob_reports\": " << (P ? P->oobTotal : 0)
          << ", \"network_oob_reports\": " << (net ? net->oobTotal : 0)
          << ", \"validation\": " << (c.validation ? "true" : "false") << ", \"validation_errors\": " << valErrors
          << ", \"validation_warnings\": " << valWarnings;
        if (c.extraJson) { std::string x = c.extraJson(); if (!x.empty()) o << ", " << x; }
        if (P) {
            o << ", \"buffer_bytes\": {";
            for (int k = 0; k < N_BIND; k++) o << (k ? ", " : "") << "\"" << BUF_NAMES[k] << "\": " << P->Buf(k).size;
            o << "}, \"arena_bytes\": " << P->arenaSize << ", \"state_region_bytes\": " << P->regSize << ", \"vram_mb\": {\"state\": " << vr.state << ", \"pass_intermediates\": " << vr.inter << ", \"nn_tensors_no_reuse\": " << vr.nnAll
              << ", \"nn_tensors_peak_alive\": " << vr.nnPeak << ", \"nn_tensors_own\": " << vr.nnOwn << ", \"weights\": " << vr.weights
              << ", \"display_stabilizer\": " << vr.stab << ", \"total\": " << vr.Total() << "}, \"stab\": " << (P->stab ? "true" : "false");
        }
        if (timeSets > 0) {
            o << ", \"timing\": {\"scene\": \"" << timeScene << "\", \"frame\": " << timeFrame << ", \"sets\": " << timeSets
              << ", \"per\": " << timePer << ", \"network\": \"" << (net && !netArg.empty() ? net->Desc() : std::string("none")) << "\", \"groups\": [";
            for (size_t g = 0; g < tm.seg.size(); g++)
                o << (g ? ", " : "") << "{\"name\": \"" << tm.names[g] << "\", \"median_ms\": " << Pct(tm.seg[g], 0.5) << ", \"p90_ms\": "
                  << Pct(tm.seg[g], 0.9) << ", \"alone_median_ms\": " << Pct(tm.iso[g], 0.5) << "}";
            o << "], \"total_median_ms\": " << Pct(tm.total, 0.5) << ", \"total_p90_ms\": " << Pct(tm.total, 0.9) << "}";
        }
        if (!loopJson.empty()) o << ", " << loopJson;
        if (!resetJson.empty()) o << ", " << resetJson;
        if (check) o << ", \"check_pass\": " << (checkPass ? "true" : "false");
        o << ", \"worst\": {";
        bool first = true;
        for (auto& [k, x] : worst) { o << (first ? "" : ", ") << "\"" << k << "\": " << Num{x}; first = false; }
        o << "}, \"rows\": [";
        for (size_t i = 0; i < rows.size(); i++) {
            o << (i ? ", " : "") << "{\"scene\": \"" << rows[i].scene << "\", \"frame\": " << rows[i].frame;
            for (auto& [k, x] : rows[i].m) o << ", \"" << k << "\": " << Num{x};
            o << "}";
        }
        o << "]}\n";
        if (!o.flush()) Die("cannot write " + c.jsonOut);
    }
    const bool reports = (P && P->oobTotal) || (net && net->oobTotal) || valErrors;
    net.reset();
    delete P;
    return !loopPass && !c.partNet ? RC_LOOP : !checkPass ? RC_CHECK : !resetPass ? RC_RESET : reports ? RC_REPORTS : RC_OK;
}
