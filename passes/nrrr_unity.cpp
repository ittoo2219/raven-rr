// Open RR Phase 4-5 (2026-12-07): the Unity native plugin. The 4-4 D3D12 passes and plain network (d3d12_host.h, the
// same objects as pass_run_d3d12) recorded on Unity's own D3D12 command list (IUnityGraphicsD3D12v8 CommandRecordingState),
// one frame per plugin event. docs/OPENRR_PHASE4_PLAN.md 4-5.
//
// C# side (the test project's NRLive.cs, not published):
//   NRRR_Init(dxil dir, reference dir (weights), 640, 360, "prod", nnAlias 1, inp, out, exp, stamps, log path): 1, or 0 with
//       the reason in NRRR_GetError. Every size but 640 x 360 is refused (the network's tables, ../nn/nn_net.h)
//       inp  Unity GraphicsBuffer (structured, 4-byte elements, >= 18 x W x H): the engine's 18 input planes of the frame,
//            bound as the passes' inp (no copy)
//       out  optional GraphicsBuffer (>= 20 x W x H floats): the passes' outp (with op flags 4: O, a, v for the checks)
//       exp  optional GraphicsBuffer (>= 6 x W x H + 4 floats): after each frame O_abs (6 planes, absolute light; the state
//            the passes keep) and stat[0..3] (s, depth mean, ..) are copied here for the engine to display
//   CommandBuffer.IssuePluginEventAndData(NRRR_GetEventFunc(), NRRR_EventId(), op): op points to an Op (below):
//       RUN one frame (tanx, tany, shx, shy, extra flags), STAMP a timestamp into slot a, RESOLVE slots a..a+b-1 to the
//       readback. Flags 32 (2027-01-01) drop the history in that frame: a camera cut, with no GPU wait (passes.slang Params)
//   NRRR_State (2027-01-01): 1 running, 0 not initialised, -1 stopped by an error (NRRR_GetError; NRRR_Reset or NRRR_Init
//       start again). NRRR_Version: 2 since then (1: no NRRR_State, flags 32, shx / shy)
//   NRRR_ReadStamps / NRRR_TimestampFrequency after the GPU has finished (the caller waits, e.g. AsyncGPUReadback)
//   NRRR_Reset (zero state, as the reference's first frame), NRRR_Shutdown, NRRR_Init again: these three wait for Unity's
//       queue and then overwrite or free what the recorded frames use. The caller must first have stopped issuing events and
//       have waited for a readback queued after the last one: a frame that Unity has recorded but not yet submitted cannot be
//       seen from here, and it would run on freed memory (a GPU fault)
//
// Resource states: Unity's buffers through RequestResourceState (inp / out UAV, exp COPY_DEST); the plugin's own buffers
// (arena, weights, the small check buffers) go COMMON -> what each dispatch needs -> COMMON inside each event, so their
// state is COMMON between events whenever Unity submits the command list. Every dispatch is followed by a global UAV
// barrier (d3d12_host.h); one more at the start orders Unity's writes of inp before the passes read it.
// Failures inside an event set an error (NRRR_GetError, NRRR_State -1) and stop further frames; nothing ends the Editor's
// process (PASS_HOST_THROW).
#define PASS_HOST_THROW 1
#include "d3d12_host.h"

#include "IUnityInterface.h"
#include "IUnityGraphics.h"
#include "IUnityGraphicsD3D12.h"

#include <mutex>

namespace {
constexpr int EVENT_ID = 0x4E52;   // "NR"
enum OpCode : int32_t { OP_RUN = 1, OP_STAMP = 2, OP_RESOLVE = 3 };
struct Op {
    int32_t op, a, b;
    uint32_t flags;
    float tanx, tany;
    float shx, shy;   // the projection's centre off the frame's (a shifted lens; 2027-01-01, before: two ints, 0): added to the view
                      // ray's slopes, x to the right, y up (pass_host.h PackShift); 0, 0: centred
};
static_assert(sizeof(Op) == 32, "Op layout (the C# struct Op)");

IUnityInterfaces* s_ifs = nullptr;
IUnityGraphics* s_gfx = nullptr;
IUnityGraphicsD3D12v8* s_d3d = nullptr;
std::mutex s_mu;           // the error string and the log
std::string s_err;
FILE* s_log = nullptr;

void Log(const std::string& m) {
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_log) { std::fprintf(s_log, "%s\n", m.c_str()); std::fflush(s_log); }
}
void SetErr(const std::string& m) {
    { std::lock_guard<std::mutex> lk(s_mu); s_err = m; }
    Log("ERROR: " + m);
}

// a path from C# (2027-01-01; before, always read in Windows' code page, so a game in a folder named in another script did not
// find its files): UTF-8, as IL2CPP passes strings, when the bytes are valid UTF-8, else Windows' code page; ASCII is both
fs::path PathOf(const char* s) {
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s ? s : "", -1, nullptr, 0);
    return n > 0 ? fs::u8path(s ? s : "") : fs::path(s);
}

struct Ctx {
    Dx v;
    std::unique_ptr<Passes> P;
    std::unique_ptr<PlainNetDx> net;
    ID3D12Resource *inpR = nullptr, *outR = nullptr, *expR = nullptr;
    ComPtr<ID3D12QueryHeap> qh;
    ComPtr<ID3D12Resource> qrb;
    uint32_t nStamps = 0;
    double unityTsFreq = 0;
    bool broken = false;
    long long frames = 0, stamps = 0;
    uint32_t W = 0, H = 0;
    std::string adapter, variant;
    ~Ctx() { if (v.ev) CloseHandle(v.ev); }
};
// The context. The render thread records frames with it (OnRenderEvent) while the main thread replaces, resets, frees or
// reads it (NRRR_*), so g and s_d3d are only touched under s_ctx (2027-01-01; before, a frame could be recorded with a
// context that the main thread was freeing).
// No deadlock: s_ctx is never held while waiting for anything. Init, Reset and Shutdown first take the context out of g
// (Take) and let the lock go, and only then wait for Unity's queue and build, overwrite or free; the render thread meanwhile
// finds no context and skips its frame. With the lock held during the wait, the render thread could block on it inside an
// event, and Unity's queue could be waiting for work that only the render thread submits. s_mu (the error text and the log)
// is taken inside s_ctx, never the other way round.
std::mutex s_ctx;
std::unique_ptr<Ctx> g;
std::unique_ptr<Ctx> Take() { std::lock_guard<std::mutex> lk(s_ctx); return std::move(g); }
IUnityGraphicsD3D12v8* D3d() { std::lock_guard<std::mutex> lk(s_ctx); return s_d3d; }   // for code that does not hold s_ctx

DBuf External(void* p, const char* what) {
    if (!p) Die(std::string(what) + ": null resource");
    auto* r = static_cast<ID3D12Resource*>(p);
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    if (d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) Die(std::string(what) + ": not a buffer");
    if (!(d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) Die(std::string(what) + ": no UAV access (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)");
    return DBuf{r, 0, d.Width};
}

std::string AdapterName(ID3D12Device* dev) {
    ComPtr<IDXGIFactory4> f;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)))) return "?";
    ComPtr<IDXGIAdapter1> a;
    if (FAILED(f->EnumAdapterByLuid(dev->GetAdapterLuid(), IID_PPV_ARGS(&a)))) return "?";
    DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d);
    std::string s;
    for (const wchar_t* c = d.Description; *c; c++) s += (*c < 128) ? (char)*c : '?';
    return s;
}

// one frame on Unity's command list
void RecordFrame(ID3D12GraphicsCommandList* cl, const Op& op) {
    Ctx& c = *g;
    Dx& v = c.v;
    s_d3d->RequestResourceState(c.inpR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (c.outR) s_d3d->RequestResourceState(c.outR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (c.expR) s_d3d->RequestResourceState(c.expR, D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12GraphicsCommandList> own = v.cl;
    v.cl = cl;
    try {
        v.Barrier();   // Unity's writes of inp (its compute shader) before the passes read it
        // no SetDescriptorHeaps: the passes and the network bind root descriptors only (Unity keeps its heap bound)
        Params fp = c.P->base;
        fp.tanx = op.tanx; fp.tany = op.tany; fp.flags |= op.flags;
        fp.shift = PackShift(op.shx, op.shy);
        for (int gr = 0; gr < 5; gr++) c.P->RecordGroup(gr, fp);
        c.net->Record(c.P->par);
        c.P->RecordGroup(5, fp);
        if (c.expR) {
            v.Use(c.P->arena.r, D3D12_RESOURCE_STATE_COPY_SOURCE);
            v.Flush();
            const uint64_t oBytes = (uint64_t)6 * c.P->N * 4;
            cl->CopyBufferRegion(c.expR, 0, c.P->arena.r, c.P->stT[c.P->par].off, oBytes);
            cl->CopyBufferRegion(c.expR, oBytes, c.P->arena.r, c.P->b[B_STAT].off, 16);
        }
        for (auto& x : v.res) v.Use(x->r.Get(), D3D12_RESOURCE_STATE_COMMON);
        v.Flush();
    } catch (...) {
        v.cl = own;
        throw;
    }
    v.cl = own;
    c.P->Flip();
    c.frames++;
}

void UNITY_INTERFACE_API OnRenderEvent(int eventId, void* data) {
    if (eventId != EVENT_ID || !data) return;
    const Op op = *static_cast<const Op*>(data);
    std::lock_guard<std::mutex> lk(s_ctx);   // for the whole event: CPU work only (see s_ctx)
    if (!g || g->broken || !s_d3d) return;
    UnityGraphicsD3D12RecordingState rs{};
    if (!s_d3d->CommandRecordingState(&rs) || !rs.commandList) {
        g->broken = true;
        SetErr("CommandRecordingState: no command list being recorded");
        return;
    }
    try {
        switch (op.op) {
        case OP_RUN: RecordFrame(rs.commandList, op); break;
        case OP_STAMP:
            if (op.a < 0 || (uint32_t)op.a >= g->nStamps) Die("stamp slot out of range");
            rs.commandList->EndQuery(g->qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)op.a);
            g->stamps++;
            break;
        case OP_RESOLVE:
            if (op.a < 0 || op.b <= 0 || (uint32_t)(op.a + op.b) > g->nStamps) Die("resolve range out of range");
            rs.commandList->ResolveQueryData(g->qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)op.a, (UINT)op.b, g->qrb.Get(), (UINT64)op.a * 8);
            break;
        default: Die("unknown op " + std::to_string(op.op));
        }
    } catch (const std::exception& e) {
        g->broken = true;
        SetErr(std::string("render event: ") + e.what());
    }
}

// Waits until Unity's queue has run everything submitted so far (the frames are recorded on Unity's command lists, so the
// plugin's own resources stay in use there until then). The caller has made Unity submit its work first (e.g.
// AsyncGPUReadback.WaitAllRequests after its last event). Before the plugin's resources are released or overwritten; the
// context has been taken out of g and s_ctx is not held.
void WaitUnityQueue(Ctx& c) {
    IUnityGraphicsD3D12v8* d3d = D3d();
    ID3D12CommandQueue* uq = d3d ? d3d->GetCommandQueue() : nullptr;   // (none after the device's shutdown event)
    if (!uq) return;
    ComPtr<ID3D12Fence> f;
    CHECK(c.v.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f)));
    HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    const HRESULT hs = uq->Signal(f.Get(), 1), hc = f->SetEventOnCompletion(1, e);
    const DWORD r = SUCCEEDED(hs) && SUCCEEDED(hc) ? WaitForSingleObject(e, 20000) : WAIT_FAILED;
    CloseHandle(e);
    CHECK(hs);
    CHECK(hc);
    if (r != WAIT_OBJECT_0) Die("Unity's queue did not finish within 20 s");
}

// ends the context, if there is one: out of g, the wait, then freed (also when the wait fails, which is thrown after that)
void Release() {
    const auto c = Take();
    if (c) WaitUnityQueue(*c);
}
void ReleaseNoThrow(const char* what) {
    try { Release(); } catch (const std::exception& e) { SetErr(std::string(what) + ": " + e.what()); }
}

void UNITY_INTERFACE_API OnGfxEvent(UnityGfxDeviceEventType t) {
    if (t == kUnityGfxDeviceEventInitialize) {
        if (s_gfx && s_gfx->GetRenderer() == kUnityGfxRendererD3D12) {
            auto* d3d = s_ifs->Get<IUnityGraphicsD3D12v8>();
            if (d3d) {
                UnityD3D12PluginEventConfig cfg{};
                cfg.graphicsQueueAccess = kUnityD3D12GraphicsQueueAccess_DontCare;   // callbacks on the render thread
                cfg.flags = kUnityD3D12EventConfigFlag_ModifiesCommandBuffersState;   // descriptor heaps, root signatures, PSOs
                cfg.ensureActiveRenderTextureIsBound = false;
                d3d->ConfigureEvent(EVENT_ID, &cfg);
            }
            std::lock_guard<std::mutex> lk(s_ctx);
            s_d3d = d3d;
        }
    } else if (t == kUnityGfxDeviceEventShutdown) {   // the device still exists: what is left on the GPU ends first
        ReleaseNoThrow("device shutdown");
        std::lock_guard<std::mutex> lk(s_ctx);
        s_d3d = nullptr;
    }
}

int CopyOut(const std::string& s, char* buf, int n) {
    if (!buf || n <= 0) return (int)s.size();
    const int k = (int)std::min<size_t>(s.size(), (size_t)n - 1);
    std::memcpy(buf, s.data(), (size_t)k);
    buf[k] = 0;
    return (int)s.size();
}
}  // namespace

extern "C" {
UNITY_INTERFACE_EXPORT void UNITY_INTERFACE_API UnityPluginLoad(IUnityInterfaces* ifs) {
    s_ifs = ifs;
    s_gfx = ifs->Get<IUnityGraphics>();
    s_gfx->RegisterDeviceEventCallback(OnGfxEvent);
    OnGfxEvent(kUnityGfxDeviceEventInitialize);
}
UNITY_INTERFACE_EXPORT void UNITY_INTERFACE_API UnityPluginUnload() {
    if (s_gfx) s_gfx->UnregisterDeviceEventCallback(OnGfxEvent);
    ReleaseNoThrow("unload");
}

// 2 (2027-01-01, 0.1.1): NRRR_State, flags 32, Op.shx / shy, other frame sizes refused. C# compares it with the version it was
// written for: an Editor that was open during an update still has the old DLL loaded
UNITY_INTERFACE_EXPORT int NRRR_Version() { return 2; }
UNITY_INTERFACE_EXPORT int NRRR_EventId() { return EVENT_ID; }
UNITY_INTERFACE_EXPORT UnityRenderingEventAndData NRRR_GetEventFunc() { return OnRenderEvent; }
// 1: UnityPluginLoad ran and the renderer is D3D12 with IUnityGraphicsD3D12v8; 0: loaded late / another API; -1: not loaded
UNITY_INTERFACE_EXPORT int NRRR_Ready() { std::lock_guard<std::mutex> lk(s_ctx); return !s_ifs ? -1 : s_d3d ? 1 : 0; }
// 1: running; 0: not initialised (before NRRR_Init, after a failed one, after NRRR_Shutdown); -1: stopped by an error, no frame
// is recorded any more (the reason: NRRR_GetError). Cheap enough for every frame
UNITY_INTERFACE_EXPORT int NRRR_State() { std::lock_guard<std::mutex> lk(s_ctx); return !g ? 0 : g->broken ? -1 : 1; }

UNITY_INTERFACE_EXPORT int NRRR_Init(const char* dxil, const char* ref, int W, int H, const char* variant, int nnAlias, void* inp,
                                     void* out, void* exp, int stamps, const char* logPath) {
    try {
        if (logPath && *logPath) {
            std::lock_guard<std::mutex> lk(s_mu);
            if (s_log) std::fclose(s_log);
            s_log = _wfopen(PathOf(logPath).c_str(), L"a");
        }
        { std::lock_guard<std::mutex> lk(s_mu); s_err.clear(); }
        IUnityGraphicsD3D12v8* d3d = D3d();
        if (!d3d) Die(s_ifs ? "the renderer is not D3D12 (IUnityGraphicsD3D12v8 missing)" : "UnityPluginLoad was not called (set the plugin to load on startup)");
        Release();   // the previous context ends in any case: after a failure below NRRR_State is 0, never the old one's 1
        RequireNetSize(W, H);
        const fs::path dxilDir = PathOf(dxil), refDir = PathOf(ref);
        auto c = std::make_unique<Ctx>();   // built here, unknown to the render thread until it is complete
        Dx& v = c->v;
        v.dev = d3d->GetDevice();
        if (!v.dev) Die("no D3D12 device");
        c->adapter = AdapterName(v.dev.Get());
        v.name = c->adapter;
        c->W = (uint32_t)W; c->H = (uint32_t)H; c->variant = variant ? variant : "";
        // a queue of our own for the one-time uploads (weights, zero state); the frames go on Unity's command list
        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
        CHECK(v.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&v.q)));
        v.q->SetName(L"NRRR upload queue");
        CHECK(v.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&v.alloc)));
        CHECK(v.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, v.alloc.Get(), nullptr, IID_PPV_ARGS(&v.cl)));
        CHECK(v.cl->Close());
        CHECK(v.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&v.fence)));
        v.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        { UINT64 f; CHECK(v.q->GetTimestampFrequency(&f)); v.tsFreq = (double)f; }
        if (ID3D12CommandQueue* uq = d3d->GetCommandQueue()) { UINT64 f = 0; if (SUCCEEDED(uq->GetTimestampFrequency(&f))) c->unityTsFreq = (double)f; }

        c->inpR = static_cast<ID3D12Resource*>(inp);
        c->outR = static_cast<ID3D12Resource*>(out);
        c->expR = static_cast<ID3D12Resource*>(exp);
        const DBuf ei = External(inp, "inp");
        DBuf eo{};
        if (out) eo = External(out, "out");
        if (exp) {
            const DBuf ee = External(exp, "exp");
            if (ee.size < ((uint64_t)6 * W * H + 4) * 4) Die("exp: " + std::to_string(ee.size) + " bytes, needs (6 W H + 4) x 4");
        }
        // release preparation (2026-12-16): the variant the device runs. "prod" (fp16 where 4-3 / 4-4 put it) needs native
        // 16-bit shader ops; without them, or with "auto", the plugin picks for itself and logs the choice (all fp32: "x32")
        {
            if (!HighestShaderModel([&](D3D12_FEATURE f, void* d, UINT n) { return v.dev->CheckFeatureSupport(f, d, n); }))
                Die("no D3D12 shader model 6.2 here (this GPU, its driver or this Windows version): RAVEN RR needs it");
            D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
            const bool half = SUCCEEDED(v.dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4)) && o4.Native16BitShaderOpsSupported;
            if (c->variant == "auto" || ((c->variant == "prod" || c->variant == "dbg16") && !half)) {
                const std::string was = c->variant;
                c->variant = half ? "prod" : "x32";
                Log("variant: " + was + " -> " + c->variant + (half ? " (native 16-bit shader ops)" : " (no native 16-bit shader ops: all fp32)"));
            }
        }
        // 2026-12-18: the plugin binds root UAVs; prod runs only if the self-test of fp16 root UAVs passes, else x32 (a
        // driver that got 2-byte root UAVs wrong would give wrong output with no error)
        if (c->variant == "prod") {
            std::string st;
            const auto t0 = std::chrono::steady_clock::now();
            try { st = SelfTest16(v, dxilDir); } catch (const std::exception& e) { st = std::string("error: ") + e.what(); }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (st.empty()) Log("self-test fp16 root UAVs: ok (" + std::to_string((int)(ms + 0.5)) + " ms)");
            else { c->variant = "x32"; Log("self-test fp16 root UAVs: FAILED (" + st + ") -> variant x32 (all fp32)"); }
        }
        const std::string var = c->variant;
        // root UAVs: no descriptor heap, so Unity's own heap stays bound for its dispatches after the event
        c->P = std::make_unique<Passes>(v, (uint32_t)W, (uint32_t)H, dxilDir, var, &ei, out ? &eo : nullptr, true);
        c->P->arena.r->SetName(L"NRRR arena");
        c->net = std::make_unique<PlainNetDx>(v, c->P->x32, c->P->b[B_XIN], c->P->rawP, refDir, dxilDir,
                                              nnAlias ? &c->P->b[B_XIN] : nullptr, nnAlias ? c->P->scratch : nullptr);
        // the reference's first frame starts from the zero state (nr/p2/model.py zero_state)
        {
            std::vector<uint8_t> z((size_t)c->P->arenaSize, 0);
            v.Upload(c->P->arena, z.data(), z.size());
        }
        c->nStamps = (uint32_t)std::max(stamps, 2);
        D3D12_QUERY_HEAP_DESC qh{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, c->nStamps, 0};
        CHECK(v.dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&c->qh)));
        c->qrb = v.Staging((uint64_t)c->nStamps * 8, D3D12_HEAP_TYPE_READBACK);
        std::ostringstream o;
        o << "init: RAVEN RR " RAVEN_RR_RELEASE ", " << c->adapter << ", " << W << "x" << H << ", variant " << var << ", " << c->net->Desc() << ", arena "
          << c->P->arenaSize / 1048576.0 << " MB, timestamp frequency " << v.tsFreq << " (Unity's queue " << c->unityTsFreq << ")";
        Log(o.str());
        Log(WeightsLine(c->net->weightsFnv));
        std::lock_guard<std::mutex> lk(s_ctx);
        if (!s_d3d) Die("the device was shut down meanwhile");
        g = std::move(c);
        return 1;
    } catch (const std::exception& e) {
        SetErr(std::string("init: ") + e.what());
        return 0;
    }
}

// zero state and frame parity 0 (no frame may be in flight: the caller waits for the GPU first); also starts again after an
// error (NRRR_State -1). It stalls the GPU: for a camera cut in play use flags 32 instead
UNITY_INTERFACE_EXPORT int NRRR_Reset() {
    auto c = Take();
    if (!c) return 0;
    int ok = 0;
    try {
        WaitUnityQueue(*c);
        // what an event that failed half-way left behind (buffers decay to COMMON once Unity's command list has run)
        c->v.pending.clear();
        for (auto& x : c->v.res) x->state = D3D12_RESOURCE_STATE_COMMON;
        std::vector<uint8_t> z((size_t)c->P->arenaSize, 0);
        c->v.Upload(c->P->arena, z.data(), z.size());
        c->P->par = 0;
        c->broken = false;
        ok = 1;
    } catch (const std::exception& e) {
        c->broken = true;
        SetErr(std::string("reset: ") + e.what());
    }
    std::lock_guard<std::mutex> lk(s_ctx);
    if (s_d3d) g = std::move(c);   // (else the device was shut down meanwhile)
    return ok;
}

UNITY_INTERFACE_EXPORT void NRRR_Shutdown() {
    ReleaseNoThrow("shutdown");
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_log) { std::fclose(s_log); s_log = nullptr; }
}

UNITY_INTERFACE_EXPORT int NRRR_GetError(char* buf, int n) {
    std::lock_guard<std::mutex> lk(s_mu);
    return CopyOut(s_err, buf, n);
}

// a JSON object: release, model, adapter, sizes, the network, the memory the plugin allocated by part (MB), frames recorded
UNITY_INTERFACE_EXPORT int NRRR_GetInfo(char* buf, int n) {
    const int ready = NRRR_Ready();
    std::lock_guard<std::mutex> lk(s_ctx);
    std::ostringstream o;
    if (!g) { o << "{\"release\": \"" RAVEN_RR_RELEASE "\", \"ready\": " << ready << "}"; return CopyOut(o.str(), buf, n); }
    o << "{\"release\": \"" RAVEN_RR_RELEASE "\", \"model\": \"" << ModelOf(g->net->weightsFnv) << "\", \"weights_fnv1a\": \"" << HashHex(g->net->weightsFnv)
      << "\", \"adapter\": \"" << g->adapter << "\", \"width\": " << g->W << ", \"height\": " << g->H << ", \"variant\": \"" << g->variant
      << "\", \"network\": \"" << g->net->Desc() << "\", \"arena_mb\": " << g->P->arenaSize / 1048576.0 << ", \"state_region_mb\": "
      << g->P->regSize / 1048576.0 << ", \"allocated_mb\": {";
    bool first = true;
    double tot = 0;
    for (auto& [tag, bytes] : g->v.AllocatedByTag()) { o << (first ? "" : ", ") << "\"" << tag << "\": " << bytes / 1048576.0; first = false; tot += bytes / 1048576.0; }
    o << "}, \"allocated_total_mb\": " << tot << ", \"timestamp_frequency\": " << g->v.tsFreq << ", \"unity_timestamp_frequency\": " << g->unityTsFreq
      << ", \"frames\": " << g->frames << ", \"stamps\": " << g->stamps << ", \"broken\": " << (g->broken ? "true" : "false") << "}";
    return CopyOut(o.str(), buf, n);
}

UNITY_INTERFACE_EXPORT double NRRR_TimestampFrequency() { std::lock_guard<std::mutex> lk(s_ctx); return g ? g->v.tsFreq : 0.0; }
UNITY_INTERFACE_EXPORT long long NRRR_FramesRecorded() { std::lock_guard<std::mutex> lk(s_ctx); return g ? g->frames : -1; }

// the resolved timestamps of slots first..first+count-1 (valid once the GPU has finished the resolve)
UNITY_INTERFACE_EXPORT int NRRR_ReadStamps(uint64_t* out, int first, int count) {
    std::lock_guard<std::mutex> lk(s_ctx);
    if (!g || !out || first < 0 || count <= 0 || (uint32_t)(first + count) > g->nStamps) return 0;
    D3D12_RANGE rr{(SIZE_T)first * 8, (SIZE_T)(first + count) * 8};
    void* m = nullptr;
    if (FAILED(g->qrb->Map(0, &rr, &m))) return 0;
    std::memcpy(out, static_cast<uint8_t*>(m) + (size_t)first * 8, (size_t)count * 8);
    D3D12_RANGE none{0, 0};
    g->qrb->Unmap(0, &none);
    return 1;
}

// the D3D12 debug layer's messages stored on Unity's device since the last call (when Unity runs with
// -force-d3d12-debug): errors and warnings counted, the first ones written to buf; the store is cleared. -1: no debug layer
UNITY_INTERFACE_EXPORT int NRRR_DebugMessages(char* buf, int n, int* errors, int* warnings) {
    if (errors) *errors = 0;
    if (warnings) *warnings = 0;
    IUnityGraphicsD3D12v8* d3d = D3d();
    if (!d3d) return -1;
    ComPtr<ID3D12InfoQueue> iq;
    if (FAILED(d3d->GetDevice()->QueryInterface(IID_PPV_ARGS(&iq)))) return -1;
    std::ostringstream o;
    int shown = 0;
    const UINT64 k = iq->GetNumStoredMessages();
    for (UINT64 i = 0; i < k; i++) {
        SIZE_T len = 0;
        if (FAILED(iq->GetMessage(i, nullptr, &len))) continue;
        std::vector<uint8_t> b(len);
        auto* m = reinterpret_cast<D3D12_MESSAGE*>(b.data());
        if (FAILED(iq->GetMessage(i, m, &len))) continue;
        const bool err = m->Severity == D3D12_MESSAGE_SEVERITY_ERROR || m->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION;
        const bool warn = m->Severity == D3D12_MESSAGE_SEVERITY_WARNING;
        if (err && errors) (*errors)++;
        if (warn && warnings) (*warnings)++;
        if ((err || warn) && shown < 20) { o << (err ? "[error " : "[warning ") << (int)m->ID << "] " << m->pDescription << "\n"; shown++; }
    }
    iq->ClearStoredMessages();
    const std::string s = o.str();
    if (!s.empty()) Log("debug layer:\n" + s);
    CopyOut(s, buf, n);
    return (int)k;
}
}  // extern "C"
