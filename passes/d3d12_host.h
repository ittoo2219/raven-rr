// Open RR Phase 4-5 (2026-12-07): the D3D12 objects of the passes' runner, moved out of pass_run_d3d12.cpp (4-4) unchanged
// so that the Unity native plugin (nrrr_unity.cpp) records the same passes and network: Dx (device, queue for the
// uploads / downloads, tracked resource states), Passes (PassesCore on one arena resource, descriptor tables, pipelines),
// PlainNetDx (the 4-1 plain network). With PASS_HOST_THROW (the plugin) a failure throws std::runtime_error instead of
// ending the process. 4-5 addition: Passes takes optional external buffers for inp / outp (the engine's input and the
// checks' output, e.g. Unity's GraphicsBuffers); without them it makes its own as before.
#pragma once
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <psapi.h>        // EnumProcessModules (kernel32's K32 version): which debug layer DLL was loaded

#include "pass_host.h"   // the backend-free part: reference files, PassesCore, Drive; and ../nn/nn_net.h

using Microsoft::WRL::ComPtr;


#ifdef PASS_HOST_THROW
#define CHECK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { char m_[256]; std::snprintf(m_, sizeof m_, "FAILED %s: 0x%08lx (line %d)", #x, (unsigned long)hr_, __LINE__); throw std::runtime_error(m_); } } while (0)
#else
#define CHECK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { std::fprintf(stderr, "FAILED %s: 0x%08lx (line %d)\n", #x, (unsigned long)hr_, __LINE__); std::exit(DeviceLost(hr_) ? RC_DEVICE_LOST : RC_CANNOT_RUN); } } while (0)
#endif
static bool DeviceLost(HRESULT hr) { return hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_HUNG || hr == DXGI_ERROR_DEVICE_RESET; }

// The highest shader model that the D3D12 runtime, the driver and the GPU know together, asked from the newest downwards
// (2027-01-01): a runtime answers E_INVALIDARG for a model it does not know (the one of Windows 10 stops at 6.5 or earlier), which
// says nothing about the GPU. 0: not even 6.2, the least RAVEN RR needs. feature(f, data, size): CheckFeatureSupport
template <class F> static D3D_SHADER_MODEL HighestShaderModel(const F& feature) {
    for (int m = 0x6a; m >= 0x62; m--) {   // (numbers: an older SDK's headers do not name the newest ones)
        D3D12_FEATURE_DATA_SHADER_MODEL sm{(D3D_SHADER_MODEL)m};
        if (SUCCEEDED(feature(D3D12_FEATURE_SHADER_MODEL, &sm, (UINT)sizeof sm)))
            return sm.HighestShaderModel >= (D3D_SHADER_MODEL)0x62 ? sm.HighestShaderModel : (D3D_SHADER_MODEL)0;
    }
    return (D3D_SHADER_MODEL)0;
}

// ---------------------------------------------------------------------------------------------------- D3D12 basics
struct DBuf { ID3D12Resource* r = nullptr; uint64_t off = 0, size = 0; };   // a view of r (the arena, or its own resource)

struct Dx {
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> q;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cl;
    ComPtr<ID3D12Fence> fence;
    UINT64 fv = 0;
    HANDLE ev = nullptr;
    ComPtr<ID3D12InfoQueue> iq;
    long long errors = 0, warnings = 0, infos = 0;
    std::string name;
    double tsFreq = 1;   // timestamp ticks per second
    struct Res { ComPtr<ID3D12Resource> r; D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON; bool uav = true; uint64_t size = 0, alloc = 0; std::string tag; };
    std::vector<std::unique_ptr<Res>> res;   // the default-heap resources (tracked states)
    std::map<ID3D12Resource*, Res*> byPtr;
    ID3D12DescriptorHeap* heap = nullptr;    // the passes' shader-visible heap, set at each Begin
    bool recording = false;
    std::vector<D3D12_RESOURCE_BARRIER> pending;

    // a default-heap buffer (UAV-capable unless uav false), tracked; tag: its part for the VRAM report
    DBuf Make(uint64_t size, const std::string& tag, bool uav = true) {
        auto x = std::make_unique<Res>();
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = size; d.Height = 1; d.DepthOrArraySize = 1;
        d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (uav) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        CHECK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&x->r)));
        x->uav = uav; x->size = size; x->tag = tag;
        x->alloc = dev->GetResourceAllocationInfo(0, 1, &d).SizeInBytes;
        DBuf b{x->r.Get(), 0, size};
        byPtr[x->r.Get()] = x.get();
        res.push_back(std::move(x));
        return b;
    }
    ComPtr<ID3D12Resource> Staging(uint64_t size, D3D12_HEAP_TYPE type) {
        D3D12_HEAP_PROPERTIES hp{type};
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = size; d.Height = 1; d.DepthOrArraySize = 1;
        d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> r;
        CHECK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                           type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST,
                                           nullptr, IID_PPV_ARGS(&r)));
        return r;
    }
    // explicit transitions (gathered, flushed before the next command)
    void Use(ID3D12Resource* r, D3D12_RESOURCE_STATES s) {
        Res* x = byPtr.at(r);
        if (x->state == s) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = r; b.Transition.StateBefore = x->state; b.Transition.StateAfter = s;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        pending.push_back(b);
        x->state = s;
    }
    void UseUav() { for (auto& x : res) if (x->uav) Use(x->r.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS); }
    void Flush() { if (!pending.empty()) { cl->ResourceBarrier((UINT)pending.size(), pending.data()); pending.clear(); } }
    void Begin() {
        if (recording) Die("Begin while recording");
        CHECK(alloc->Reset());
        CHECK(cl->Reset(alloc.Get(), nullptr));
        if (heap) cl->SetDescriptorHeaps(1, &heap);
        recording = true;
    }
    void Submit() {
        Flush();
        CHECK(cl->Close());
        ID3D12CommandList* l[] = {cl.Get()};
        q->ExecuteCommandLists(1, l);
        CHECK(q->Signal(fence.Get(), ++fv));
        CHECK(fence->SetEventOnCompletion(fv, ev));
        WaitForSingleObject(ev, INFINITE);
        recording = false;
        for (auto& x : res) x->state = D3D12_RESOURCE_STATE_COMMON;   // buffers decay to COMMON after ExecuteCommandLists
        Drain();
        if (fence->GetCompletedValue() == UINT64_MAX || dev->GetDeviceRemovedReason() != S_OK) {
            std::fprintf(stderr, "DEVICE REMOVED: reason 0x%08lx\n", (unsigned long)dev->GetDeviceRemovedReason());
#ifdef PASS_HOST_THROW
            throw std::runtime_error("device removed");
#else
            std::exit(RC_DEVICE_LOST);
#endif
        }
    }
    // the debug layer's messages since the last call: errors (and corruption) and warnings counted, the first ones printed
    void Drain() {
        if (!iq) return;
        const UINT64 n = iq->GetNumStoredMessages();
        for (UINT64 i = 0; i < n; i++) {
            SIZE_T len = 0;
            if (FAILED(iq->GetMessage(i, nullptr, &len))) continue;
            std::vector<uint8_t> buf(len);
            auto* m = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
            if (FAILED(iq->GetMessage(i, m, &len))) continue;
            const bool err = m->Severity == D3D12_MESSAGE_SEVERITY_ERROR || m->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION;
            const bool warn = m->Severity == D3D12_MESSAGE_SEVERITY_WARNING;
            long long& k = err ? errors : warn ? warnings : infos;
            if ((err || warn) && ++k <= 10) std::printf("  [debug layer %s, id %d] %s\n", err ? "error" : "warning", (int)m->ID, m->pDescription);
            else if (!err && !warn && ++k <= 5) std::printf("  [debug layer info/message %d, id %d] %s\n", (int)m->Severity, (int)m->ID, m->pDescription);
        }
        iq->ClearStoredMessages();
    }
    void Barrier() {   // after every dispatch: all UAV accesses before / after (Vulkan's global memory barrier)
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b.UAV.pResource = nullptr;
        pending.push_back(b);
        Flush();
    }
    void Upload(DBuf& dst, const void* data, size_t n, size_t dstOff = 0) {
        auto up = Staging(n, D3D12_HEAP_TYPE_UPLOAD);
        void* m; CHECK(up->Map(0, nullptr, &m)); std::memcpy(m, data, n); up->Unmap(0, nullptr);
        Begin();
        Use(dst.r, D3D12_RESOURCE_STATE_COPY_DEST); Flush();
        cl->CopyBufferRegion(dst.r, dst.off + dstOff, up.Get(), 0, n);
        Submit();
    }
    std::vector<uint8_t> Download(DBuf& src) {
        auto rb = Staging(src.size, D3D12_HEAP_TYPE_READBACK);
        Begin();
        Use(src.r, D3D12_RESOURCE_STATE_COPY_SOURCE); Flush();
        cl->CopyBufferRegion(rb.Get(), 0, src.r, src.off, src.size);
        Submit();
        std::vector<uint8_t> out(src.size);
        D3D12_RANGE rr{0, (SIZE_T)src.size};
        void* m; CHECK(rb->Map(0, &rr, &m)); std::memcpy(out.data(), m, src.size);
        D3D12_RANGE none{0, 0}; rb->Unmap(0, &none);
        return out;
    }
    std::vector<float> DownloadF(DBuf& src) {
        auto b = Download(src);
        std::vector<float> f(b.size() / 4); std::memcpy(f.data(), b.data(), f.size() * 4);
        return f;
    }
    D3D12_GPU_VIRTUAL_ADDRESS VA(const DBuf& b) const { return b.r->GetGPUVirtualAddress() + b.off; }
    // the resources' sizes as allocated (GetResourceAllocationInfo), by part
    std::map<std::string, uint64_t> AllocatedByTag() const {
        std::map<std::string, uint64_t> m;
        for (auto& x : res) m[x->tag] += x->alloc;
        return m;
    }
};

static std::vector<uint8_t> ReadFileBytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) Die("missing " + p.string() + " (run build_spv.py --dxil)");
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

static ComPtr<ID3D12RootSignature> MakeRoot(Dx& v, const D3D12_ROOT_SIGNATURE_DESC& rsd) {
    ComPtr<ID3DBlob> rsb, rse;
    HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &rse);
    if (FAILED(hr)) Die(std::string("root signature: ") + (rse ? (const char*)rse->GetBufferPointer() : "?"));
    ComPtr<ID3D12RootSignature> r;
    CHECK(v.dev->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(&r)));
    return r;
}

static ComPtr<ID3D12PipelineState> MakePso(Dx& v, ID3D12RootSignature* root, const fs::path& dxil) {
    auto code = ReadFileBytes(dxil);
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root; pd.CS = {code.data(), code.size()};
    ComPtr<ID3D12PipelineState> p;
    HRESULT hr = v.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p));
    v.Drain();
    if (FAILED(hr)) {
        char h[16]; std::snprintf(h, sizeof h, "0x%08lx", (unsigned long)hr);
        const std::string m = "pipeline " + dxil.string() + ": " + h;
#ifndef PASS_HOST_THROW
        if (DeviceLost(hr)) { std::fprintf(stderr, "%s (device lost)\n", m.c_str()); std::exit(RC_DEVICE_LOST); }   // as CHECK (2027-01-01)
#endif
        Die(m);
    }
    return p;
}

// RAVEN RR release (2026-12-18): the start-up self-test of fp16 (2-byte) structured buffers bound as root UAVs, the binding
// of the prod variant in the Unity plugin. A driver that handled 2-byte root UAVs wrongly would give wrong output with no
// error, so this is checked once at start-up instead of trusted. selftest16.slang's three entries run once
// on v's own queue (128 KB + 512 KB, freed after); the 2 N results are compared bit for bit with the CPU. Returns "" when
// every value is right, else what was wrong (the caller then runs x32). Missing DXIL counts as a failure.
// RAVEN_SELFTEST_FORCE_FAIL=1 in the environment reports a failure on purpose (to test the fallback on a GPU that passes).
static std::string SelfTest16(Dx& v, const fs::path& dxilDir) {
    constexpr uint32_t N = 65536;
    for (const char* e : {"st16_write", "st16_rmw", "st16_read"})
        if (!fs::exists(dxilDir / (std::string(e) + ".dxil"))) return std::string("missing ") + e + ".dxil";
    D3D12_ROOT_PARAMETER rp[2]{};
    for (int k = 0; k < 2; k++) { rp[k].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rp[k].Descriptor = {(UINT)k, 0}; }
    D3D12_ROOT_SIGNATURE_DESC rsd{2, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    auto root = MakeRoot(v, rsd);
    auto pw = MakePso(v, root.Get(), dxilDir / "st16_write.dxil");
    auto pm = MakePso(v, root.Get(), dxilDir / "st16_rmw.dxil");
    auto pr = MakePso(v, root.Get(), dxilDir / "st16_read.dxil");
    DBuf h = v.Make((uint64_t)N * 2, "selftest"), f = v.Make((uint64_t)N * 8, "selftest");
    {   // NaN everywhere first, so that a value never written cannot pass
        std::vector<uint8_t> nan((size_t)N * 8, 0xff);
        v.Upload(f, nan.data(), nan.size());
        v.Upload(h, nan.data(), (size_t)N * 2);
    }
    v.Begin();
    v.Use(h.r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); v.Use(f.r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); v.Flush();
    v.cl->SetComputeRootSignature(root.Get());
    v.cl->SetComputeRootUnorderedAccessView(0, v.VA(h));
    v.cl->SetComputeRootUnorderedAccessView(1, v.VA(f));
    v.cl->SetPipelineState(pw.Get()); v.cl->Dispatch(N / 4 / 64, 1, 1); v.Barrier();
    v.cl->SetPipelineState(pm.Get()); v.cl->Dispatch(N / 64, 1, 1); v.Barrier();
    v.cl->SetPipelineState(pr.Get()); v.cl->Dispatch(N / 64, 1, 1);
    v.Submit();
    const std::vector<float> got = v.DownloadF(f);
    for (ID3D12Resource* r : {h.r, f.r}) {   // free the two buffers (not part of the VRAM of the frames)
        v.byPtr.erase(r);
        v.res.erase(std::remove_if(v.res.begin(), v.res.end(), [r](const std::unique_ptr<Dx::Res>& x) { return x->r.Get() == r; }), v.res.end());
    }
    auto V = [](uint32_t i) { return (float)((i * 37u) & 1023u) * 0.125f - 50.0f; };
    std::vector<float> want(N);
    for (uint32_t i = 0; i < N; i++) want[i] = V(i) * 0.5f + V(i ^ 1u) * 0.25f;   // exact in fp16 (multiples of 1/32, |x| < 60)
    uint32_t bad = 0, first = UINT32_MAX;
    for (uint32_t i = 0; i < 2 * N; i++) {
        const float w = i < N ? want[i] : want[(uint32_t)(((uint64_t)(i - N) * 7919u) % N)];
        if (std::memcmp(&got[i], &w, 4) != 0) { if (!bad++) first = i; }
    }
    const char* force = std::getenv("RAVEN_SELFTEST_FORCE_FAIL");
    if (force && *force == '1' && !bad) return "forced failure (RAVEN_SELFTEST_FORCE_FAIL=1)";
    if (!bad) return "";
    std::ostringstream o;
    o << bad << " of " << 2 * N << " values wrong (first at " << first << ": " << got[first] << ", want "
      << (first < N ? want[first] : want[(uint32_t)(((uint64_t)(first - N) * 7919u) % N)]) << ")";
    return o.str();
}

// timestamps: a query heap of n and its readback buffer
struct Stamps {
    Dx& v;
    ComPtr<ID3D12QueryHeap> qh;
    ComPtr<ID3D12Resource> rb;
    uint32_t n;
    Stamps(Dx& d, uint32_t count) : v(d), n(count) {
        D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, count, 0};
        CHECK(v.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)));
        rb = v.Staging((uint64_t)count * 8, D3D12_HEAP_TYPE_READBACK);
    }
    void Stamp(uint32_t i) { v.Flush(); v.cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, i); }
    void Resolve(uint32_t count) { v.Flush(); v.cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, count, rb.Get(), 0); }
    void Read(std::vector<uint64_t>& ts, uint32_t count) {
        D3D12_RANGE rr{0, (SIZE_T)count * 8};
        void* m; CHECK(rb->Map(0, &rr, &m)); std::memcpy(ts.data(), m, (size_t)count * 8);
        D3D12_RANGE none{0, 0}; rb->Unmap(0, &none);
    }
};

// ---------------------------------------------------------------------------------------------------- the passes (D3D12)
// PassesCore with the D3D12 objects: the arena is one buffer resource with every buffer a view at the offsets of
// PassesCore::Place; the root signature is the push constants (16 root constants, b0) and one descriptor table of the 20
// structured UAVs u0-u19 (one table per frame parity: the state's prev / next, raw and the display stabilizer's history
// alternate; u18-u19 since 2026-12-10); one pipeline per entry.
struct Passes : PassesCore<Dx, DBuf> {
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12DescriptorHeap> heap;
    UINT inc = 0;
    std::map<std::string, ComPtr<ID3D12PipelineState>> pso;
    DBuf arena;

    // rootUav (4-5): the UAVs as root descriptors (16 + 20 x 2 = 56 of the 64 root DWORDs), no descriptor heap at all.
    // For the Unity plugin: Unity does not rebind its own shader-visible heap after a plugin event that sets another one
    // (its next dispatch then reads our heap: debug layer error 708), so the plugin must never call SetDescriptorHeaps.
    // Root descriptors have no size, so GetDimensions (the DEBUGOOB variants' bounds checks) is not available: prod / x32 only.
    bool rootUav = false;

    // extInp / extOut (4-5): views of external resources (the engine's input, the checks' output) used for inp / outp instead
    // of buffers of their own; their states are the caller's (not tracked here)
    // stab_ (2026-12-10): the display stabilizer's history (PassesCore::sb) at full size, else 256-byte placeholders
    Passes(Dx& d, uint32_t w, uint32_t h, const fs::path& dxil, const std::string& variant, const DBuf* extInp = nullptr,
           const DBuf* extOut = nullptr, bool rootUavs = false, bool stab_ = false) : PassesCore(d, w, h, variant, stab_), rootUav(rootUavs) {
        if (rootUav && (variant == "dbg" || variant == "dbg16")) Die("root UAVs have no bounds (GetDimensions): variant prod or x32");
        for (int k : {B_INP, B_OUT, B_DH, B_DBG}) {
            const DBuf* ext = k == B_INP ? extInp : k == B_OUT ? extOut : nullptr;
            if (ext) {
                if (ext->size < BytesOf(k)) Die(std::string("external ") + BUF_NAMES[k] + ": " + std::to_string(ext->size) + " bytes, needs " + std::to_string(BytesOf(k)));
                b[k] = DBuf{ext->r, ext->off, BytesOf(k)};
                continue;
            }
            b[k] = v.Make(BytesOf(k), "check"); ownBytes += b[k].size;
        }
        for (int p = 0; p < 2; p++) sb[p] = v.Make(BytesOf(B_SBP), "stab");
        for (int p = 0; p < 2; p++) { stT[p].size = BytesOf(B_STP); stS[p].size = BytesOf(B_STPS); stH[p].size = BytesOf(B_STPH); rawP[p].size = BytesOf(B_RAW); }
        for (int k : {B_XIN, B_GUIDE, B_LA, B_LB, B_HV, B_WORK, B_STAT}) b[k].size = BytesOf(k);
        Place([&](const DBuf& x) -> uint64_t { return (x.size + align - 1) / align * align; });
        arena = v.Make(arenaSize, "arena");
        for (int p = 0; p < 2; p++) { stT[p].r = stS[p].r = stH[p].r = rawP[p].r = scratch[p].r = arena.r; }
        for (int k : {B_XIN, B_GUIDE, B_LA, B_LB, B_HV, B_WORK, B_STAT}) b[k].r = arena.r;

        for (int p = 0; p < 2; p++)
            for (int k = 0; k < N_BIND; k++) {
                const DBuf& x = BufP(k, p);
                const uint32_t s = StrideOf(k);
                if (x.off % s || x.size % s) Die(std::string("view of ") + BUF_NAMES[k] + " not aligned to its element");
                if (rootUav && (v.VA(x) % 4)) Die(std::string("root UAV of ") + BUF_NAMES[k] + " not 4-byte aligned");
            }
        if (rootUav) {
            D3D12_ROOT_PARAMETER rp[1 + N_BIND]{};
            rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = {0, 0, sizeof(Params) / 4};
            for (int k = 0; k < N_BIND; k++) { rp[1 + k].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rp[1 + k].Descriptor = {(UINT)k, 0}; }
            root = MakeRoot(v, D3D12_ROOT_SIGNATURE_DESC{1 + N_BIND, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});
            v.heap = nullptr;
            for (const char* e : ENTRIES) pso[e] = MakePso(v, root.Get(), dxil / (std::string(e) + "_" + variant + ".dxil"));
            ClearDbg();
            return;
        }
        D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, N_BIND, 0, 0, 0};
        D3D12_ROOT_PARAMETER rp[2]{};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = {0, 0, sizeof(Params) / 4};
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = {1, &range};
        root = MakeRoot(v, D3D12_ROOT_SIGNATURE_DESC{2, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});

        D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2 * N_BIND, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        CHECK(v.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
        inc = v.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        for (int p = 0; p < 2; p++)
            for (int k = 0; k < N_BIND; k++) {
                const DBuf& x = BufP(k, p);
                const uint32_t s = StrideOf(k);
                if (x.off % s || x.size % s) Die(std::string("view of ") + BUF_NAMES[k] + " not aligned to its element");
                D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
                ud.Format = DXGI_FORMAT_UNKNOWN; ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                ud.Buffer.FirstElement = x.off / s; ud.Buffer.NumElements = (UINT)(x.size / s); ud.Buffer.StructureByteStride = s;
                D3D12_CPU_DESCRIPTOR_HANDLE hcpu = heap->GetCPUDescriptorHandleForHeapStart();
                hcpu.ptr += (SIZE_T)(p * N_BIND + k) * inc;
                v.dev->CreateUnorderedAccessView(x.r, nullptr, &ud, hcpu);
            }
        v.Drain();
        v.heap = heap.Get();
        for (const char* e : ENTRIES) pso[e] = MakePso(v, root.Get(), dxil / (std::string(e) + "_" + variant + ".dxil"));
        ClearDbg();
    }

    D3D12_GPU_DESCRIPTOR_HANDLE Table(int p) const {
        D3D12_GPU_DESCRIPTOR_HANDLE g = heap->GetGPUDescriptorHandleForHeapStart();
        g.ptr += (UINT64)p * N_BIND * inc;
        return g;
    }

    void Dispatch(const char* e, uint32_t gx, uint32_t gy, const Params& p) override {
        v.UseUav(); v.Flush();
        v.cl->SetComputeRootSignature(root.Get());
        v.cl->SetPipelineState(pso.at(e).Get());
        v.cl->SetComputeRoot32BitConstants(0, sizeof(Params) / 4, &p, 0);
        if (rootUav)
            for (int k = 0; k < N_BIND; k++) v.cl->SetComputeRootUnorderedAccessView(1 + k, v.VA(BufP(k, par)));
        else
            v.cl->SetComputeRootDescriptorTable(1, Table(par));
        v.cl->Dispatch(gx, gy, 1);
        v.Barrier();
    }

    Timing Time(const Params& fp, int sets, int per, const std::function<void()>& netRec) override {
        Timing t;
        std::vector<std::function<void()>> steps;
        TimingSteps(fp, netRec, steps, t);
        const int NS = (int)steps.size();
        t.seg.resize(NS); t.iso.resize(NS);
        const uint32_t nq = (uint32_t)per * (NS + 1);
        Stamps st(v, nq);
        std::vector<uint64_t> ts(nq);
        auto dt = [&](uint64_t a, uint64_t b) { return (double)(b - a) / v.tsFreq * 1e3; };
        for (int s = -3; s < sets; s++) {   // 3 warm-up sets
            v.Begin();
            for (int k = 0; k < per; k++) {
                st.Stamp(k * (NS + 1));
                for (int g = 0; g < NS; g++) { steps[g](); st.Stamp(k * (NS + 1) + g + 1); }
                Flip();
            }
            st.Resolve(nq); v.Submit(); st.Read(ts, nq);
            if (s < 0) continue;
            for (int k = 0; k < per; k++) {
                const uint64_t* q = &ts[(size_t)k * (NS + 1)];
                for (int g = 0; g < NS; g++) t.seg[g].push_back(dt(q[g], q[g + 1]));
                t.total.push_back(dt(q[0], q[NS]));
            }
        }
        for (int g = 0; g < NS; g++)
            for (int s = -1; s < sets; s++) {
                v.Begin();
                st.Stamp(0);
                for (int k = 0; k < per; k++) steps[g]();
                st.Stamp(1);
                st.Resolve(2); v.Submit(); st.Read(ts, 2);
                if (s >= 0) t.iso[g].push_back(dt(ts[0], ts[1]) / per);
            }
        return t;
    }
};

// ---------------------------------------------------------------------------------------------------- the network (D3D12)
// The 4-1 plain kernel (nn_conv.slang, IN_UAV 1), one dispatch per layer (21, the head not fused), the tiles of nn_net.h
// DefaultTile (build_spv.py --dxil writes nn_<index>_<f16|f32>.dxil and the manifest this checks). Root signature: 12 root
// constants (b0), the weights as a root SRV (t2), the output and the two inputs as root UAVs (u0, u1, u2).
struct PlainNetDx : NetBase {
    Dx& v;
    std::vector<TensorDef> T = NetTensors();
    std::vector<LayerDef> L = NetLayers();
    bool f32;
    DBuf wts, dummy;
    std::vector<DBuf> tb[2];   // the view of each tensor id at frame parity p
    std::vector<uint32_t> wofs, bofs;
    std::vector<ComPtr<ID3D12PipelineState>> pso;
    ComPtr<ID3D12RootSignature> root;
    std::vector<std::array<uint32_t, 3>> grid;
    size_t tensorBytes = 0, weightBytes = 0, aliasPeak = 0, scratchPeak = 0;
    bool aliased = false;

    std::string Desc() const override {
        return std::string("plain ") + (f32 ? "fp32" : "fp16") + " (D3D12" + (aliased ? ", tensors in the arena" : "") + ")";
    }
    size_t OwnTensorBytes() const override { return tensorBytes; }
    double WeightsMB() const override { return weightBytes / 1048576.0; }

    PlainNetDx(Dx& d, bool f32_, const DBuf& xin, const DBuf raw[2], const fs::path& ref, const fs::path& dxil, const DBuf* xinMem,
               const DBuf* scratch) : v(d), f32(f32_) {
        // weights: PyTorch OIHW fp32 -> per layer [chunk of 8 input ch][cout][tap][8] then the bias, 16-byte aligned (as
        // pass_run.cpp PlainNet / nn_run_d3d12.cpp)
        const NetWeights nw(ref);
        weightsFnv = nw.fnv;
        std::vector<float> wp;
        for (const LayerDef& Ld : L) {
            const float* W = nw.W(Ld);
            const float* B = nw.B(Ld);
            const int taps = Ld.ks * Ld.ks;
            while (wp.size() % 4) wp.push_back(0);
            wofs.push_back((uint32_t)wp.size());
            for (int ch = 0; ch < Ld.cin / 8; ch++)
                for (int co = 0; co < Ld.cout; co++)
                    for (int tp = 0; tp < taps; tp++)
                        for (int i = 0; i < 8; i++) wp.push_back(W[((size_t)co * Ld.cin + ch * 8 + i) * taps + tp]);
            while (wp.size() % 4) wp.push_back(0);
            bofs.push_back((uint32_t)wp.size());
            for (int co = 0; co < Ld.cout; co++) wp.push_back(B[co]);
        }
        wts = v.Make(wp.size() * 4, "weights", false);
        v.Upload(wts, wp.data(), wp.size() * 4);
        weightBytes = wp.size() * 4;
        dummy = v.Make(256, "network");

        // tensors: x_in and the output are the passes' views; the others their own resources, or (xinMem) in the arena
        for (int p = 0; p < 2; p++) tb[p].assign(T.size(), DBuf{});
        if (xinMem && !scratch) Die("--nn-alias: no scratch for the first tensors");
        std::vector<int> first(T.size(), 1 << 30), last(T.size(), -1);
        for (int s = 0; s < (int)L.size(); s++)
            for (int id : {L[s].in, L[s].lo, L[s].out})
                if (id >= 0) { first[id] = std::min(first[id], s); last[id] = std::max(last[id], s); }
        const uint64_t A = 256;
        auto up = [&](uint64_t x) { return (x + A - 1) / A * A; };
        std::vector<std::array<uint64_t, 3>> placed;   // offset, end, last layer, of the tensors in xin's memory
        uint64_t scr[2] = {0, 0};
        for (int id = 0; id < (int)T.size(); id++) {
            if (id == NET_X) { tb[0][id] = tb[1][id] = xin; continue; }
            if (id == NET_OUT) { tb[0][id] = raw[0]; tb[1][id] = raw[1]; continue; }
            if (last[id] < 0) continue;
            const uint64_t bytes = (uint64_t)T[id].c * T[id].h * T[id].w * (f32 ? 4 : 2);
            if (!xinMem) {
                tb[0][id] = tb[1][id] = v.Make(bytes, "network");
                tensorBytes += bytes;
                continue;
            }
            if (first[id] == 0) {   // alive while the first layer reads xin: in the previous state region of each parity
                for (int p = 0; p < 2; p++) {
                    const uint64_t at = up(scratch[p].off + scr[p]);
                    if (at + bytes > scratch[p].off + scratch[p].size) Die(std::string("--nn-alias: ") + T[id].name + " does not fit in the state region's scratch");
                    tb[p][id] = DBuf{scratch[p].r, at, bytes};
                    scr[p] = at + bytes - scratch[p].off;
                }
                scratchPeak = (size_t)std::max(scr[0], scr[1]);
                continue;
            }
            // first fit among the placed tensors still alive at first[id]
            std::vector<std::array<uint64_t, 3>> alive;
            for (auto& q : placed) if ((int)q[2] >= first[id]) alive.push_back(q);
            std::sort(alive.begin(), alive.end());
            uint64_t off = 0;
            for (auto& q : alive) { if (off + bytes <= q[0]) break; off = std::max(off, up(q[1])); }
            if (off + bytes > xinMem->size) Die(std::string("--nn-alias: ") + T[id].name + " does not fit in the xin buffer");
            tb[0][id] = tb[1][id] = DBuf{xinMem->r, xinMem->off + off, bytes};
            placed.push_back({off, off + bytes, (uint64_t)last[id]});
            aliasPeak = std::max(aliasPeak, (size_t)(off + bytes));
        }
        aliased = xinMem != nullptr;

        D3D12_ROOT_PARAMETER rp[5]{};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = {0, 0, sizeof(NetParams) / 4};
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rp[1].Descriptor = {2, 0};
        for (int k = 0; k < 3; k++) { rp[2 + k].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rp[2 + k].Descriptor = {(UINT)k, 0}; }
        root = MakeRoot(v, D3D12_ROOT_SIGNATURE_DESC{5, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});

        // the manifest of build_spv.py --dxil must match this table (one source: nn_net.h)
        const std::string vn = f32 ? "f32" : "f16";
        std::vector<std::string> man;
        {
            std::ifstream f(dxil / ("nn_manifest_" + vn + ".txt"));
            if (!f) Die("missing " + (dxil / ("nn_manifest_" + vn + ".txt")).string() + " (run build_spv.py --dxil)");
            std::string line;
            while (std::getline(f, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) man.push_back(line);
            }
        }
        if (man.size() != L.size()) Die("nn manifest: " + std::to_string(man.size()) + " layers, the table has " + std::to_string(L.size()));
        for (size_t i = 0; i < L.size(); i++) {
            const LayerDef& Ld = L[i];
            const TensorDef& to = T[Ld.out];
            Tile t = DefaultTile(Ld, to);
            char dd[512];
            std::snprintf(dd, sizeof dd, "%zu %s -DCIN=%d -DC1=%d -DCOUT=%d -DSTRIDE=%d -DKS=%d -DACT=%d -DOUTF32=%d -DTW=%d -DTH=%d -DPX=%d -DK=%d -DCOUTG=%d%s -DIN_UAV=1",
                          i, Ld.name, Ld.cin, Ld.c1, Ld.cout, Ld.stride, Ld.ks, Ld.act, Ld.outf32, t.tw, t.th, t.px, t.k, t.coutg, f32 ? " -DTF32=1" : "");
            if (man[i] != dd) Die("nn manifest differs from nn_net.h at layer " + std::to_string(i) + ":\n  " + man[i] + "\n  " + dd + "\n(run build_spv.py --dxil)");
            grid.push_back({(uint32_t)((to.w + t.tw - 1) / t.tw), (uint32_t)((to.h + t.th - 1) / t.th), (uint32_t)(Ld.cout / t.coutg)});
            char fn[64]; std::snprintf(fn, sizeof fn, "nn_%02zu_%s.dxil", i, vn.c_str());
            pso.push_back(MakePso(v, root.Get(), dxil / fn));
        }
        std::printf("network: plain kernel (D3D12), tensors %s, %zu dispatches, tensors %.2f MB of its own%s + weights %.2f MB (fp32)\n",
                    f32 ? "fp32" : "fp16", L.size(), tensorBytes / 1048576.0,
                    aliased ? (" (the first in the previous state region, " + std::to_string(scratchPeak) + " bytes; the rest in xin's memory, up to " +
                               std::to_string(aliasPeak) + " bytes)").c_str() : " (no reuse)",
                    weightBytes / 1048576.0);
    }

    void Record(int par) override {
        for (size_t i = 0; i < L.size(); i++) {
            const LayerDef& Ld = L[i];
            const TensorDef &ti = T[Ld.in], &to = T[Ld.out];
            NetParams p{(uint32_t)ti.w, (uint32_t)ti.h, (uint32_t)to.w, (uint32_t)to.h, 0, 0, wofs[i], bofs[i], 0, 0, 0, 0};
            if (Ld.lo >= 0) {
                p.Wlo = T[Ld.lo].w; p.Hlo = T[Ld.lo].h;
                p.sx = (float)T[Ld.lo].w / ti.w; p.sy = (float)T[Ld.lo].h / ti.h;
            }
            v.UseUav(); v.Use(wts.r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); v.Flush();
            v.cl->SetComputeRootSignature(root.Get());
            v.cl->SetPipelineState(pso[i].Get());
            v.cl->SetComputeRoot32BitConstants(0, sizeof(NetParams) / 4, &p, 0);
            v.cl->SetComputeRootShaderResourceView(1, v.VA(wts));
            v.cl->SetComputeRootUnorderedAccessView(2, v.VA(tb[par][Ld.out]));
            v.cl->SetComputeRootUnorderedAccessView(3, v.VA(tb[par][Ld.in]));
            v.cl->SetComputeRootUnorderedAccessView(4, v.VA(Ld.lo >= 0 ? tb[par][Ld.lo] : dummy));
            v.cl->Dispatch(grid[i][0], grid[i][1], grid[i][2]);
            v.Barrier();
        }
    }
};
