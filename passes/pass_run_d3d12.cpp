// Open RR Phase 4-4 (2026-12-07): runner of passes.slang on D3D12 (the same Slang source as pass_run's Vulkan, compiled to
// DXIL by build_spv.py --dxil), with the 4-1 plain network (nn_conv.slang, IN_UAV 1). The runs are pass_run's (pass_host.h
// Drive): --check (every intermediate vs the reference), --loop (the closed loop of the plan's criterion 1, 64 frames per
// scene), --time (timestamps), and the VRAM plan.
//
// Memory (the 4-3 layout, PassesCore::Place): the arena is ONE committed buffer resource (default heap) and every buffer of
// it (the two state regions, raw, the network's scratch, xin with guide / lightA in its memory, lightB, hv, work, stat) is a
// view at an offset: structured UAVs in the passes' descriptor tables (one table of u0-u19 per frame parity; with --root-uav
// root UAVs, as in the Unity plugin), root UAVs at GPU addresses for the network.
// Because the aliasing is inside one resource (no placed resources sharing a heap), no
// D3D12 aliasing barrier applies: the arena stays in the UAV state while the passes and the network run, and every
// dispatch is followed by a global UAV barrier (as Vulkan's global memory barrier), which orders the reuse of its memory
// across passes. The state of every resource is tracked and changed with explicit transitions (UAV <-> copy for the
// uploads / downloads of the checks); buffers decay to COMMON after each ExecuteCommandLists, as the runtime assumes.
//
// The network reads its inputs through UAVs (IN_UAV 1) because they are in the arena: D3D12 cannot read a resource
// through an SRV while it is in the UAV state. Its weights are their own resource, read through a root SRV. With
// --nn-alias its tensors live in the arena as with the 4-3 matrix-unit network on Vulkan (those alive at its first layer in
// the previous state region after raw, the others first-fit in xin's memory).
//
//   pass_run_d3d12 [--check] [--loop [--loop-frames 64]] [--reset-test 10] [--time 40] [--ref ref] [--scene 10048]
//                  [--frames 1,2] [--variant auto|prod|x32|dbg|dbg16] [--net plain] [--nn-alias] [--root-uav]
//                  [--device WARP | 5070 | auto] [--allow-gpu] [--debug [--gbv]] [--dxil <dir>] [--json out.json]
//                  [--stab [--dump-stab dir]]   (the whole list and the exit codes: the usage text in Run)
// --reset-test K (2027-01-01): flags 32 (drop the history) after K frames against a fresh start, bit for bit (pass_host.h)
// --stab (2026-12-10, v1.1 plan 4-1): the display stabilizer p8_stab after P7 in the loop and the timing (passes.slang P8);
// --dump-stab: the loop writes its per-frame inputs and output for the offline stabilizer check (not published) stabcheck (pass_host.h)
// --debug: the D3D12 debug layer (it must load, else the run stops); its errors / warnings are counted after every
// submission (ID3D12InfoQueue) and the first ones printed. --gbv: GPU-based validation as well (slow).
//
// Safety (the development log, not published Phase 4-1): the default device is WARP (the CPU implementation of D3D12); a GPU only with
// --allow-gpu and a --device naming it ("5070" does not match "5070 Ti"), and the dbg variants on a GPU only with --debug.
// A removed device is reported (with its reason) and the run stops (exit code 3).
#include "d3d12_host.h"   // Dx, Passes, PlainNetDx (4-5: shared with the Unity plugin); pass_host.h

#ifdef AGILITY_SDK_VERSION
// the D3D12 Agility SDK (retail) next to the exe in D3D12\ (CMake AGILITY_SDK_DIR): its runtime and debug layer
extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = AGILITY_SDK_VERSION; }
extern "C" { __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\"; }
#endif

// ---------------------------------------------------------------------------------------------------- main
static int Run(int argc, char** argv) {
    std::string device = "WARP", variant = "x32", jsonOut, sceneOnly, framesArg = "1,2,3,16,17,64", netArg;
    fs::path dumpO, dumpStab;
    bool stab = false;
#ifdef OPENRR_KIT
    // the release kit (release preparation): the shaders and the reference next to the exe (dxil\, ref\), no build path in the binary
    const fs::path exeDir = [] { wchar_t p[MAX_PATH]; GetModuleFileNameW(nullptr, p, MAX_PATH); return fs::path(p).parent_path(); }();
    fs::path ref = exeDir / "ref", dxil = exeDir / "dxil";
#else
    fs::path ref = "ref";
    fs::path dxil = fs::u8path(__FILE__).parent_path() / "_build" / "dxil";   // (UTF-8: /utf-8)
#endif
    bool check = false, allowGpu = false, debug = false, gbv = false, loop = false, splitP2 = false, nnAlias = false, rootUav = false, probe = false, selfTest = true;
    int timeSets = 0, timePer = 25, timeFrame = 2, loopFrames = 64, resetTest = 0;
    std::string timeScene;   // "": pass_host.h DriveCfg
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&] { return ArgValue(argc, argv, i); };
        if (a == "--check") check = true;
        else if (a == "--loop") loop = true;
        else if (a == "--net") netArg = val();
        else if (a == "--loop-frames") loopFrames = std::atoi(val());
        else if (a == "--reset-test") resetTest = std::atoi(val());   // 2027-01-01: flags 32 against a fresh start (pass_host.h)
        else if (a == "--ref") ref = val();
        else if (a == "--scene") sceneOnly = val();
        else if (a == "--frames") framesArg = val();
        else if (a == "--dxil") dxil = val();
        else if (a == "--variant") variant = val();
        else if (a == "--device") device = val();
        else if (a == "--allow-gpu") allowGpu = true;
        else if (a == "--probe") probe = true;   // print the adapter's capabilities and what auto would choose; run nothing
        else if (a == "--debug") debug = true;
        else if (a == "--gbv") gbv = true;
        else if (a == "--time") timeSets = std::atoi(val());
        else if (a == "--time-per") timePer = std::atoi(val());
        else if (a == "--time-split-p2") splitP2 = true;
        else if (a == "--nn-alias") nnAlias = true;
        else if (a == "--root-uav") rootUav = true;        // 4-5: the passes' UAVs as root descriptors (no heap), as in the Unity plugin
        else if (a == "--no-selftest") selfTest = false;   // 2026-12-18: skip the fp16 root UAV self-test (d3d12_host.h SelfTest16)
        else if (a == "--time-scene") timeScene = val();
        else if (a == "--time-frame") timeFrame = std::atoi(val());
        else if (a == "--json") jsonOut = val();
        else if (a == "--dump-o") dumpO = val();   // 4-6 M4: every loop frame's O and s (pass_host.h DriveCfg::dumpO)
        else if (a == "--stab") stab = true;           // 2026-12-10: the display stabilizer p8_stab (DriveCfg::stab)
        else if (a == "--dump-stab") dumpStab = val();   // its per-frame inputs and output for adaptive_spp stabcheck
        else Die("unknown argument " + a);
    }
    std::printf("RAVEN RR %s, D3D12 runner\n", RAVEN_RR_RELEASE);
    if (!check && !loop && timeSets <= 0 && !probe && resetTest <= 0)
        Die(std::string("usage: pass_run_d3d12 [--probe] [--check [--frames 1,2]] [--loop [--loop-frames 64]] [--reset-test 10] "
            "[--time SETS [--time-per 25] [--time-scene id] [--time-frame 2] [--time-split-p2]] [--ref dir] "
            "[--scene id] [--dxil dir] [--variant auto|x32|prod|dbg|dbg16] [--net auto|plain [--nn-alias]] [--root-uav [--no-selftest]] "
            "[--stab [--dump-stab dir]] [--device auto|WARP|5070] [--allow-gpu] [--debug [--gbv]] [--json out.json] [--dump-o dir]") + RC_HELP);
    if (netArg == "auto") netArg = "plain";   // release kit: D3D12 has only the plain network (no matrix units here yet)
    if (!netArg.empty() && netArg != "plain") Die("--net plain (D3D12 has no matrix-unit network here)");
    if (variant != "auto" && variant != "prod" && variant != "x32" && variant != "dbg" && variant != "dbg16") Die("--variant auto|prod|x32|dbg|dbg16 on D3D12");
    if (gbv && !debug) Die("--gbv needs --debug");
    std::vector<int> frames;
    { std::stringstream ss(framesArg); std::string x; while (std::getline(ss, x, ',')) frames.push_back(std::atoi(x.c_str())); }
    // slangc's DXIL is signed by dxil.dll at build time; nothing else is needed at run time

    // ---------------------------------------------------------------- the debug layer (before the device)
    bool debugOn = false, gbvOn = false;
    if (debug) {
        ComPtr<ID3D12Debug> dbg;
        HRESULT hr = D3D12GetDebugInterface(IID_PPV_ARGS(&dbg));
        if (FAILED(hr)) Die("--debug: the D3D12 debug layer is not available here (D3D12GetDebugInterface 0x" + [&] { char s[16]; std::snprintf(s, sizeof s, "%08lx", (unsigned long)hr); return std::string(s); }() + ")");
        dbg->EnableDebugLayer();
        debugOn = true;
        if (gbv) {
            ComPtr<ID3D12Debug1> d1;
            if (FAILED(dbg.As(&d1))) Die("--gbv: no ID3D12Debug1");
            d1->SetEnableGPUBasedValidation(TRUE);
            gbvOn = true;
        }
    }
    // which debug layer DLL the runtime loaded (the Agility SDK's in D3D12\, or the system's from Graphics Tools)
    auto layersModule = []() -> std::string {
        HMODULE m[1024]; DWORD n = 0;
        if (!EnumProcessModules(GetCurrentProcess(), m, sizeof m, &n)) return "unknown";
        for (DWORD i = 0; i < n / sizeof(HMODULE); i++) {
            char p[MAX_PATH]; GetModuleFileNameA(m[i], p, MAX_PATH);
            std::string s = p;
            for (auto& c : s) c = (char)std::tolower((unsigned char)c);
            if (s.find("d3d12sdklayers.dll") != std::string::npos) return p;
        }
        return "not loaded";
    };

    // ---------------------------------------------------------------- the adapter (WARP unless --allow-gpu)
    ComPtr<IDXGIFactory6> factory;
    CHECK(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
    ComPtr<IDXGIAdapter1> pick;
    std::wstring gpuName;
    const bool warp = device == "WARP" || device == "warp";
    if (warp) {
        CHECK(factory->EnumWarpAdapter(IID_PPV_ARGS(&pick)));
        gpuName = L"WARP";
    } else if (device == "auto") {
        // release kit: the first hardware adapter in the high-performance order (a discrete GPU before an integrated one)
        ComPtr<IDXGIAdapter1> a;
        for (UINT i = 0; factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) != DXGI_ERROR_NOT_FOUND; i++) {
            DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d);
            if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            pick = a; gpuName = d.Description;
            break;
        }
        if (!pick) Die("no hardware D3D12 adapter");
        if (!allowGpu && !probe) Die("refusing a GPU without --allow-gpu: new kernels run on WARP first");
        if (variant.rfind("dbg", 0) == 0 && !debugOn) Die("the dbg variants on a GPU go with the debug layer (--debug)");
    } else {
        ComPtr<IDXGIAdapter1> a;
        std::wstring want(device.begin(), device.end());
        for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; i++) {
            DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d);
            std::wstring nm = d.Description;
            size_t pos = nm.find(L"RTX " + want);
            if (pos == std::wstring::npos) continue;
            std::wstring rest = nm.substr(pos + 4 + want.size());
            if (!rest.empty() && rest[0] == L' ' && rest.size() > 1 && iswalpha(rest[1])) continue;   // "5070" is not "5070 Ti"
            pick = a; gpuName = nm;
            break;
        }
        if (!pick) Die("no D3D12 adapter matching " + device);
        if (!allowGpu && !probe) Die("refusing a GPU without --allow-gpu: new kernels run on WARP first");
        if (variant.rfind("dbg", 0) == 0 && !debugOn) Die("the dbg variants on a GPU go with the debug layer (--debug)");
    }
    {   // the adapter as the report names it: vendor, device, driver (user-mode driver version)
        DXGI_ADAPTER_DESC1 d; pick->GetDesc1(&d);
        LARGE_INTEGER umd{};
        const bool haveUmd = SUCCEEDED(pick->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd));
        std::printf("D3D12 adapter: vendor 0x%04x device 0x%04x, dedicated video memory %.0f MB, driver %s\n", d.VendorId, d.DeviceId,
                    d.DedicatedVideoMemory / 1048576.0, haveUmd ? (std::to_string(HIWORD(umd.HighPart)) + "." + std::to_string(LOWORD(umd.HighPart)) + "." +
                                                                   std::to_string(HIWORD(umd.LowPart)) + "." + std::to_string(LOWORD(umd.LowPart))).c_str() : "?");
    }
    Dx v;
    for (wchar_t ch : gpuName) v.name += (ch < 128) ? (char)ch : '?';
    ComPtr<IDXGIAdapter3> ad3;
    pick.As(&ad3);
    auto localUsage = [&]() -> double {
        DXGI_QUERY_VIDEO_MEMORY_INFO mi{};
        if (!ad3 || FAILED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mi))) return -1;
        return mi.CurrentUsage / 1048576.0;
    };
    CHECK(D3D12CreateDevice(pick.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&v.dev)));
    const double usage0 = localUsage();
    if (debugOn) {
        if (FAILED(v.dev.As(&v.iq))) Die("--debug: no ID3D12InfoQueue (the debug layer did not attach)");
        v.iq->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, FALSE);
        v.iq->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, FALSE);
        v.iq->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_WARNING, FALSE);
        v.iq->SetMessageCountLimit(1 << 20);
    }
    // the capabilities; with the Agility SDK through CheckFeatureSupport1 and its SDK version (the debug layer warns,
    // id 989, about the old call: reported capabilities are then clamped to what that SDK version knew)
    auto feature = [&](D3D12_FEATURE f, void* data, UINT size) {
#ifdef AGILITY_SDK_VERSION
        ComPtr<ID3D12Device16> d16;
        if (SUCCEEDED(v.dev.As(&d16))) return d16->CheckFeatureSupport1(f, data, size, AGILITY_SDK_VERSION);
#endif
        return v.dev->CheckFeatureSupport(f, data, size);
    };
    // (2027-01-01) an older D3D12 runtime (Windows 10) does not know every query: what it cannot answer is not supported
    const D3D_SHADER_MODEL sm = HighestShaderModel(feature);
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
    if (FAILED(feature(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4))) o4 = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1{};
    if (FAILED(feature(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof o1))) o1 = {};
    const std::string layersPath = debugOn ? layersModule() : "off";
    if (!sm) Die("no D3D12 shader model 6.2 here (this GPU, its driver or this Windows version): RAVEN RR needs it");
    const bool variantAuto = variant == "auto";
    if (variant == "auto") {   // release kit: fp16 where 4-3 / 4-4 put it when the adapter has native 16-bit ops, else everything fp32
        variant = o4.Native16BitShaderOpsSupported ? "prod" : "x32";
        std::printf("variant: auto -> %s\n", variant.c_str());
    }
    if ((variant == "prod" || variant == "dbg16") && !o4.Native16BitShaderOpsSupported) Die("no native 16-bit shader ops here, which " + variant + " needs: use --variant x32 (or auto)");
    std::printf("D3D12 device: %s, shader model %d.%d, native 16-bit %d, waves %u-%u; debug layer %s%s (%s)\n", v.name.c_str(),
                (int)sm >> 4, (int)sm & 15, (int)o4.Native16BitShaderOpsSupported, o1.WaveLaneCountMin,
                o1.WaveLaneCountMax, debugOn ? "on" : "off", gbvOn ? " + GPU-based validation" : "", layersPath.c_str());
#ifdef AGILITY_SDK_VERSION
    std::printf("D3D12 Agility SDK %d requested (D3D12\\ next to the exe)\n", AGILITY_SDK_VERSION);
#endif
    if (probe) { std::printf("network: %s; probe only: nothing run\n", netArg.empty() ? "none" : "plain (D3D12)"); return 0; }
    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
    CHECK(v.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&v.q)));
    CHECK(v.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&v.alloc)));
    CHECK(v.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, v.alloc.Get(), nullptr, IID_PPV_ARGS(&v.cl)));
    CHECK(v.cl->Close());
    CHECK(v.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&v.fence)));
    v.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    { UINT64 f; CHECK(v.q->GetTimestampFrequency(&f)); v.tsFreq = (double)f; }
    v.Drain();
    // 2026-12-18: prod with root UAVs (as in the Unity plugin) only after the self-test of fp16 root UAVs passes; auto falls
    // back to x32 when it fails, an explicit prod stays (with a warning), so the diagnosis can still reproduce the fault
    if (selfTest && rootUav && variant == "prod") {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string st = SelfTest16(v, dxil);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (st.empty()) std::printf("self-test fp16 root UAVs: ok (%.0f ms)\n", ms);
        else if (variantAuto) { variant = "x32"; std::printf("self-test fp16 root UAVs: FAILED (%s) -> variant x32\n", st.c_str()); }
        else std::printf("self-test fp16 root UAVs: FAILED (%s); variant prod kept as asked (--variant prod)\n", st.c_str());
    }
    std::printf("using: %s, variant %s\n", v.name.c_str(), variant.c_str());

    // ---------------------------------------------------------------- the runs (pass_host.h Drive)
    DriveCfg c;
    c.check = check; c.loop = loop; c.splitP2 = splitP2; c.nnAlias = nnAlias;
    c.timeSets = timeSets; c.timePer = timePer; c.timeFrame = timeFrame; c.loopFrames = loopFrames; c.resetTest = resetTest;
    c.timeScene = timeScene; c.netArg = netArg; c.variant = variant; c.jsonOut = jsonOut; c.sceneOnly = sceneOnly;
    c.frames = frames; c.ref = ref; c.dumpO = dumpO;
    c.stab = stab; c.dumpStab = dumpStab;
    c.cpuImpl = warp;
    c.devName = v.name + " (D3D12)";
    c.validation = debugOn; c.valErrors = &v.errors; c.valWarnings = &v.warnings;
    c.extraJson = [&]() {
        v.Drain();
        std::ostringstream o;
        o << "\"api\": \"D3D12\", \"debug_layer\": " << (debugOn ? "true" : "false") << ", \"gpu_based_validation\": " << (gbvOn ? "true" : "false")
          << ", \"root_uav\": " << (rootUav ? "true" : "false") << ", \"debug_layer_dll\": \"";
        for (char ch : layersPath) o << (ch == '\\' ? std::string("/") : std::string(1, ch));
        o << "\", \"debug_infos\": " << v.infos << ", \"allocated_mb\": {";
        bool first = true;
        double tot = 0;
        for (auto& [tag, bytes] : v.AllocatedByTag()) { o << (first ? "" : ", ") << "\"" << tag << "\": " << bytes / 1048576.0; first = false; tot += bytes / 1048576.0; }
        const double u = localUsage();
        o << "}, \"allocated_total_mb\": " << tot << ", \"process_local_usage_mb\": {\"after_device\": " << usage0 << ", \"end\": " << u << "}";
        std::printf("D3D12 resources as allocated (MB):");
        for (auto& [tag, bytes] : v.AllocatedByTag()) std::printf(" %s %.2f", tag.c_str(), bytes / 1048576.0);
        std::printf("; process local memory usage %.2f MB after the device, %.2f MB at the end\n", usage0, u);
        return o.str();
    };
    std::function<PassesCore<Dx, DBuf>*(uint32_t, uint32_t)> makePasses = [&](uint32_t W, uint32_t H) -> PassesCore<Dx, DBuf>* {
        return new Passes(v, W, H, dxil, variant, nullptr, nullptr, rootUav, stab);
    };
    std::function<NetBase*(PassesCore<Dx, DBuf>&)> makeNet = [&](PassesCore<Dx, DBuf>& P) -> NetBase* {
        return new PlainNetDx(v, P.x32, P.b[B_XIN], P.rawP, ref, dxil, nnAlias ? &P.b[B_XIN] : nullptr, nnAlias ? P.scratch : nullptr);
    };
    const int rc = Drive<Dx, DBuf>(v, c, makePasses, makeNet);
    v.Drain();
    if (debugOn) std::printf("debug layer: %lld errors, %lld warnings (%lld info messages)\n", v.errors, v.warnings, v.infos);
    return rc == RC_OK && v.errors ? (int)RC_REPORTS : rc;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return Run(argc, argv); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return RC_CANNOT_RUN; }   // (e.g. a folder that does not exist)
}
