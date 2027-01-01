// Open RR Phase 4-2 (2026-12-06): runner of passes.slang (Vulkan), portable (Windows MSVC / Linux g++).
//
// --check: for every scene of the reference (ref, the reference exporter of the training code (not published)) and every frame with the
// intermediates (stage_fNN: frames 1, 2, 3, 16, 17, 64), start from the reference's state before the frame (state_in)
// and the frame's inputs, run the passes and compare every intermediate with the reference:
//   P0      s (exposure) and the depth mean
//   P1-P2   F (the A-trous x5)
//   P3-P6   static inputs, x_in, H, v, n_w, N_w, FSp, ef, es, Nfs, es_rgb, dh: "chained" (on our own F) and "iso"
//           (the reference's F uploaded in place of ours, so that the later passes are checked on their own)
//   P7      C, a_net, gate, a, O, next n and N, on the reference's network output (raw, fp32) and the iso run
// Continuous values: relative L1 (sum |ours - ref| / sum |ref|). The hard thresholds (validity v, the rule's gate) can flip
// at single pixels when an input moves by an ulp: counted as pixels that differ (v, gate) or |difference| > 1e-2 (a).
//
// FSp and dh are also compared by their largest absolute error (they meet thresholds of ~0.01 and 0.05), and for every pixel
// whose gate differs, the distance of the reference's FSp / dh to the threshold is reported ("gate flip margin").
//
// --loop: the closed loop of 3-Z / the plan's criterion 1 on the passes + the 4-1 plain network (PlainNet): 64 frames per
// scene from the reference's state before frame 1, the own output fed back as history, O / alpha / v of every frame vs the
// PyTorch fp32 loop (ref.bin). --variant x32 (or dbg) = everything fp32 (criterion 1e-4), prod (or dbg16) = x_in, the
// A-trous light and the network's tensors fp16 (criterion 5e-3); p32 = prod with the light fp32 (4-3 before 2026-12-07);
// sall = prod with the state, H, v fp16 as well (rejected: the slow averages stall, the error grows). The plain network is not the matrix-unit one of 4-3 (lavapipe has no matrix units).
// --net cm (Phase 4-3, 2026-12-07): the 4-1 matrix-unit network instead (CmNet; fp16, so --variant prod or dbg16; the dbg16
// variant also checks its accesses, DEBUGOOB), with --nn-tile name=tw,th,wm,coutg[,dbuf] per layer (cm_sweep.py best.json).
// --nn-alias (2026-12-07, VRAM): the network's tensors not alive at its first layer live in the memory of xin.
// With --net (plain or cm), --time also times the network between P6 and P7: the whole frame of the loop.
//
// --time SETS: one frame (--time-scene, --time-frame) repeated: SETS submissions of --time-per frames back to back, a
// timestamp after each pass group (median, p90), and each group alone --time-per times between two timestamps (4-1's layer
// timing). On lavapipe this only exercises the code; the times mean something on a GPU only.
//
//   pass_run [--check] [--time 40] [--ref ref] [--scene 10048] [--frames 1,2] [--spv <dir>]
//            [--variant x32] [--loop [--loop-frames 64]] [--reset-test 10] [--net auto|plain|cm
//            [--nn-tile name=tw,th,wm,coutg[,dbuf]]...] [--device llvmpipe | 5070 | auto] [--allow-gpu] [--validation]
//            [--json out.json] [--stab [--dump-stab dir]]   (the whole list and the exit codes: the usage text in Run)
// --reset-test K (2027-01-01): flags 32 (drop the history) after K frames against a fresh start, bit for bit (pass_host.h)
// --stab (2026-12-10, v1.1 plan 4-1): the display stabilizer p8_stab after P7 in the loop and the timing (passes.slang P8);
// --dump-stab: the loop writes its per-frame inputs and output for the offline stabilizer check (not published) stabcheck (pass_host.h)
// The SPIR-V comes from build_spv.py (_build/spv/<entry>_<variant>.spv; variants prod, x32, dbg, dbg16, p32, sall; the
// networks nn_*.spv and cm/cm3_*.spv).
//
// Safety (the development log, not published Phase 4-1: new kernels faulted the RTX 5070 and froze the desktop): the default device is
// the CPU implementation (lavapipe, "llvmpipe"); a GPU is used only with --allow-gpu and a --device naming it ("5070" does
// not match "5070 Ti"), and the dbg variants only with the validation layer on a GPU. Robust buffer access is on when the
// device has it; the dbg variants check every buffer access in the shader (DEBUGOOB).
#include <vulkan/vulkan.h>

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

// (OPENRR_KIT, the release kit, release preparation: the shaders and the reference next to the exe (spv\, ref\); no source
// tree, no compiler, and no path of the build machine in the binary)
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif
// 2027-01-01: Die and VKC throw (main prints the text and ends with the exit code), so that --net auto can go on with the
// plain network when the matrix-unit one cannot be created
#define PASS_HOST_THROW 1
#include "pass_host.h"   // the backend-free part (Phase 4-4): reference files, PassesCore, Drive; and ../nn/nn_net.h

struct VkLost : std::runtime_error { using std::runtime_error::runtime_error; };   // VK_ERROR_DEVICE_LOST
static void VkCheck(VkResult r, const char* what, int line) {
    if (r == VK_SUCCESS) return;
    const std::string m = std::string("FAILED ") + what + ": " + std::to_string((int)r) + " (line " + std::to_string(line) + ")";
    if (r == VK_ERROR_DEVICE_LOST) throw VkLost(m + ", VK_ERROR_DEVICE_LOST");
    throw std::runtime_error(m);
}
#define VKC(x) VkCheck((x), #x, __LINE__)

// Starts a program with an argument list (no shell, so folders may hold spaces or any other character; 2027-01-01) and waits
// for it; what it prints goes to `log`. Its exit code, or -1 when it could not be started
static int RunTool(const fs::path& exe, const std::vector<fs::path>& args, const fs::path& log) {
#ifdef _WIN32
    std::wstring cmd = L"\"" + exe.wstring() + L"\"";   // (nothing here holds a quote or ends in a backslash)
    for (const fs::path& a : args) cmd += L" \"" + a.wstring() + L"\"";
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE h = CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOW si{sizeof si};
    si.dwFlags = STARTF_USESTDHANDLES; si.hStdOutput = si.hStdError = h;
    PROCESS_INFORMATION pi{};
    DWORD rc = (DWORD)-1;
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        WaitForSingleObject(pi.hProcess, INFINITE);
        GetExitCodeProcess(pi.hProcess, &rc);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    }
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    return (int)rc;
#else
    std::vector<std::string> s{exe.string()};
    for (const fs::path& a : args) s.push_back(a.string());
    std::vector<char*> av;
    for (std::string& x : s) av.push_back(x.data());
    av.push_back(nullptr);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 1, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);
    pid_t pid = 0; int st = 0;
    const bool ran = posix_spawnp(&pid, av[0], &fa, nullptr, av.data(), environ) == 0 && waitpid(pid, &st, 0) == pid;
    posix_spawn_file_actions_destroy(&fa);
    return ran && WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
}


// ---------------------------------------------------------------------------------------------------- Vulkan basics
struct VBuf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; VkDeviceSize size = 0, off = 0; };   // off: in m (an arena)

struct Vk {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};
    std::string name;
    double tsNs = 1;              // timestamp period (ns per tick)
    uint64_t tsMask = ~0ull;      // valid bits of the timestamps

    uint32_t MemType(uint32_t bits, VkMemoryPropertyFlags want) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
        Die("no memory type");
        return 0;
    }
    VBuf Make(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
        VBuf b; b.size = size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VKC(vkCreateBuffer(dev, &bi, nullptr, &b.b));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.b, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = MemType(mr.memoryTypeBits, props);
        VKC(vkAllocateMemory(dev, &ai, nullptr, &b.m));
        VKC(vkBindBufferMemory(dev, b.b, b.m, 0));
        return b;
    }
    void Free(VBuf& b) { vkDestroyBuffer(dev, b.b, nullptr); vkFreeMemory(dev, b.m, nullptr); b = {}; }
    void Begin() {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(cb, &bi));
    }
    void Submit() {
        VKC(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(q, 1, &si, fence));
        VKC(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VKC(vkResetFences(dev, 1, &fence));
        VKC(vkResetCommandBuffer(cb, 0));
    }
    void Barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void Upload(VBuf& dst, const void* data, size_t n, size_t dstOff = 0) {
        VBuf st = Make(n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* m; VKC(vkMapMemory(dev, st.m, 0, n, 0, &m)); std::memcpy(m, data, n); vkUnmapMemory(dev, st.m);
        Begin(); Barrier();
        VkBufferCopy bc{0, dstOff, n}; vkCmdCopyBuffer(cb, st.b, dst.b, 1, &bc);
        Barrier(); Submit();
        Free(st);
    }
    std::vector<uint8_t> Download(VBuf& src) {
        VBuf st = Make(src.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        Begin(); Barrier();
        VkBufferCopy bc{0, 0, src.size}; vkCmdCopyBuffer(cb, src.b, st.b, 1, &bc);
        Submit();
        std::vector<uint8_t> out(src.size);
        void* m; VKC(vkMapMemory(dev, st.m, 0, src.size, 0, &m)); std::memcpy(out.data(), m, src.size); vkUnmapMemory(dev, st.m);
        Free(st);
        return out;
    }
    std::vector<float> DownloadF(VBuf& src) {
        auto b = Download(src);
        std::vector<float> f(b.size() / 4); std::memcpy(f.data(), b.data(), f.size() * 4);
        return f;
    }
};

// ---------------------------------------------------------------------------------------------------- the passes (Vulkan)
// PassesCore (pass_host.h) with the Vulkan objects: the arena is one VkDeviceMemory with the buffers bound at the offsets of
// PassesCore::Place, one descriptor set per frame parity, one pipeline per entry point.
struct Passes : PassesCore<Vk, VBuf> {
    VkDeviceMemory arena = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorSet ds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};   // per parity
    std::map<std::string, VkPipeline> pipe;

    // stab_ (2026-12-10): the display stabilizer's history (PassesCore::sb, own memory) at full size, else 256-byte placeholders
    Passes(Vk& vk, uint32_t w, uint32_t h, const fs::path& spv, const std::string& variant, bool stab_ = false)
        : PassesCore(vk, w, h, variant, stab_) {
        const VkBufferUsageFlags SB = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        for (int k : {B_INP, B_OUT, B_DH, B_DBG}) { b[k] = v.Make(BytesOf(k), SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); ownBytes += b[k].size; }
        for (int p = 0; p < 2; p++) sb[p] = v.Make(BytesOf(B_SBP), SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        // the arena: create the buffers, place them (offsets aligned to the largest alignment asked), allocate once, bind
        uint32_t bits = ~0u;
        std::map<VkBuffer, VkDeviceSize> need;
        auto create = [&](VBuf& x, VkDeviceSize bytes) {
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = bytes; bi.usage = SB; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VKC(vkCreateBuffer(v.dev, &bi, nullptr, &x.b));
            x.size = bytes;
            VkMemoryRequirements mr; vkGetBufferMemoryRequirements(v.dev, x.b, &mr);
            align = std::max<uint64_t>(align, mr.alignment); bits &= mr.memoryTypeBits; need[x.b] = mr.size;
        };
        for (int p = 0; p < 2; p++) { create(stT[p], BytesOf(B_STP)); create(stS[p], BytesOf(B_STPS)); create(stH[p], BytesOf(B_STPH)); create(rawP[p], BytesOf(B_RAW)); }
        for (int k : {B_XIN, B_GUIDE, B_LA, B_LB, B_HV, B_WORK, B_STAT}) create(b[k], BytesOf(k));
        Place([&](const VBuf& x) -> uint64_t { return need.at(x.b); });
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = arenaSize; ai.memoryTypeIndex = v.MemType(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VKC(vkAllocateMemory(v.dev, &ai, nullptr, &arena));
        auto bind = [&](VBuf& x) { x.m = arena; VKC(vkBindBufferMemory(v.dev, x.b, arena, x.off)); };
        for (int p = 0; p < 2; p++) { bind(stT[p]); bind(stS[p]); bind(stH[p]); bind(rawP[p]); scratch[p].m = arena; }
        for (int k : {B_XIN, B_GUIDE, B_LA, B_LB, B_HV, B_WORK, B_STAT}) bind(b[k]);
        VkDescriptorSetLayoutBinding bd[N_BIND]{};
        for (uint32_t k = 0; k < N_BIND; k++) { bd[k].binding = k; bd[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bd[k].descriptorCount = 1; bd[k].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = N_BIND; dli.pBindings = bd;
        VKC(vkCreateDescriptorSetLayout(v.dev, &dli, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        VKC(vkCreatePipelineLayout(v.dev, &pli, nullptr, &pl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * N_BIND};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 2; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VKC(vkCreateDescriptorPool(v.dev, &dpi, nullptr, &dp));
        const VkDescriptorSetLayout two[2] = {dsl, dsl};
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = dp; dai.descriptorSetCount = 2; dai.pSetLayouts = two;
        VKC(vkAllocateDescriptorSets(v.dev, &dai, ds));
        for (int p = 0; p < 2; p++) {
            VkDescriptorBufferInfo bi[N_BIND]; VkWriteDescriptorSet wr[N_BIND];
            for (int k = 0; k < N_BIND; k++) {
                bi[k] = {BufP(k, p).b, 0, VK_WHOLE_SIZE};
                wr[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[p], (uint32_t)k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k], nullptr};
            }
            vkUpdateDescriptorSets(v.dev, N_BIND, wr, 0, nullptr);
        }
        for (const char* e : ENTRIES) {
            fs::path f = spv / (std::string(e) + "_" + variant + ".spv");
            std::ifstream in(f, std::ios::binary);
            if (!in) Die("missing " + f.string() + " (run build_spv.py)");
            std::vector<char> code((std::istreambuf_iterator<char>(in)), {});
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = code.size(); smi.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VkShaderModule sm; VKC(vkCreateShaderModule(v.dev, &smi, nullptr, &sm));
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            const char* entry = std::strncmp(e, "p2_atrous", 9) == 0 ? "p2_atrous" : e;
            cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, entry, nullptr};
            cpci.layout = pl;
            VkPipeline p; VKC(vkCreateComputePipelines(v.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
            vkDestroyShaderModule(v.dev, sm, nullptr);
            pipe[e] = p;
        }
        ClearDbg();
    }

    void Dispatch(const char* e, uint32_t gx, uint32_t gy, const Params& p) override {
        vkCmdBindPipeline(v.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.at(e));
        vkCmdBindDescriptorSets(v.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[par], 0, nullptr);
        vkCmdPushConstants(v.cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
        vkCmdDispatch(v.cb, gx, gy, 1);
        v.Barrier();
    }

    Timing Time(const Params& fp, int sets, int per, const std::function<void()>& netRec) override {
        Timing t;
        std::vector<std::function<void()>> steps;
        TimingSteps(fp, netRec, steps, t);
        const int NS = (int)steps.size();
        t.seg.resize(NS); t.iso.resize(NS);
        const uint32_t nq = (uint32_t)per * (NS + 1);
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = nq;
        VkQueryPool qp; VKC(vkCreateQueryPool(v.dev, &qi, nullptr, &qp));
        std::vector<uint64_t> ts(nq);
        auto read = [&](uint32_t n) {
            VKC(vkGetQueryPoolResults(v.dev, qp, 0, n, n * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        };
        auto dt = [&](uint64_t a, uint64_t b) { return (double)((b - a) & v.tsMask) * v.tsNs * 1e-6; };
        auto stamp = [&](uint32_t q) { vkCmdWriteTimestamp(v.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q); };
        for (int s = -3; s < sets; s++) {   // 3 warm-up sets
            v.Begin(); vkCmdResetQueryPool(v.cb, qp, 0, nq);
            for (int k = 0; k < per; k++) {
                stamp(k * (NS + 1));
                for (int g = 0; g < NS; g++) { steps[g](); stamp(k * (NS + 1) + g + 1); }
                Flip();
            }
            v.Submit(); read(nq);
            if (s < 0) continue;
            for (int k = 0; k < per; k++) {
                const uint64_t* q = &ts[(size_t)k * (NS + 1)];
                for (int g = 0; g < NS; g++) t.seg[g].push_back(dt(q[g], q[g + 1]));
                t.total.push_back(dt(q[0], q[NS]));
            }
        }
        for (int g = 0; g < NS; g++)
            for (int s = -1; s < sets; s++) {
                v.Begin(); vkCmdResetQueryPool(v.cb, qp, 0, 2);
                stamp(0);
                for (int k = 0; k < per; k++) steps[g]();
                stamp(1);
                v.Submit(); read(2);
                if (s >= 0) t.iso[g].push_back(dt(ts[0], ts[1]) / per);
            }
        vkDestroyQueryPool(v.dev, qp, nullptr);
        return t;
    }
};

// ---------------------------------------------------------------------------------------------------- the network
// --nn-upto N (release preparation bring-up, 2026-12-16): record only the network's first N dispatches (new kernels on a GPU
// one layer more at a time; the outputs are then incomplete, so the loop's verdict means nothing and is not in the exit
// code, only faults count)
static size_t gNnUpto = SIZE_MAX;
// The 4-1 plain kernel (nn/nn_conv.slang; no matrix units, so it also runs on lavapipe), one dispatch per
// layer (21, the head not fused), tiles of nn_net.h DefaultTile (its Vulkan tiles). f32: tensors fp32 (TF32 1), else fp16 as in 4-1. The
// network reads x_in from the passes' xin buffer and writes the passes' raw buffer (NHWC 8 fp32), so nothing is copied.
// SPIR-V from build_spv.py (nn_<index>_<f16|f32>.spv); its manifest must list the same defines as the table here.
struct PlainNet : NetBase {
    Vk& v;
    std::vector<TensorDef> T = NetTensors();
    std::vector<LayerDef> L = NetLayers();
    bool f32;
    std::vector<VBuf> own;           // the intermediate tensors (A0 .. Z)
    std::vector<VkBuffer> tb[2];     // buffer of each tensor id at frame parity p (raw alternates)
    VBuf wts, dummy;
    std::vector<uint32_t> wofs, bofs;
    std::vector<VkPipeline> pipe;
    std::vector<VkDescriptorSet> ds[2];
    std::vector<std::array<uint32_t, 3>> grid;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    size_t tensorBytes = 0, weightBytes = 0;

    bool debugOob = false;   // the DEBUGOOB builds (nn_<i>_<f16|f32>dbg.spv; binding 4 = the reports, as CmNet)
    VBuf dbg;
    std::string Desc() const override { return std::string("plain ") + (f32 ? "fp32" : "fp16") + (debugOob ? ", DEBUGOOB" : ""); }
    size_t OwnTensorBytes() const override { return tensorBytes; }
    double WeightsMB() const override { return weightBytes / 1048576.0; }

    void ClearDbg() { std::vector<uint32_t> z(1 + 16 * 4 + 9, 0); v.Upload(dbg, z.data(), z.size() * 4); }
    long long TakeDbg(const char* what) override {
        if (!debugOob) return 0;
        auto b = v.Download(dbg);
        const uint32_t* d = reinterpret_cast<const uint32_t*>(b.data());
        if (!d[0]) return 0;
        static const char* kinds[] = {"?", "inLo", "inA", "weights", "?", "bias", "output", "?", "?"};
        std::printf("  !! DEBUGOOB (plain network, %s): %u out-of-range accesses (skipped); per kind:", what, d[0]);
        for (int k = 1; k <= 8; k++) if (d[65 + k]) std::printf(" %s %u", kinds[k], d[65 + k]);
        std::printf("\n");
        for (uint32_t k = 0; k < std::min<uint32_t>(d[0], 8); k++) {
            const uint32_t* e = d + 1 + k * 4;
            std::printf("     %s byte offset %u size %u group %u,%u,%u thread %u\n", kinds[std::min<uint32_t>(e[0], 8)], e[1], e[2], e[3] & 255,
                        (e[3] >> 8) & 255, (e[3] >> 16) & 255, e[3] >> 24);
        }
        oobTotal += d[0];
        ClearDbg();
        return d[0];
    }

    PlainNet(Vk& vk, bool f32_, VkBuffer xin, const VkBuffer raw[2], const fs::path& ref, const fs::path& spv, bool dbgOob = false)
        : v(vk), f32(f32_), debugOob(dbgOob) {
        const VkBufferUsageFlags SB = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        // weights: PyTorch OIHW fp32 -> per layer [chunk of 8 input ch][cout][tap][8] then the bias, 16-byte aligned (as
        // nn_run_vk.cpp / nn_run_d3d12.cpp)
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
        wts = v.Make(wp.size() * 4, SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        v.Upload(wts, wp.data(), wp.size() * 4);
        weightBytes = wp.size() * 4;
        dummy = v.Make(256, SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (debugOob) { dbg = v.Make((1 + 16 * 4 + 9) * 4, SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); ClearDbg(); }
        for (int p = 0; p < 2; p++) tb[p].assign(T.size(), VK_NULL_HANDLE);
        own.resize(T.size());
        for (int id = 0; id < (int)T.size(); id++) {
            if (id == NET_X) { tb[0][id] = tb[1][id] = xin; continue; }
            if (id == NET_OUT) { tb[0][id] = raw[0]; tb[1][id] = raw[1]; continue; }
            own[id] = v.Make((VkDeviceSize)T[id].c * T[id].h * T[id].w * (f32 ? 4 : 2), SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            tb[0][id] = tb[1][id] = own[id].b;
            tensorBytes += own[id].size;
        }

        const uint32_t nb = debugOob ? 5 : 4;
        VkDescriptorSetLayoutBinding bd[5]{};
        for (uint32_t k = 0; k < nb; k++) { bd[k].binding = k; bd[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bd[k].descriptorCount = 1; bd[k].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = nb; dli.pBindings = bd;
        VKC(vkCreateDescriptorSetLayout(v.dev, &dli, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(NetParams)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        VKC(vkCreatePipelineLayout(v.dev, &pli, nullptr, &pl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)(10 * L.size())};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = (uint32_t)(2 * L.size()); dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VKC(vkCreateDescriptorPool(v.dev, &dpi, nullptr, &dp));

        // the manifest of build_spv.py must match this table (one source: nn_net.h)
        const std::string vn = std::string(f32 ? "f32" : "f16") + (debugOob ? "dbg" : "");
        std::vector<std::string> man;
        {
            std::ifstream f(spv / ("nn_manifest_" + vn + ".txt"));
            if (!f) Die("missing " + (spv / ("nn_manifest_" + vn + ".txt")).string() + " (run build_spv.py --nn)");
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
            Tile t = DefaultTile(Ld, to, true);   // the Vulkan tiles (PX 2 at 45 x 80 and 23 x 40, nn_net.h)
            char d[512];
            std::snprintf(d, sizeof d, "%zu %s -DCIN=%d -DC1=%d -DCOUT=%d -DSTRIDE=%d -DKS=%d -DACT=%d -DOUTF32=%d -DTW=%d -DTH=%d -DPX=%d -DK=%d -DCOUTG=%d%s%s",
                          i, Ld.name, Ld.cin, Ld.c1, Ld.cout, Ld.stride, Ld.ks, Ld.act, Ld.outf32, t.tw, t.th, t.px, t.k, t.coutg, f32 ? " -DTF32=1" : "",
                          debugOob ? " -DDEBUGOOB=1" : "");
            if (man[i] != d) Die("nn manifest differs from nn_net.h at layer " + std::to_string(i) + ":\n  " + man[i] + "\n  " + d + "\n(run build_spv.py --nn)");
            grid.push_back({(uint32_t)((to.w + t.tw - 1) / t.tw), (uint32_t)((to.h + t.th - 1) / t.th), (uint32_t)(Ld.cout / t.coutg)});
            char fn[64]; std::snprintf(fn, sizeof fn, "nn_%02zu_%s.spv", i, vn.c_str());
            std::ifstream in(spv / fn, std::ios::binary);
            if (!in) Die("missing " + (spv / fn).string());
            std::vector<char> code((std::istreambuf_iterator<char>(in)), {});
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = code.size(); smi.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VkShaderModule sm; VKC(vkCreateShaderModule(v.dev, &smi, nullptr, &sm));
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
            cpci.layout = pl;
            VkPipeline p; VKC(vkCreateComputePipelines(v.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
            vkDestroyShaderModule(v.dev, sm, nullptr);
            pipe.push_back(p);
            for (int par = 0; par < 2; par++) {
                VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl;
                VkDescriptorSet s; VKC(vkAllocateDescriptorSets(v.dev, &dai, &s));
                VkBuffer bs[5] = {tb[par][Ld.in], Ld.lo >= 0 ? tb[par][Ld.lo] : dummy.b, wts.b, tb[par][Ld.out], dbg.b};
                VkDescriptorBufferInfo bi[5]; VkWriteDescriptorSet wr[5];
                for (uint32_t k = 0; k < nb; k++) {
                    bi[k] = {bs[k], 0, VK_WHOLE_SIZE};
                    wr[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s, (uint32_t)k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k], nullptr};
                }
                vkUpdateDescriptorSets(v.dev, nb, wr, 0, nullptr);
                ds[par].push_back(s);
            }
        }
        std::printf("network: plain kernel, tensors %s, %zu dispatches, tensors %.1f MB (no reuse) + weights %.2f MB\n", f32 ? "fp32" : "fp16",
                    L.size(), tensorBytes / 1048576.0, weightBytes / 1048576.0);
    }

    void Record(int par) override {
        for (size_t i = 0; i < std::min(L.size(), gNnUpto); i++) {
            const LayerDef& Ld = L[i];
            const TensorDef &ti = T[Ld.in], &to = T[Ld.out];
            NetParams p{(uint32_t)ti.w, (uint32_t)ti.h, (uint32_t)to.w, (uint32_t)to.h, 0, 0, wofs[i], bofs[i], 0, 0, 0, 0};
            if (Ld.lo >= 0) {
                p.Wlo = T[Ld.lo].w; p.Hlo = T[Ld.lo].h;
                p.sx = (float)T[Ld.lo].w / ti.w; p.sy = (float)T[Ld.lo].h / ti.h;
            }
            vkCmdBindPipeline(v.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[i]);
            vkCmdBindDescriptorSets(v.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[par][i], 0, nullptr);
            vkCmdPushConstants(v.cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
            vkCmdDispatch(v.cb, grid[i][0], grid[i][1], grid[i][2]);
            v.Barrier();
        }
    }
};

// The 4-1 matrix-unit network (nn/nn_conv_cm.slang v3: VK_KHR_cooperative_matrix, fp16 tensors, fp32
// accumulators), 20 dispatches with the 1x1 head fused into up.3.convs.0, exactly as nn_run_vk.cpp --kernel cm: the same
// weights layout, defines and shader keys. The SPIR-V of a key: <spv dir>/cm/<key>.spv (build_spv.py --cm, 2027-01-01), else
// the one nn_run_vk / cm_sweep.py built (nn/_build/shaders_spv/<key>.spv), else it is compiled with slangc.
// Tiles: TunedTiles (2027-01-01: the default; before, only with --nn-tile-preset 5070), DefaultTileCM (the first ones of
// 4-1, --nn-tile-preset untuned: up to 46 KB of groupshared memory, more than many GPUs have), or --nn-tile
// name=tw,th,wm,coutg[,dbuf] per layer (cm_sweep.py's best.json "args" with --tile renamed). The dbg variants compile it
// with DEBUGOOB (every access checked, reports through binding 5).
struct TileCM { int tw, th, wm, coutg, dbuf = 1; };
using TileMap = std::map<std::string, std::vector<int>>;   // layer name -> tw, th, wm, coutg[, dbuf]
static TileCM DefaultTileCM(const LayerDef& L, const TensorDef& out) {   // nn_run_vk.cpp
    if (out.h == 360) return {64, 2, 4, L.cout, 1};
    if (out.h == 180) return {32, 4, 4, 16, 1};
    if (out.h == 90) return {32, 2, 4, 32, 1};
    if (out.h == 45) return {16, 4, 4, 32, 1};
    return {16, 2, 2, 32, 1};   // 23 x 40
}
// "name=tw,th,wm,coutg[,dbuf]" into the map
static void AddTile(TileMap& m, const std::string& s) {
    const auto eq = s.find('=');
    if (eq == std::string::npos) Die("--nn-tile name=tw,th,wm,coutg[,dbuf]");
    std::vector<int> t; std::stringstream ss(s.substr(eq + 1)); std::string x;
    while (std::getline(ss, x, ',')) t.push_back(std::atoi(x.c_str()));
    m[s.substr(0, eq)] = t;
}
// the tiles of the 4-1 sweep on the RTX 5070 (docs/openrr_p4/nn_cm_sweep_best.json), the production network's: the fastest
// there and at most 31 KB of groupshared memory
static TileMap TunedTiles() {
    TileMap m;
    for (const char* s : {"inc.convs.0=32,8,8,8,1", "down.0.0=16,4,4,16,1", "down.0.2.convs.0=32,4,4,16,0", "down.0.2.convs.1=32,4,4,16,0",
                          "down.1.0=16,4,4,32,0", "down.1.2.convs.0=16,8,8,16,1", "down.1.2.convs.1=16,8,8,16,1", "down.2.0=16,4,4,32,0",
                          "down.2.2.convs.0=32,4,4,16,0", "down.2.2.convs.1=32,4,4,16,0", "down.3.0=16,2,2,32,1", "down.3.2.convs.0=16,4,4,16,1",
                          "down.3.2.convs.1=16,4,4,16,1", "up.0.convs.0=16,8,4,16,1", "up.0.convs.1=32,4,4,16,0", "up.1.convs.0=16,8,4,32,1",
                          "up.1.convs.1=16,8,8,16,1", "up.2.convs.0=16,8,4,16,1", "up.2.convs.1=32,4,4,16,0", "up.3.convs.0=32,4,4,16,0"})
        AddTile(m, s);
    return m;
}
struct CmParams { uint32_t Win, Hin, Wout, Hout, Wlo, Hlo, wofs, bofs; float sx, sy; uint32_t hwofs, hbofs; };
static_assert(sizeof(CmParams) == 48, "the cm kernel's push constants");

struct CmNet : NetBase {
    struct Launch { int layer, head = -1; std::string key; };
    Vk& v;
    std::vector<TensorDef> T = NetTensors();
    std::vector<LayerDef> L = NetLayers();
    std::vector<Launch> P;
    std::vector<VBuf> own;
    std::vector<VkBuffer> tb[2];   // per frame parity (raw and, with --nn-alias, the first tensors alternate)
    VBuf wts, bias, dummy, dbg;
    std::vector<uint32_t> wofs, bofs;
    std::vector<VkPipeline> pipe;
    std::vector<VkDescriptorSet> ds[2];
    std::vector<std::array<uint32_t, 3>> grid;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    bool debugOob;
    bool k16 = false;    // the device's only fp16 shape is 16x16x16: every layer KC 16 / NN 16, zero padded (nn_conv_cm.slang CINP CG HN)
    bool sg32 = false;   // the device's default subgroup size is not 32: require 32 (subgroup size control, full subgroups)
    std::string tileText;   // which tiles: tuned, untuned, how many with --nn-tile
    size_t tensorBytes = 0, weightBytes = 0, aliasPeak = 0, scratchPeak = 0;
    bool aliased = false;
    size_t OwnTensorBytes() const override { return tensorBytes; }
    double WeightsMB() const override { return weightBytes / 1048576.0; }

    static int Up(int x, int m) { return (x + m - 1) / m * m; }
    static int KcOf(const LayerDef& Ld, bool k16) { return (k16 || (Ld.cin % 16 == 0 && Ld.c1 % 16 == 0)) ? 16 : 8; }
    static int NnOf(const LayerDef& Ld, int coutg, bool k16) { return (k16 || (KcOf(Ld, k16) == 16 && coutg % 16 == 0)) ? 16 : 8; }
    int Out(const Launch& l) const { return l.head >= 0 ? L[l.head].out : L[l.layer].out; }
    static TileCM TileOf(const LayerDef& Ld, const TensorDef& to, const TileMap& tiles) {
        auto it = tiles.find(Ld.name);
        if (it == tiles.end()) return DefaultTileCM(Ld, to);
        const auto& a = it->second;
        if (a.size() < 4) Die(std::string("--nn-tile ") + Ld.name + ": tw,th,wm,coutg[,dbuf]");
        return {a[0], a[1], a[2], a[3], a.size() > 4 ? a[4] : 1};
    }
    // why layer Ld cannot use tile t ("": it can), as misfit() of nn_run_vk.cpp: the tile's shape, then the kernel's groupshared
    // memory (nn_conv_cm.slang SMEM_U4) against the device's. k16: the matrix columns cg = coutg rounded up to 16 (the extra
    // ones are zero); head: with the 1x1 head fused in
    static std::string Misfit(const LayerDef& Ld, const TileCM& t, bool k16, bool head, uint32_t maxSmem) {
        const int kc = KcOf(Ld, k16), nn = NnOf(Ld, t.coutg, k16), cg = Up(t.coutg, nn), hn = (head && k16) ? 16 : 8;
        if (t.tw < 16 || t.tw % 16 || t.th < 1 || t.wm < 1 || ((t.tw / 16) * t.th) % t.wm || t.coutg < 8 || t.coutg % 8 || Ld.cout % t.coutg ||
            (!k16 && t.coutg % nn) || (head && t.coutg != 16) || t.dbuf < 0 || t.dbuf > 1 || 32 * t.wm > 1024)
            return std::string("cm tile does not fit ") + Ld.name + " (shape)";
        const int iw = (t.tw - 1) * Ld.stride + Ld.ks, ih = (t.th - 1) * Ld.stride + Ld.ks, mw = (t.tw / 16) * t.th / t.wm;
        const long long mainU4 = (1LL + t.dbuf) * ((long long)iw * ih * (kc / 8) + (long long)Ld.ks * Ld.ks * kc * (cg / 8));
        const long long warpU4 = (long long)mw * 16 * cg / 4 + (head ? (long long)mw * 16 * 2 + (long long)mw * 16 * hn / 4 : 0);
        const long long epiU4 = t.wm * warpU4 + (head ? 16LL * hn / 8 : 0);
        const long long need = 16 * std::max(mainU4, epiU4);
        if (need > (long long)maxSmem)
            return std::string("cm tile does not fit ") + Ld.name + ": it needs " + std::to_string(need) + " bytes of groupshared memory, the device has " + std::to_string(maxSmem);
        return "";
    }
    // the first layer whose tile does not fit the device ("": all fit), before anything is created
    static std::string Misfit(const TileMap& tiles, bool k16, uint32_t maxSmem) {
        const auto T = NetTensors();
        for (const LayerDef& Ld : NetLayers()) {
            if (std::string(Ld.name) == "head") continue;   // fused into up.3.convs.0
            const std::string why = Misfit(Ld, TileOf(Ld, T[Ld.out], tiles), k16, std::string(Ld.name) == "up.3.convs.0", maxSmem);
            if (!why.empty()) return why;
        }
        return "";
    }
    std::string Desc() const override {
        return std::string("cm fp16 (matrix units, head fused, ") + (k16 ? "16x16x16 only, " : "") + (sg32 ? "subgroup 32 required, " : "") +
               tileText + (aliased ? ", tensors in xin" : "") + (debugOob ? ", DEBUGOOB" : "") + ")";
    }

    // the SPIR-V of a key: built ahead of time (<spv dir>/cm/<key>.spv: build_spv.py --cm, the release kit), else the cache of
    // nn_run_vk.cpp (valid when newer than the source), else slangc as nn_common.h Slangc
    static fs::path Spv(const std::string& key, const std::string& defs, const fs::path& spvDir) {
        const fs::path shipped = spvDir / "cm" / (key + ".spv");
        if (fs::exists(shipped)) return shipped;
#ifdef OPENRR_KIT
        (void)defs;
        Die("missing " + shipped.string() + " (the cm network's SPIR-V for this device is not in the kit)");
        return shipped;
#else
        const fs::path nn = fs::u8path(__FILE__).parent_path().parent_path() / "nn";   // (UTF-8: /utf-8)
        const fs::path src = nn / "nn_conv_cm.slang", cache = nn / "_build" / "shaders_spv", out = cache / (key + ".spv");
        if (!fs::exists(src)) Die("missing " + shipped.string() + " (build_spv.py --cm builds it)");
        if (fs::exists(out) && fs::last_write_time(out) > fs::last_write_time(src)) return out;
        fs::create_directories(cache);
        // slangc: %SLANGC%, else the copy next to this tree (tools/slang-2026.23.1), else slangc on PATH
#ifdef _WIN32
        const fs::path slangcLocal = nn.parent_path().parent_path() / "tools" / "slang-2026.23.1" / "bin" / "slangc.exe";
#else
        const fs::path slangcLocal = nn.parent_path().parent_path() / "tools" / "slang-2026.23.1" / "bin" / "slangc";
#endif
        const char* slangcEnv = std::getenv("SLANGC");
        const fs::path slangc = slangcEnv && *slangcEnv ? fs::path(slangcEnv) : fs::exists(slangcLocal) ? slangcLocal : fs::path("slangc");
        const fs::path log = cache / ("slangc_" + key + ".log");
        std::vector<fs::path> a = {src, "-target", "spirv", "-profile", "spirv_1_6", "-entry", "main", "-O3"};
        { std::istringstream ss(defs); std::string d; while (ss >> d) a.push_back(d); }
        a.push_back("-o"); a.push_back(out);
        const int rc = RunTool(slangc, a, log);
        if (rc != 0 || !fs::exists(out))
            Die("no SPIR-V of the cm kernel " + key + ": " + (rc == -1 ? "could not start " + slangc.string() + " (set SLANGC)" : "slangc failed, see " + log.string()) +
                "; build_spv.py --cm builds these kernels ahead of time");
        fs::remove(log);
        return out;
#endif
    }

    // xinMem (--nn-alias): the tensors not alive at the first layer live in the memory of the passes' xin buffer, which is
    // dead once the first layer has read it (first fit by lifetime; Phase 4 completion criterion 3, VRAM); those alive at the
    // first layer live in scratch[p], the rest of the previous state region of parity p after raw (4-3 VRAM)
    CmNet(Vk& vk, VkBuffer xin, const VkBuffer raw[2], const fs::path& ref, const TileMap& tiles, const std::string& tilesAre, bool dbgOob,
          uint32_t maxSmem, const fs::path& spvDir, bool k16_, bool sg32_, const VBuf* xinMem = nullptr, const VBuf* scratch = nullptr)
        : v(vk), debugOob(dbgOob), k16(k16_), sg32(sg32_), tileText(tilesAre) {
        const VkBufferUsageFlags SB = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        // weights fp16 [chunk][tap][KC][COUT] (B[k][n] = w[n][chunk * KC + k][tap]), each layer 16-byte aligned; biases fp32.
        // k16: the input channels padded to a multiple of 16 (chunks of CINP / 16) with zero weights
        const NetWeights nw(ref);
        weightsFnv = nw.fnv;
        std::vector<uint16_t> w16; std::vector<float> b32;
        for (const LayerDef& Ld : L) {
            const int kc = KcOf(Ld, k16), taps = Ld.ks * Ld.ks, cinp = Up(Ld.cin, kc);
            if (Ld.c1 % kc) Die(std::string("cm: ") + Ld.name + ": the upsampled channels are not a multiple of the chunk");
            const float* W = nw.W(Ld);
            while (w16.size() % 8) w16.push_back(0);
            wofs.push_back((uint32_t)w16.size());
            for (int ch = 0; ch < cinp / kc; ch++)
                for (int tp = 0; tp < taps; tp++)
                    for (int k = 0; k < kc; k++)
                        for (int co = 0; co < Ld.cout; co++)
                            w16.push_back(ch * kc + k < Ld.cin ? F2H(W[((size_t)co * Ld.cin + ch * kc + k) * taps + tp]) : (uint16_t)0);
            bofs.push_back((uint32_t)b32.size());
            const float* B = nw.B(Ld);
            for (int co = 0; co < Ld.cout; co++) b32.push_back(B[co]);
        }
        while (w16.size() % 8) w16.push_back(0);   // the shader reads the weights as uint4
        wts = v.Make(w16.size() * 2, SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); v.Upload(wts, w16.data(), w16.size() * 2);
        bias = v.Make(b32.size() * 4, SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); v.Upload(bias, b32.data(), b32.size() * 4);
        weightBytes = w16.size() * 2 + b32.size() * 4;
        dummy = v.Make(256, SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        dbg = v.Make((1 + 16 * 4 + 9) * 4, SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        ClearDbg();

        // launches: the head (1x1) fused into up.3.convs.0
        for (int i = 0; i < (int)L.size(); i++) {
            if (std::string(L[i].name) == "head") continue;
            Launch l; l.layer = i;
            if (std::string(L[i].name) == "up.3.convs.0") {
                l.head = i + 1;
                if (l.head >= (int)L.size() || std::string(L[l.head].name) != "head") Die("the head must follow up.3.convs.0 in nn_net.h");
            }
            P.push_back(l);
        }
        // tensors: x_in and the output are the passes' buffers; the others only if a launch reads or writes them
        for (int p = 0; p < 2; p++) tb[p].assign(T.size(), VK_NULL_HANDLE);
        own.resize(T.size());
        if (xinMem && !scratch) Die("--nn-alias: no scratch for the first tensors");
        std::vector<bool> used(T.size(), false);
        std::vector<int> first(T.size(), 1 << 30), last(T.size(), -1);
        for (int s = 0; s < (int)P.size(); s++) {
            const Launch& l = P[s];
            for (int id : {L[l.layer].in, L[l.layer].lo, Out(l)})
                if (id >= 0) { used[id] = true; first[id] = std::min(first[id], s); last[id] = std::max(last[id], s); }
        }
        std::vector<std::array<VkDeviceSize, 3>> placed;   // offset, end, last launch, of the tensors in xin's memory
        VkDeviceSize scr[2] = {0, 0};                      // bytes used in scratch[p]
        auto unbound = [&](VkDeviceSize bytes, VkMemoryRequirements& mr) {
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = bytes; bi.usage = SB; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VkBuffer buf; VKC(vkCreateBuffer(v.dev, &bi, nullptr, &buf));
            vkGetBufferMemoryRequirements(v.dev, buf, &mr);
            return buf;
        };
        for (int id = 0; id < (int)T.size(); id++) {
            if (id == NET_X) { tb[0][id] = tb[1][id] = xin; continue; }
            if (id == NET_OUT) { tb[0][id] = raw[0]; tb[1][id] = raw[1]; continue; }
            if (!used[id]) continue;
            const VkDeviceSize bytes = (VkDeviceSize)T[id].c * T[id].h * T[id].w * (T[id].f32 ? 4 : 2);
            if (!xinMem) {
                own[id] = v.Make(bytes, SB, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                tb[0][id] = tb[1][id] = own[id].b;
                tensorBytes += own[id].size;
                continue;
            }
            if (first[id] == 0) {   // alive while the first layer reads xin: in the previous state region of each parity
                for (int p = 0; p < 2; p++) {
                    VkMemoryRequirements mr; VkBuffer buf = unbound(bytes, mr);
                    const VkDeviceSize at = (scratch[p].off + scr[p] + mr.alignment - 1) / mr.alignment * mr.alignment;
                    if (at + mr.size > scratch[p].off + scratch[p].size) Die(std::string("--nn-alias: ") + T[id].name + " does not fit in the state region's scratch");
                    VKC(vkBindBufferMemory(v.dev, buf, scratch[p].m, at));
                    scr[p] = at + mr.size - scratch[p].off;
                    tb[p][id] = buf;
                }
                scratchPeak = std::max(scr[0], scr[1]);
                continue;
            }
            // tensors come in launch order (nn_net.h), so first fit among the placed ones still alive at first[id]
            VkMemoryRequirements mr; VkBuffer buf = unbound(bytes, mr);
            if (xinMem->off % mr.alignment) Die("--nn-alias: xin's offset in the arena is not aligned for the network's tensors");
            std::vector<std::array<VkDeviceSize, 3>> alive;
            for (auto& p : placed) if ((int)p[2] >= first[id]) alive.push_back(p);
            std::sort(alive.begin(), alive.end());
            VkDeviceSize off = 0;
            for (auto& p : alive) { if (off + mr.size <= p[0]) break; off = std::max(off, (p[1] + mr.alignment - 1) / mr.alignment * mr.alignment); }
            if (off + mr.size > xinMem->size) Die(std::string("--nn-alias: ") + T[id].name + " does not fit in the xin buffer");
            VKC(vkBindBufferMemory(v.dev, buf, xinMem->m, xinMem->off + off));
            placed.push_back({off, off + mr.size, (VkDeviceSize)last[id]});
            tb[0][id] = tb[1][id] = buf;
            aliasPeak = std::max(aliasPeak, (size_t)(off + mr.size));
        }
        aliased = xinMem != nullptr;

        // descriptor sets: 0 input / skip, 1 upsample source, 2 weights, 3 output, 4 biases, 5 DEBUGOOB reports
        VkDescriptorSetLayoutBinding bd[6]{};
        for (uint32_t k = 0; k < 6; k++) { bd[k].binding = k; bd[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bd[k].descriptorCount = 1; bd[k].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = 6; dli.pBindings = bd;
        VKC(vkCreateDescriptorSetLayout(v.dev, &dli, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CmParams)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        VKC(vkCreatePipelineLayout(v.dev, &pli, nullptr, &pl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)(12 * P.size())};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = (uint32_t)(2 * P.size()); dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VKC(vkCreateDescriptorPool(v.dev, &dpi, nullptr, &dp));

        std::map<std::string, bool> tileUsed;
        for (auto& [k, t] : tiles) tileUsed[k] = false;
        for (Launch& l : P) {
            const LayerDef& Ld = L[l.layer];
            const TensorDef& to = T[Ld.out];
            const int kc = KcOf(Ld, k16);
            const TileCM t = TileOf(Ld, to, tiles);
            if (tiles.count(Ld.name)) tileUsed[Ld.name] = true;
            const std::string why = Misfit(Ld, t, k16, l.head >= 0, maxSmem);
            if (!why.empty()) Die(why);
            const int nn = NnOf(Ld, t.coutg, k16), cg = Up(t.coutg, nn), cinp = Up(Ld.cin, kc), hn = (l.head >= 0 && k16) ? 16 : 8;
            char d[512];
            std::snprintf(d, sizeof d, "-DCIN=%d -DC1=%d -DCOUT=%d -DSTRIDE=%d -DKS=%d -DACT=%d -DOUTF32=%d", Ld.cin, Ld.c1, Ld.cout, Ld.stride, Ld.ks,
                          Ld.act, Ld.outf32);
            std::string defs = d;
            std::snprintf(d, sizeof d, " -DTW=%d -DTH=%d -DWM=%d -DCOUTG=%d -DKC=%d -DNN=%d -DFUSEHEAD=%d -DDEBUGOOB=%d -DCHUNKLOOP=%d -DDBUF=%d", t.tw,
                          t.th, t.wm, t.coutg, kc, nn, l.head >= 0 ? 1 : 0, debugOob ? 1 : 0, 1, t.dbuf);
            defs += d;
            // the padding defines only where they differ from the defaults, so that the other keys (and their SPIR-V) stay as they were
            std::string pad;
            if (cinp != Ld.cin) { std::snprintf(d, sizeof d, " -DCINP=%d", cinp); defs += d; std::snprintf(d, sizeof d, "_p%d", cinp); pad += d; }
            if (cg != t.coutg) { std::snprintf(d, sizeof d, " -DCG=%d", cg); defs += d; std::snprintf(d, sizeof d, "_cg%d", cg); pad += d; }
            if (hn != 8) { std::snprintf(d, sizeof d, " -DHN=%d", hn); defs += d; std::snprintf(d, sizeof d, "_hn%d", hn); pad += d; }
            std::snprintf(d, sizeof d, "cm3_c%d_l%d_o%d_s%d_k%d_a%d_f%d_tw%d_th%d_wm%d_g%d_kc%d_nn%d_h%d_db%d%s%s", Ld.cin, Ld.c1, Ld.cout, Ld.stride, Ld.ks,
                          Ld.act, Ld.outf32, t.tw, t.th, t.wm, t.coutg, kc, nn, l.head >= 0 ? 1 : 0, t.dbuf, pad.c_str(), debugOob ? "_dbg_cl" : "_cl");
            l.key = d;
            grid.push_back({(uint32_t)((to.w + t.tw - 1) / t.tw), (uint32_t)((to.h + t.th - 1) / t.th), (uint32_t)(Ld.cout / t.coutg)});

            fs::path f = Spv(l.key, defs, spvDir);
            std::ifstream in(f, std::ios::binary);
            std::vector<char> code((std::istreambuf_iterator<char>(in)), {});
            if (code.empty() || code.size() % 4) Die("bad SPIR-V " + f.string());
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = code.size(); smi.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VkShaderModule sm; VKC(vkCreateShaderModule(v.dev, &smi, nullptr, &sm));
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
            // sg32: the kernel's subgroups are 32 lanes (its cooperative matrices are per subgroup, its loops step by 32)
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
            rss.requiredSubgroupSize = 32;
            if (sg32) { cpci.stage.pNext = &rss; cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT; }
            cpci.layout = pl;
            VkPipeline p; VKC(vkCreateComputePipelines(v.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
            vkDestroyShaderModule(v.dev, sm, nullptr);
            pipe.push_back(p);
            for (int par = 0; par < 2; par++) {
                VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl;
                VkDescriptorSet s; VKC(vkAllocateDescriptorSets(v.dev, &dai, &s));
                VkBuffer bs[6] = {tb[par][Ld.in], Ld.lo >= 0 ? tb[par][Ld.lo] : dummy.b, wts.b, tb[par][Out(l)], bias.b, dbg.b};
                VkDescriptorBufferInfo bi[6]; VkWriteDescriptorSet wr[6];
                for (int k = 0; k < 6; k++) {
                    if (bs[k] == VK_NULL_HANDLE) Die(std::string("no buffer for binding ") + std::to_string(k) + " of " + Ld.name);
                    bi[k] = {bs[k], 0, VK_WHOLE_SIZE};
                    wr[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s, (uint32_t)k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k], nullptr};
                }
                vkUpdateDescriptorSets(v.dev, 6, wr, 0, nullptr);
                ds[par].push_back(s);
            }
        }
        for (auto& [k, u] : tileUsed) if (!u) Die("--nn-tile names no layer of the network: " + k);
        std::printf("network: %s, %zu dispatches, tensors %.1f MB of its own%s + weights %.2f MB\n", Desc().c_str(), P.size(),
                    tensorBytes / 1048576.0, aliased ? (" (the first in the previous state region, " + std::to_string(scratchPeak) + " bytes; the rest in xin's memory, up to " +
                                                       std::to_string(aliasPeak) + " bytes)").c_str() : " (no reuse)",
                    weightBytes / 1048576.0);
        for (const Launch& l : P) std::printf("  %-20s %s\n", L[l.layer].name, l.key.c_str());
    }

    void ClearDbg() { std::vector<uint32_t> z(1 + 16 * 4 + 9, 0); v.Upload(dbg, z.data(), z.size() * 4); }
    long long TakeDbg(const char* what) override {
        if (!debugOob) return 0;
        auto b = v.Download(dbg);
        const uint32_t* d = reinterpret_cast<const uint32_t*>(b.data());
        if (!d[0]) return 0;
        static const char* kinds[] = {"?", "inLo", "inA", "weights", "head weights", "bias", "output", "groupshared read", "groupshared write"};
        std::printf("  !! DEBUGOOB (network, %s): %u out-of-range accesses (skipped); per kind:", what, d[0]);
        for (int k = 1; k <= 8; k++) if (d[65 + k]) std::printf(" %s %u", kinds[k], d[65 + k]);
        std::printf("\n");
        for (uint32_t k = 0; k < std::min<uint32_t>(d[0], 8); k++) {
            const uint32_t* e = d + 1 + k * 4;
            std::printf("     %s index %u limit %u\n", kinds[std::min<uint32_t>(e[0], 8)], e[1], e[2]);
        }
        oobTotal += d[0];
        ClearDbg();
        return d[0];
    }

    void Record(int par) override {
        for (size_t i = 0; i < std::min(P.size(), gNnUpto); i++) {
            const Launch& l = P[i];
            const LayerDef& Ld = L[l.layer];
            const TensorDef &ti = T[Ld.in], &to = T[Ld.out];
            CmParams p{(uint32_t)ti.w, (uint32_t)ti.h, (uint32_t)to.w, (uint32_t)to.h, 0, 0, wofs[l.layer], bofs[l.layer], 0, 0, 0, 0};
            if (Ld.lo >= 0) {
                p.Wlo = T[Ld.lo].w; p.Hlo = T[Ld.lo].h;
                p.sx = (float)T[Ld.lo].w / ti.w; p.sy = (float)T[Ld.lo].h / ti.h;
            }
            if (l.head >= 0) { p.hwofs = wofs[l.head]; p.hbofs = bofs[l.head]; }
            vkCmdBindPipeline(v.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[i]);
            vkCmdBindDescriptorSets(v.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[par][i], 0, nullptr);
            vkCmdPushConstants(v.cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
            vkCmdDispatch(v.cb, grid[i][0], grid[i][1], grid[i][2]);
            v.Barrier();
        }
    }
};

static int Run(int argc, char** argv) {
    std::string device = "llvmpipe", variant = "x32", jsonOut, sceneOnly, framesArg = "1,2,3,16,17,64";
    fs::path dumpO, dumpStab;
    bool stab = false;
#ifdef OPENRR_KIT
    const fs::path exeDir = [] { wchar_t p[MAX_PATH]; GetModuleFileNameW(nullptr, p, MAX_PATH); return fs::path(p).parent_path(); }();
    fs::path ref = exeDir / "ref", spv = exeDir / "spv";
#else
#ifdef _WIN32
    fs::path ref = "ref";
#else
    fs::path ref = "ref";
#endif
    fs::path spv = fs::u8path(__FILE__).parent_path() / "_build" / "spv";   // (UTF-8: /utf-8)
#endif
    bool check = false, allowGpu = false, validation = false, loop = false, splitP2 = false, nnAlias = false, plainGpu = false, probe = false;
    bool forceSg32 = false;
    int timeSets = 0, timePer = 25, timeFrame = 2, loopFrames = 64, resetTest = 0;
    std::string timeScene, netArg, cmShapes = "auto";   // timeScene "": pass_host.h DriveCfg
    TileMap nnTiles = TunedTiles();
    std::string tileText = "tuned tiles";   // for the network's description
    int tilesByHand = 0;
    bool tilesGiven = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&] { return ArgValue(argc, argv, i); };
        if (a == "--check") check = true;
        else if (a == "--loop") loop = true;
        else if (a == "--net") netArg = val();
        else if (a == "--cm-shapes") cmShapes = val();   // auto | mixed (16x16x16, 16x8x16, 16x8x8) | k16 (16x16x16 only)
        else if (a == "--plain-gpu") plainGpu = true;         // no longer needed (the plain network runs on Vulkan GPUs since 2026-12-16)
        else if (a == "--probe") probe = true;   // print what the device offers and what auto would choose; run nothing
        else if (a == "--nn-upto") gNnUpto = (size_t)std::atoi(val());
        else if (a == "--cm-require-sg32") forceSg32 = true;   // test: require 32 through subgroup size control even where it is the default
        else if (a == "--nn-tile-preset") {   // 5070: TunedTiles, the default since 2027-01-01; untuned: DefaultTileCM
            std::string p = val();
            if (p == "5070") nnTiles = TunedTiles();
            else if (p == "untuned") nnTiles.clear();
            else Die("--nn-tile-preset 5070|untuned");
            tileText = p == "untuned" ? "untuned tiles" : "tuned tiles";
            tilesByHand = 0; tilesGiven = true;
        }
        else if (a == "--nn-tile") { AddTile(nnTiles, val()); tilesByHand++; tilesGiven = true; }
        else if (a == "--loop-frames") loopFrames = std::atoi(val());
        else if (a == "--reset-test") resetTest = std::atoi(val());   // 2027-01-01: flags 32 against a fresh start (pass_host.h)
        else if (a == "--ref") ref = val();
        else if (a == "--scene") sceneOnly = val();
        else if (a == "--frames") framesArg = val();
        else if (a == "--spv") spv = val();
        else if (a == "--variant") variant = val();
        else if (a == "--device") device = val();
        else if (a == "--allow-gpu") allowGpu = true;
        else if (a == "--validation") validation = true;
        else if (a == "--time") timeSets = std::atoi(val());
        else if (a == "--time-per") timePer = std::atoi(val());
        else if (a == "--time-split-p2") splitP2 = true;
        else if (a == "--nn-alias") nnAlias = true;
        else if (a == "--time-scene") timeScene = val();
        else if (a == "--time-frame") timeFrame = std::atoi(val());
        else if (a == "--json") jsonOut = val();
        else if (a == "--dump-o") dumpO = val();   // 4-6 M4: every loop frame's O and s (pass_host.h DriveCfg::dumpO)
        else if (a == "--stab") stab = true;           // 2026-12-10: the display stabilizer p8_stab (DriveCfg::stab)
        else if (a == "--dump-stab") dumpStab = val();   // its per-frame inputs and output for adaptive_spp stabcheck
        else Die("unknown argument " + a);
    }
    if (tilesByHand) tileText += ", " + std::to_string(tilesByHand) + " with --nn-tile";
    std::printf("RAVEN RR %s, Vulkan runner\n", RAVEN_RR_RELEASE);
    if (!check && !loop && timeSets <= 0 && !probe && resetTest <= 0)
        Die(std::string("usage: pass_run [--probe] [--check [--frames 1,2]] [--loop [--loop-frames 64]] [--reset-test 10] "
            "[--time SETS [--time-per 25] [--time-scene id] [--time-frame 2] [--time-split-p2]] [--ref dir] [--scene id] "
            "[--spv dir] [--variant auto|x32|prod|dbg|dbg16|p32|sall] [--net auto|plain|cm [--cm-shapes auto|mixed|k16] [--cm-require-sg32] "
            "[--nn-tile name=tw,th,wm,coutg[,dbuf] | --nn-tile-preset 5070|untuned]... [--nn-alias] [--nn-upto N]] [--stab [--dump-stab dir]] "
            "[--device auto|llvmpipe|5070] [--allow-gpu] [--validation] [--json out.json] [--dump-o dir]") + RC_HELP);
    if (!netArg.empty() && netArg != "plain" && netArg != "cm" && netArg != "auto") Die("--net auto|plain|cm");
    if (cmShapes != "auto" && cmShapes != "mixed" && cmShapes != "k16") Die("--cm-shapes auto|mixed|k16");
    bool cmNet = netArg == "cm";   // --net auto: decided by what the device offers (below)
    if (cmNet && (variant == "x32" || variant == "dbg")) Die("the cm network has fp16 tensors: use --variant prod or dbg16");
    if (tilesGiven && netArg == "plain") Die("--nn-tile is for --net cm");
    std::vector<int> frames;
    { std::stringstream ss(framesArg); std::string x; while (std::getline(ss, x, ',')) frames.push_back(std::atoi(x.c_str())); }

    // ---------------------------------------------------------------- device (the CPU implementation unless --allow-gpu)
    Vk v;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "pass_run"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    // the Khronos validation layer (Vulkan SDK) when asked; its messages are counted and the first ones printed
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const char* dbgExt = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    bool haveLayer = false;
    {
        uint32_t nl = 0; vkEnumerateInstanceLayerProperties(&nl, nullptr);
        std::vector<VkLayerProperties> ls(nl); vkEnumerateInstanceLayerProperties(&nl, ls.data());
        for (auto& l : ls) if (std::strcmp(l.layerName, layer) == 0) haveLayer = true;
    }
    static long long valErrors = 0, valWarnings = 0;
    if (validation) {
        if (!haveLayer) {
            std::printf("validation layer: not installed here\n");
        } else {
            ici.enabledLayerCount = 1; ici.ppEnabledLayerNames = &layer;
            ici.enabledExtensionCount = 1; ici.ppEnabledExtensionNames = &dbgExt;
        }
    }
    VKC(vkCreateInstance(&ici, nullptr, &v.inst));
    if (validation && haveLayer) {
        auto mk = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(v.inst, "vkCreateDebugUtilsMessengerEXT");
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        mi.pfnUserCallback = [](VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT,
                                const VkDebugUtilsMessengerCallbackDataEXT* d, void*) -> VkBool32 {
            long long& n = (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? valErrors : valWarnings;
            if (++n <= 5) std::printf("  [validation %s] %s\n", (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "error" : "warning", d->pMessage);
            return VK_FALSE;
        };
        VkDebugUtilsMessengerEXT messenger;
        if (!mk || mk(v.inst, &mi, nullptr, &messenger) != VK_SUCCESS) Die("cannot create the validation messenger");
        std::printf("validation layer: on\n");
    }
    uint32_t npd = 0; VKC(vkEnumeratePhysicalDevices(v.inst, &npd, nullptr));
    std::vector<VkPhysicalDevice> pds(npd); VKC(vkEnumeratePhysicalDevices(v.inst, &npd, pds.data()));
    // "llvmpipe" (lavapipe) by substring; a GPU as "RTX <name>", where "5070" must not match "5070 Ti" (nn_run_vk.cpp)
    auto matches = [&](const std::string& nm) {
        if (device == "llvmpipe" || device == "lavapipe") return nm.find("llvmpipe") != std::string::npos;
        size_t pos = nm.find("RTX " + device);
        if (pos == std::string::npos) return nm == device;
        std::string rest = nm.substr(pos + 4 + device.size());
        return !(rest.size() > 1 && rest[0] == ' ' && std::isalpha((unsigned char)rest[1]));
    };
    // --device auto (release kit): the first discrete GPU, else an integrated one, else any other GPU, else the CPU implementation
    auto rank = [](VkPhysicalDeviceType t) {
        return t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 4 : t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3 : t == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 2
               : t == VK_PHYSICAL_DEVICE_TYPE_CPU ? 1 : 0;
    };
    VkPhysicalDeviceProperties pp{};
    int bestRank = 0;
    for (auto pd : pds) {
        vkGetPhysicalDeviceProperties(pd, &pp);
        std::string nm = pp.deviceName;
        std::printf("Vulkan device: %s (type %d, API %u.%u, driver 0x%x, vendor 0x%04x)\n", nm.c_str(), (int)pp.deviceType, VK_API_VERSION_MAJOR(pp.apiVersion),
                    VK_API_VERSION_MINOR(pp.apiVersion), pp.driverVersion, pp.vendorID);
        if (device == "auto") {
            if (rank(pp.deviceType) > bestRank) { bestRank = rank(pp.deviceType); v.pd = pd; v.name = nm; }
        } else if (!v.pd && matches(nm)) { v.pd = pd; v.name = nm; }
    }
    if (!v.pd) Die("no Vulkan device matching " + device);
    vkGetPhysicalDeviceProperties(v.pd, &pp);
    if (pp.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && !allowGpu && !probe)
        Die("refusing a GPU (" + v.name + ") without --allow-gpu: new kernels run on the CPU implementation first");
    if (pp.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && variant.rfind("dbg", 0) == 0 && !(validation && haveLayer))
        Die("the dbg variants on a GPU go with the validation layer (--validation)");
    v.tsNs = pp.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(v.pd, &v.mp);
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(v.pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf); vkGetPhysicalDeviceQueueFamilyProperties(v.pd, &nqf, qfs.data());
    v.qf = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (timeSets <= 0 || qfs[i].timestampValidBits)) { v.qf = i; break; }
    if (v.qf == UINT32_MAX) Die(timeSets > 0 ? "no compute queue with timestamps" : "no compute queue");
    if (qfs[v.qf].timestampValidBits && qfs[v.qf].timestampValidBits < 64) v.tsMask = (1ull << qfs[v.qf].timestampValidBits) - 1;
    // ---------------------------------------------------------------- what the device offers (release preparation, 2026-12-16)
    // Every capability the chosen versions use is queried here; --net auto / --variant auto take the fastest version the
    // device runs as it is (no hand fixes), and one line says what was chosen and why.
    //   cm (matrix units): VK_KHR_cooperative_matrix with fp16 A/B, fp32 C/R at subgroup scope in compute, either the
    //     shapes 16x16x16 + 16x8x16 + 16x8x8 ("mixed", the RTX 5070's kernels) or 16x16x16 alone ("k16", zero padded);
    //     the Vulkan memory model (device scope), int16, fp16; and subgroups of 32 (the default, or required through
    //     subgroup size control with full subgroups)
    //   plain: fp16 variants need 16-bit storage + shaderFloat16, and the fp16 network int16 as well (nn_conv.slang packs
    //     halves through uint16); otherwise everything fp32 (x32)
    // VK_EXT_robustness2 next to the core robust buffer access on GPUs when the device has it.
    const bool gpuDev = pp.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    const bool api13 = pp.apiVersion >= VK_API_VERSION_1_3;
    f2.pNext = &f11; f11.pNext = &f12;
    void** tail = &f12.pNext;
    if (api13) { *tail = &f13; tail = &f13.pNext; }
    bool haveCm = false, haveRb2 = false;
    {
        uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(v.pd, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> es(ne); vkEnumerateDeviceExtensionProperties(v.pd, nullptr, &ne, es.data());
        for (auto& e : es) {
            if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) haveCm = true;
            if (std::strcmp(e.extensionName, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) == 0) haveRb2 = true;
        }
    }
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceRobustness2FeaturesEXT rb2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    if (haveCm) { *tail = &cmf; tail = &cmf.pNext; }
    if (haveRb2) { *tail = &rb2; tail = &rb2.pNext; }
    vkGetPhysicalDeviceFeatures2(v.pd, &f2);
    // properties: subgroups, subgroup size control (1.3), the cooperative-matrix stages and shapes
    VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
    {
        VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        pp2.pNext = &sgp;
        void** pt = &sgp.pNext;
        if (api13) { *pt = &p13; pt = &p13.pNext; }
        if (haveCm) { *pt = &cmp; pt = &cmp.pNext; }
        vkGetPhysicalDeviceProperties2(v.pd, &pp2);
    }
    bool shape16 = false, shape168 = false, shape1688 = false;
    if (haveCm) {
        auto getCm = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(v.inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t nc = 0;
        if (getCm && getCm(v.pd, &nc, nullptr) == VK_SUCCESS && nc) {
            std::vector<VkCooperativeMatrixPropertiesKHR> cp(nc, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
            getCm(v.pd, &nc, cp.data());
            for (const auto& c : cp) {
                if (c.AType != VK_COMPONENT_TYPE_FLOAT16_KHR || c.BType != VK_COMPONENT_TYPE_FLOAT16_KHR || c.CType != VK_COMPONENT_TYPE_FLOAT32_KHR ||
                    c.ResultType != VK_COMPONENT_TYPE_FLOAT32_KHR || c.scope != VK_SCOPE_SUBGROUP_KHR || c.saturatingAccumulation)
                    continue;
                if (c.MSize == 16 && c.NSize == 16 && c.KSize == 16) shape16 = true;
                if (c.MSize == 16 && c.NSize == 8 && c.KSize == 16) shape168 = true;
                if (c.MSize == 16 && c.NSize == 8 && c.KSize == 8) shape1688 = true;
            }
        }
    }
    const bool fp16ok = f11.storageBuffer16BitAccess && f11.uniformAndStorageBuffer16BitAccess && f12.shaderFloat16;
    // subgroups of 32 for the cm kernel. Required through subgroup size control where the default is another size, and
    // (2027-01-01) where the device has several sizes: with SPIR-V 1.6 the driver may pick any of them for a kernel that asks for none
    bool sg32 = false, sgOk = sgp.subgroupSize == 32;
    const bool sgVaries = api13 && p13.minSubgroupSize != p13.maxSubgroupSize;
    if ((!sgOk || sgVaries || forceSg32) && api13 && f13.subgroupSizeControl && f13.computeFullSubgroups && p13.minSubgroupSize <= 32 && p13.maxSubgroupSize >= 32 &&
        (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) && p13.maxComputeWorkgroupSubgroups >= 8)
        sgOk = sg32 = true;
    std::string cmWhy;   // why the cm network cannot run here (empty: it can)
    bool k16 = false;
    if (!haveCm) cmWhy = "no VK_KHR_cooperative_matrix";
    else if (!cmf.cooperativeMatrix || !(cmp.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) cmWhy = "cooperative matrices not in compute shaders";
    else if (!f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope) cmWhy = "no Vulkan memory model (device scope)";
    else if (!f2.features.shaderInt16 || !fp16ok) cmWhy = "no int16 / fp16 / 16-bit storage";
    else if (!shape16) cmWhy = "no 16x16x16 fp16 x fp16 -> fp32 shape";
    else if (cmShapes == "mixed" && !(shape168 && shape1688)) cmWhy = "--cm-shapes mixed: no 16x8x16 / 16x8x8 shapes";
    else if (!sgOk) cmWhy = "subgroup size " + std::to_string(sgp.subgroupSize) + " and 32 cannot be required";
    else {
        k16 = cmShapes == "k16" || (cmShapes == "auto" && !(shape168 && shape1688));
        cmWhy = CmNet::Misfit(nnTiles, k16, pp.limits.maxComputeSharedMemorySize);
    }
    std::printf("device offers: subgroup %u (control %s, %u..%u), fp16 %s, int16 %s, cooperative matrix %s (16x16x16 %d, 16x8x16 %d, 16x8x8 %d)\n",
                sgp.subgroupSize, api13 && f13.subgroupSizeControl ? "yes" : "no", api13 ? p13.minSubgroupSize : 0, api13 ? p13.maxSubgroupSize : 0,
                fp16ok ? "yes" : "no", f2.features.shaderInt16 ? "yes" : "no", haveCm && cmf.cooperativeMatrix ? "yes" : "no", (int)shape16, (int)shape168,
                (int)shape1688);
    // what every version needs (2027-01-01): the passes, and the plain network, which every choice may end with; neither uses
    // a subgroup operation
    {
        uint32_t smem = PASSES_SMEM;
        const auto T = NetTensors();
        for (const LayerDef& Ld : NetLayers()) smem = std::max(smem, (uint32_t)PlainSmem(Ld, DefaultTile(Ld, T[Ld.out], true)));
        std::string no;
        auto need = [&](const char* what, uint32_t want, uint32_t have) {
            if (have < want) no += (no.empty() ? "" : "; ") + std::string(what) + " " + std::to_string(want) + " (it has " + std::to_string(have) + ")";
        };
        if (!api13) no = "Vulkan 1.3 (it has " + std::to_string(VK_API_VERSION_MAJOR(pp.apiVersion)) + "." + std::to_string(VK_API_VERSION_MINOR(pp.apiVersion)) + "; the shaders are SPIR-V 1.6)";
        need("maxComputeSharedMemorySize", smem, pp.limits.maxComputeSharedMemorySize);
        need("maxComputeWorkGroupInvocations", PASSES_THREADS, pp.limits.maxComputeWorkGroupInvocations);
        need("maxComputeWorkGroupSize x", PASSES_THREADS, pp.limits.maxComputeWorkGroupSize[0]);
        need("maxPerStageDescriptorStorageBuffers", N_BIND, pp.limits.maxPerStageDescriptorStorageBuffers);
        if (!no.empty()) Die(v.name + " cannot run RAVEN RR on Vulkan, which needs " + no);
    }
    if (variant == "auto") {
        // prod (fp16 where 4-3 put it) when the device has fp16 storage and arithmetic (+ int16 for a plain fp16 network)
        const bool plainNeedsInt16 = netArg == "plain" || (netArg == "auto" && !cmWhy.empty());
        variant = fp16ok && (!plainNeedsInt16 || f2.features.shaderInt16) ? "prod" : "x32";
        std::printf("variant: auto -> %s\n", variant.c_str());
    }
    const bool half = !(variant == "x32" || variant == "dbg");
    if (half && !fp16ok) Die("the fp16 variants need 16-bit storage and shaderFloat16 (use --variant x32)");
    if (netArg == "auto") {
        cmNet = cmWhy.empty() && half;
        std::printf("network: auto -> %s (%s)\n", cmNet ? "cm, matrix units" : "plain",
                    cmNet ? (std::string(k16 ? "16x16x16 only, zero padded" : "16x16x16 + 16x8x16 + 16x8x8") + (sg32 ? ", subgroup 32 required" : "")).c_str()
                          : (!cmWhy.empty() ? cmWhy.c_str() : "the fp32 variant"));
    } else if (cmNet && !cmWhy.empty()) Die("--net cm: " + cmWhy);
    if (!cmNet) { k16 = false; sg32 = false; }
    if (cmNet && (variant == "x32" || variant == "dbg")) Die("the cm network has fp16 tensors: use --variant prod or dbg16");
    if (!cmNet && tilesGiven && netArg == "auto") std::printf("(the --nn-tile settings are for the cm network: not used)\n");
    if (!cmNet && nnAlias && netArg == "auto") { std::printf("(--nn-alias is for the cm network: not used)\n"); nnAlias = false; }
    const bool netHalf = (!netArg.empty() || loop || resetTest > 0) && half;   // an fp16 network runs, of either kind
    if (netHalf && !f2.features.shaderInt16) Die("the fp16 networks need int16 (use --variant x32)");
    std::printf("using: %s, variant %s\n", v.name.c_str(), variant.c_str());
    if (probe) { std::printf("probe only: nothing created, nothing run\n"); return 0; }
    // --net auto (2027-01-01): the matrix-unit version is offered but cannot be created here (the device, a kernel's SPIR-V or a
    // pipeline): the plain one instead, with one line; an explicit --net cm stops with the error
    auto toPlain = [&](const std::string& why) {
        std::printf("network: auto -> plain after all, the matrix-unit version cannot be created here: %s\n", why.c_str());
        cmNet = k16 = sg32 = nnAlias = false;
    };
    auto createDevice = [&]() -> VkResult {   // with what the chosen version uses
        const bool useRb2 = (cmNet || gpuDev) && haveRb2 && f2.features.robustBufferAccess && rb2.robustBufferAccess2;
        VkPhysicalDeviceRobustness2FeaturesEXT erb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
        erb.robustBufferAccess2 = VK_TRUE;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        ecm.cooperativeMatrix = VK_TRUE;
        VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        e13.subgroupSizeControl = VK_TRUE; e13.computeFullSubgroups = VK_TRUE;
        VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        e12.shaderFloat16 = half ? VK_TRUE : VK_FALSE;
        if (cmNet) { e12.vulkanMemoryModel = VK_TRUE; e12.vulkanMemoryModelDeviceScope = VK_TRUE; }
        {
            void** et = &e12.pNext;
            if (sg32) { *et = &e13; et = &e13.pNext; }
            if (cmNet) { *et = &ecm; et = &ecm.pNext; }
            if (useRb2) { *et = &erb; et = &erb.pNext; }
        }
        VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        e11.storageBuffer16BitAccess = half ? VK_TRUE : VK_FALSE; e11.uniformAndStorageBuffer16BitAccess = half ? VK_TRUE : VK_FALSE;
        e11.pNext = &e12;
        VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        e2.features.robustBufferAccess = f2.features.robustBufferAccess;
        if (netHalf) e2.features.shaderInt16 = VK_TRUE;
        e2.pNext = &e11;
        std::printf("robust buffer access: %s%s\n", f2.features.robustBufferAccess ? "on" : "not supported", useRb2 ? " (+ robustness2)" : "");
        std::vector<const char*> devExts;
        if (cmNet) devExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        if (useRb2) devExts.push_back(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = v.qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &e2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t)devExts.size(); dci.ppEnabledExtensionNames = devExts.data();
        return vkCreateDevice(v.pd, &dci, nullptr, &v.dev);
    };
    VkResult made = createDevice();
    if (made != VK_SUCCESS && cmNet && netArg == "auto") {
        toPlain("vkCreateDevice: " + std::to_string((int)made));
        made = createDevice();
    }
    VkCheck(made, "vkCreateDevice", __LINE__);
    vkGetDeviceQueue(v.dev, v.qf, 0, &v.q);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpi.queueFamilyIndex = v.qf;
    VKC(vkCreateCommandPool(v.dev, &cpi, nullptr, &v.pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = v.pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VKC(vkAllocateCommandBuffers(v.dev, &cai, &v.cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKC(vkCreateFence(v.dev, &fci, nullptr, &v.fence));

    // ---------------------------------------------------------------- the runs (pass_host.h Drive)
    DriveCfg c;
    c.check = check; c.loop = loop; c.splitP2 = splitP2; c.nnAlias = nnAlias; c.partNet = gNnUpto != SIZE_MAX;
    c.timeSets = timeSets; c.timePer = timePer; c.timeFrame = timeFrame; c.loopFrames = loopFrames; c.resetTest = resetTest;
    c.timeScene = timeScene; c.netArg = netArg; c.variant = variant; c.jsonOut = jsonOut; c.sceneOnly = sceneOnly;
    c.frames = frames; c.ref = ref; c.dumpO = dumpO;
    c.stab = stab; c.dumpStab = dumpStab;
    c.cpuImpl = pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    c.devName = v.name;
    c.validation = validation && haveLayer; c.valErrors = &valErrors; c.valWarnings = &valWarnings;
    const uint32_t maxSmem = pp.limits.maxComputeSharedMemorySize;
    const VkPhysicalDeviceType devType = pp.deviceType;
    std::function<PassesCore<Vk, VBuf>*(uint32_t, uint32_t)> makePasses = [&](uint32_t W, uint32_t H) -> PassesCore<Vk, VBuf>* {
        return new Passes(v, W, H, spv, variant, stab);
    };
    std::function<NetBase*(PassesCore<Vk, VBuf>&)> makeNet = [&](PassesCore<Vk, VBuf>& P) -> NetBase* {
        // 4-1 (2026-12-06): the plain kernel's first Vulkan run lost the RTX 5070 at down.2.0 (VK_ERROR_DEVICE_LOST). Since
        // 2026-12-16 those layers use PX 2 tiles on Vulkan (nn_net.h DefaultTile), and the plain network runs on Vulkan GPUs
        // again (5070: 8 scenes x 64 frames, validation and DEBUGOOB clean); --plain-gpu is accepted and does nothing
        (void)plainGpu; (void)devType;
        const VkBuffer raws[2] = {P.rawP[0].b, P.rawP[1].b};
        if (cmNet) {
            try {
                return new CmNet(v, P.b[B_XIN].b, raws, ref, nnTiles, tileText, P.debugOob, maxSmem, spv, k16, sg32, nnAlias ? &P.b[B_XIN] : nullptr,
                                 nnAlias ? P.scratch : nullptr);
            } catch (const VkLost&) { throw; }
            catch (const std::exception& e) {
                if (netArg != "auto") throw;
                toPlain(e.what());   // (what it had allocated stays until the end: its weights and, without --nn-alias, its tensors)
            }
        }
        if (nnAlias) Die("--nn-alias needs --net cm");
        return new PlainNet(v, P.x32, P.b[B_XIN].b, raws, ref, spv, P.debugOob);
    };
    const int rc = Drive<Vk, VBuf>(v, c, makePasses, makeNet);
    vkDeviceWaitIdle(v.dev);
    return rc;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return Run(argc, argv); }
    catch (const VkLost& e) { std::fprintf(stderr, "%s\n", e.what()); return RC_DEVICE_LOST; }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return RC_CANNOT_RUN; }
}
