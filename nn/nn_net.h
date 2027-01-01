// Open RR Phase 4-1 (2026-12-06): the 3-B2 final network (nr/models/flexnet.py, arch stem1_b8_d4_h16, 24 -> 8 ch) as a
// table of tensors and convolution layers, shared by the shader runners. Names are the PyTorch module names (the
// weights in ref\weights_fp32.bin and the per-layer dump nn_layers_f02 use them).
#pragma once

#include <string>
#include <vector>

struct TensorDef {
    const char* name;
    int c, h, w;
    bool f32;   // the network output is fp32, every other tensor fp16 (NHWC)
};

// 3x3 (or 1x1) conv, stride, + bias, + LeakyReLU 0.1 (act); with c1 > 0 the input is concat(upsample(lo), in)
struct LayerDef {
    const char* name;
    int cin, c1, cout, stride, ks, act, outf32;
    int in, lo, out;
};

struct Tile {
    int tw, th, px, k, coutg;   // output tile per group, pixels and output channels per thread, output channels per group
};

enum TensorId { NET_X, A0, B1, B2, S1, C1, C2, S2, D1, D2, S3, E1, E2, E3, U1, U2, V1, V2, W1, W2, Z, NET_OUT, N_TENSORS };

// the frame size these tables are made for (the levels below it, the tiles and the compiled kernels' names follow from it).
// The passes take any size, the network only this one: the runners and the plugin refuse every other (2027-01-01; before,
// a larger frame started without an error and gave a wrong picture)
constexpr int NET_WIDTH = 640, NET_HEIGHT = 360;

inline std::vector<TensorDef> NetTensors() {
    const int H[5] = {NET_HEIGHT, 180, 90, 45, 23}, W[5] = {NET_WIDTH, 320, 160, 80, 40};
    return {
        {"x_in", 24, H[0], W[0], false}, {"A0", 8, H[0], W[0], false},
        {"B1", 16, H[1], W[1], false}, {"B2", 16, H[1], W[1], false}, {"S1", 16, H[1], W[1], false},
        {"C1", 32, H[2], W[2], false}, {"C2", 32, H[2], W[2], false}, {"S2", 32, H[2], W[2], false},
        {"D1", 64, H[3], W[3], false}, {"D2", 64, H[3], W[3], false}, {"S3", 64, H[3], W[3], false},
        {"E1", 128, H[4], W[4], false}, {"E2", 128, H[4], W[4], false}, {"E3", 128, H[4], W[4], false},
        {"U1", 64, H[3], W[3], false}, {"U2", 64, H[3], W[3], false},
        {"V1", 32, H[2], W[2], false}, {"V2", 32, H[2], W[2], false},
        {"W1", 16, H[1], W[1], false}, {"W2", 16, H[1], W[1], false},
        {"Z", 16, H[0], W[0], false}, {"raw", 8, H[0], W[0], true},
    };
}

inline std::vector<LayerDef> NetLayers() {
    return {
        {"inc.convs.0", 24, 0, 8, 1, 3, 1, 0, NET_X, -1, A0},
        {"down.0.0", 8, 0, 16, 2, 3, 1, 0, A0, -1, B1},
        {"down.0.2.convs.0", 16, 0, 16, 1, 3, 1, 0, B1, -1, B2},
        {"down.0.2.convs.1", 16, 0, 16, 1, 3, 1, 0, B2, -1, S1},
        {"down.1.0", 16, 0, 32, 2, 3, 1, 0, S1, -1, C1},
        {"down.1.2.convs.0", 32, 0, 32, 1, 3, 1, 0, C1, -1, C2},
        {"down.1.2.convs.1", 32, 0, 32, 1, 3, 1, 0, C2, -1, S2},
        {"down.2.0", 32, 0, 64, 2, 3, 1, 0, S2, -1, D1},
        {"down.2.2.convs.0", 64, 0, 64, 1, 3, 1, 0, D1, -1, D2},
        {"down.2.2.convs.1", 64, 0, 64, 1, 3, 1, 0, D2, -1, S3},
        {"down.3.0", 64, 0, 128, 2, 3, 1, 0, S3, -1, E1},
        {"down.3.2.convs.0", 128, 0, 128, 1, 3, 1, 0, E1, -1, E2},
        {"down.3.2.convs.1", 128, 0, 128, 1, 3, 1, 0, E2, -1, E3},
        {"up.0.convs.0", 192, 128, 64, 1, 3, 1, 0, S3, E3, U1},
        {"up.0.convs.1", 64, 0, 64, 1, 3, 1, 0, U1, -1, U2},
        {"up.1.convs.0", 96, 64, 32, 1, 3, 1, 0, S2, U2, V1},
        {"up.1.convs.1", 32, 0, 32, 1, 3, 1, 0, V1, -1, V2},
        {"up.2.convs.0", 48, 32, 16, 1, 3, 1, 0, S1, V2, W1},
        {"up.2.convs.1", 16, 0, 16, 1, 3, 1, 0, W1, -1, W2},
        {"up.3.convs.0", 24, 16, 16, 1, 3, 1, 0, A0, W2, Z},
        {"head", 16, 0, 8, 1, 1, 0, 1, Z, -1, NET_OUT},
    };
}

// default tiles (first version; tuned in Phase 4-1). vulkan (release preparation, 2026-12-16): on Vulkan the 45 x 80 and
// 23 x 40 layers (7-14) use the 90 x 160 tile (PX 2), because their PX 1 tile lost the RTX 5070 at down.2.0 on Vulkan
// (VK_ERROR_DEVICE_LOST, cause unknown; fine on D3D12). With PX 2 the network runs on the 5070 and takes 0.98 ms (fp16),
// against 1.62 ms with the no-shared-memory kernel nn_conv_nosmem.slang that build_spv.py would use for PX 1 on Vulkan.
// D3D12 (runner, Unity plugin) keeps PX 1 (1.02 ms).
inline Tile DefaultTile(const LayerDef& L, const TensorDef& out, bool vulkan = false) {
    if (out.h == 360) return {32, 8, 4, 8, L.cout};                              // full resolution: 8 or 16 ch
    if (out.h == 180) return L.stride == 2 ? Tile{16, 8, 2, 8, 16} : Tile{32, 8, 4, 8, 16};
    if (out.h == 90) return {16, 8, 2, 8, 16};
    if (vulkan) return {16, 8, 2, 8, 16};                                        // 45 x 80 and 23 x 40 on Vulkan
    if (out.h == 45) return {8, 8, 1, 8, 16};
    return {8, 8, 1, 8, 16};                                                     // 23 x 40
}

// groupshared memory (bytes) of a layer's plain kernel (nn_conv.slang sIn, sW: two float4 planes each, for the input tile and
// for the weights of one chunk of 8 input channels)
inline int PlainSmem(const LayerDef& L, const Tile& t) {
    return 32 * (((t.tw - 1) * L.stride + L.ks) * ((t.th - 1) * L.stride + L.ks) + t.coutg * L.ks * L.ks);
}

inline long long LayerMacs(const LayerDef& L, const TensorDef& out) {
    return (long long)out.h * out.w * L.cout * L.cin * L.ks * L.ks;
}
