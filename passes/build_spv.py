"""Open RR Phase 4-2 (2026-12-06): compile passes.slang to SPIR-V, one module per entry point and variant, and check each
with spirv-val. Windows side (slangc.exe and spirv-val.exe of the local tools folder and the Vulkan SDK); no GPU is touched.

    py -3.10 -I build_spv.py              # every entry point x variant -> _build/spv/<entry>_<variant>.spv
    py -3.10 -I build_spv.py --passes     # the passes only
    py -3.10 -I build_spv.py --nn         # the network only
    py -3.10 -I build_spv.py --dxil       # Phase 4-4 (D3D12): the same sources to DXIL instead -> _build/dxil (add --passes / --nn)

Variants: prod (x_in, the A-trous light and the state's normal and geometry fp16), x32 (everything fp32, for the checks), dbg (DEBUGOOB + x32), dbg16
(DEBUGOOB + prod), p32 (x_in fp16, the light fp32), sall (prod + the state, H, v fp16; rejected 2026-12-07).
The SPIR-V entry point keeps the Slang function name (-fvk-use-entrypoint-name); the runner loads these files.

The network for the closed loop on software implementations (no matrix units): the plain kernel of 4-1
(nn/nn_conv.slang) per layer, with the layer table and the default tiles of nn_net.h (parsed from the header,
so there is one table), in two builds: f16 (tensors fp16, as 4-1) and f32 (TF32 1, tensors fp32) ->
_build/spv/nn_<index>_<f16|f32>.spv, and nn_manifest_<f16|f32>.txt (Vulkan also f16dbg / f32dbg: DEBUGOOB, for the
variants dbg16 / dbg) ("index name defines") that pass_run checks against
its own copy of the table.

--dxil (Phase 4-4, 2026-12-07): the same entry points, variants and layers compiled by slangc to DXIL (shader model 6.2,
16-bit types; dxc of the local tools folder does the DXIL validation and signing, and rejects groupshared over 32 KB) for
pass_run_d3d12 -> _build/dxil/<entry>_<variant>.dxil and nn_<index>_<f16|f32>.dxil + nn_manifest_<f16|f32>.txt. The
variants of D3D12 are prod, x32, dbg and dbg16. The network is built with IN_UAV 1: its inputs as UAVs, because on D3D12
x_in (and with --nn-alias the network's tensors) live in the passes' arena, a single buffer resource kept in the UAV state.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WB = HERE.parent.parent
# slangc: $SLANGC, else the copy next to this tree (tools/slang-2026.23.1), else slangc on PATH (the shaders were built
# with Slang 2026.23.1)
_SLANG_LOCAL = WB / "tools" / "slang-2026.23.1" / "bin" / "slangc.exe"
SLANGC = Path(os.environ.get("SLANGC") or (_SLANG_LOCAL if _SLANG_LOCAL.exists() else "slangc"))
VKSDK = Path(os.environ["VULKAN_SDK"])
SPIRV_VAL = VKSDK / "Bin" / "spirv-val.exe"
SPIRV_OPT = VKSDK / "Bin" / "spirv-opt.exe"
SRC = HERE / "passes.slang"
NN_DIR = HERE.parent / "nn"
NN_SRC = NN_DIR / "nn_conv.slang"
# Vulkan only, layers with PX 1: the kernel without shared memory, + spirv-opt -O. The usual kernel with PX 1 lost the RTX
# 5070 at down.2.0 on Vulkan (fine on D3D12 and lavapipe; cause unknown, release preparation, 2026-12-16). Since the Vulkan
# tiles use PX 2 there (nn_net.h, 0.98 ms against 1.62 ms) this is not used; it stays as the fallback if PX 2 fails on a GPU
NN_SRC_NOSMEM = NN_DIR / "nn_conv_nosmem.slang"
OUT = HERE / "_build" / "spv"
OUT_DXIL = HERE / "_build" / "dxil"
# slangc's DXIL back end (dxcompiler.dll, dxil.dll for signing; DXC 1.10.2611): $DXC_DIR, else the copy next to this tree
DXC_DIR = Path(os.environ.get("DXC_DIR") or (WB / "tools" / "dxc-1.10.2611" / "bin" / "x64"))
DXIL_VARIANTS = ("prod", "x32", "dbg", "dbg16")
ENTRIES = ["p0_partial", "p0_final", "p3_assemble", "p6_box", "p7_blend", "p8_stab"]   # (P1 is inside p2_atrous since 4-3;
# p8_stab: the optional display stabilizer, 2026-12-10)
P2_STEPS = 5   # p2_atrous is built once per pass (P2_STEP i) as p2_atrous_s<i>_<variant>.spv
# prod / dbg16: x_in and the A-trous light (F) in fp16 (LT16, 4-3 speed 2026-12-07), the state's normal and geometry in
# fp16 (NH16, 4-3 VRAM 2026-12-07: rewritten every frame, not averages); p32: only x_in fp16 (the prod of 4-2
# to the 4-3 speed-up (1), for comparisons); sall: prod + most of the state and H, v in fp16 (ST16; rejected: the slow
# averages stall in fp16, the closed loop's error grows 12x in 64 frames); x32 / dbg: everything fp32
VARIANTS = {"prod": ["-DLT16=1", "-DNH16=1"], "x32": ["-DXIN_F32=1"], "dbg": ["-DDEBUGOOB=1", "-DXIN_F32=1"],
            "dbg16": ["-DDEBUGOOB=1", "-DLT16=1", "-DNH16=1"], "p32": [], "sall": ["-DST16=1"]}


def compile_dxil(src, entry, out, defs):
    """slangc -> DXIL (dxc validates and signs; it fails on groupshared > 32 KB)."""
    if out.exists():
        out.unlink()
    env = dict(os.environ, PATH=str(DXC_DIR) + os.pathsep + os.environ.get("PATH", ""))
    cmd = [str(SLANGC), str(src), "-target", "dxil", "-profile", "cs_6_2", "-entry", entry, "-stage", "compute", "-O3", *defs,
           "-o", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    msg = (r.stdout + r.stderr).strip()
    if r.returncode != 0 or not out.exists():
        print(f"slangc FAILED {out.name}:\n{msg}")
        return False
    print(f"{out.stem:28s} {out.stat().st_size:7d} bytes  DXIL" + (f"\n  slangc: {msg[:600]}" if msg else ""))
    return True


def compile_one(src, entry, out, defs, keep_name, opt=False):
    if OUT_DXIL in out.parents:
        return compile_dxil(src, entry, out, defs)
    cmd = [str(SLANGC), str(src), "-target", "spirv", "-profile", "spirv_1_6", "-entry", entry, "-stage", "compute",
           *(["-fvk-use-entrypoint-name"] if keep_name else []), "-O3", *defs, "-o", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        print(f"slangc FAILED {out.name}:\n{r.stdout}{r.stderr}")
        return False
    msg = (r.stdout + r.stderr).strip()
    if opt:
        tmp = out.with_suffix(".opt.spv")
        ro = subprocess.run([str(SPIRV_OPT), "-O", str(out), "-o", str(tmp)], capture_output=True, text=True)
        if ro.returncode != 0 or not tmp.exists():
            print(f"spirv-opt FAILED {out.name}:\n{ro.stdout}{ro.stderr}")
            return False
        tmp.replace(out)
    v = subprocess.run([str(SPIRV_VAL), "--target-env", "vulkan1.3", str(out)], capture_output=True, text=True)
    ok = v.returncode == 0
    print(f"{out.stem:28s} {out.stat().st_size:7d} bytes  spirv-val {'ok' if ok else 'FAILED'}"
          + (f"\n  slangc: {msg[:600]}" if msg else "") + ("" if ok else f"\n  {v.stdout}{v.stderr}"))
    return ok


def nn_layers(vulkan):
    """(name, defines) per layer, from nn_net.h: NetTensors (order = TensorId), NetLayers and DefaultTile (its Vulkan
    tiles when vulkan: PX 2 at 45 x 80 and 23 x 40, see nn_net.h)."""
    h = (NN_DIR / "nn_net.h").read_text(encoding="utf-8")
    res = {"H[0]": 360, "H[1]": 180, "H[2]": 90, "H[3]": 45, "H[4]": 23}
    tens = re.findall(r'\{"([\w.]+)", (\d+), (H\[\d\]), (W\[\d\]), (true|false)\}', h)
    enum = re.search(r"enum TensorId \{([^}]*)\}", h).group(1).replace(" ", "").split(",")
    assert len(tens) == len(enum) - 1, (len(tens), enum)   # N_TENSORS last
    out_h = {enum[i]: res[t[2]] for i, t in enumerate(tens)}
    lays = re.findall(r'\{"([\w.]+)", (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\w+), (-?\w+), (\w+)\}', h)
    assert len(lays) == 21, len(lays)
    out = []
    for name, cin, c1, cout, stride, ks, act, outf32, _in, _lo, o in lays:
        cout, stride, oh = int(cout), int(stride), out_h[o]
        # DefaultTile (nn_net.h): tw, th, px, k, coutg
        if oh == 360:
            t = (32, 8, 4, 8, cout)
        elif oh == 180:
            t = (16, 8, 2, 8, 16) if stride == 2 else (32, 8, 4, 8, 16)
        elif oh == 90:
            t = (16, 8, 2, 8, 16)
        else:
            t = (16, 8, 2, 8, 16) if vulkan else (8, 8, 1, 8, 16)
        d = (f"-DCIN={cin} -DC1={c1} -DCOUT={cout} -DSTRIDE={stride} -DKS={ks} -DACT={act} -DOUTF32={outf32} "
             f"-DTW={t[0]} -DTH={t[1]} -DPX={t[2]} -DK={t[3]} -DCOUTG={t[4]}")
        out.append((name, d))
    return out


def main():
    dxil = "--dxil" in sys.argv
    out_dir, ext = (OUT_DXIL, "dxil") if dxil else (OUT, "spv")
    variants = {k: VARIANTS[k] for k in DXIL_VARIANTS} if dxil else VARIANTS
    nn_extra = " -DIN_UAV=1" if dxil else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    do_passes = "--nn" not in sys.argv
    do_nn = "--passes" not in sys.argv
    bad = 0
    if do_passes:
        for e in ENTRIES:
            for vn, defs in variants.items():
                bad += 0 if compile_one(SRC, e, out_dir / f"{e}_{vn}.{ext}", defs, True) else 1
        for i in range(P2_STEPS):
            for vn, defs in variants.items():
                bad += 0 if compile_one(SRC, "p2_atrous", out_dir / f"p2_atrous_s{i}_{vn}.{ext}", defs + [f"-DP2_STEP={i}"], True) else 1
        if dxil:   # 2026-12-18: the start-up self-test of fp16 root UAVs (d3d12_host.h SelfTest16), D3D12 only
            for e in ("st16_write", "st16_rmw", "st16_read"):
                bad += 0 if compile_one(HERE / "selftest16.slang", e, out_dir / f"{e}.{ext}", [], True) else 1
    if do_nn:
        layers = nn_layers(not dxil)
        builds = [("f16", nn_extra), ("f32", " -DTF32=1" + nn_extra)]
        if not dxil:   # release preparation (2026-12-16): the DEBUGOOB builds for the plain network's first Vulkan GPU runs
            builds += [("f16dbg", " -DDEBUGOOB=1"), ("f32dbg", " -DTF32=1 -DDEBUGOOB=1")]
        for vn, extra in builds:
            lines = []
            for i, (name, d) in enumerate(layers):
                nosmem = not dxil and "-DPX=1 " in d + " "
                bad += 0 if compile_one(NN_SRC_NOSMEM if nosmem else NN_SRC, "main", out_dir / f"nn_{i:02d}_{vn}.{ext}",
                                        (d + extra).split(), False, opt=nosmem) else 1
                lines.append(f"{i} {name} {d}{extra}")
            (out_dir / f"nn_manifest_{vn}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("all ok" if not bad else f"{bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
