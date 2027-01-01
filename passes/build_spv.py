"""Open RR Phase 4-2 (2026-12-06): compile the shaders to SPIR-V, one module per entry point and variant, and check each
with spirv-val; or to DXIL (--dxil). No GPU is touched. Windows; for the SPIR-V also Linux (2027-01-01: the script was run
there with the Windows tools behind wrapper scripts, and gave the same files; with a Linux build of Slang it is not verified).

    py -3.10 -I build_spv.py              # everything for Vulkan: the passes, the plain network, the matrix-unit network
    py -3.10 -I build_spv.py --passes     # only the passes                -> _build/spv/<entry>_<variant>.spv
    py -3.10 -I build_spv.py --nn         # only the plain network         -> _build/spv/nn_*
    py -3.10 -I build_spv.py --cm         # only the matrix-unit network   -> _build/spv/cm/cm3_*.spv
    py -3.10 -I build_spv.py --dxil       # Phase 4-4 (D3D12): the same sources to DXIL instead -> _build/dxil (add --passes / --nn)

Needs slangc ($SLANGC, tools/slang-2026.23.1 or PATH; Slang 2026.23.1) and, to validate the SPIR-V, spirv-val (the Vulkan SDK
or PATH; without it the modules are built and counted as not validated). --dxil also DXC ($DXC_DIR), on Windows.

--cm (2027-01-01): the kernels of the fast network (VK_KHR_cooperative_matrix, ../nn/nn_conv_cm.slang) ahead of time, where
pass_run looks for them first; before, it compiled them at its first start. 62 files: 20 layers (the 1x1 head is fused into
the last) in the tuned and the untuned tiles, for devices with the shapes 16x16x16 + 16x8x16 + 16x8x8 (NVIDIA RTX) and for
those with 16x16x16 only (AMD RX 9060 XT), as production and as DEBUGOOB modules, equal ones once. The name holds the layer
and the tile:
cm3_c<CIN>_l<C1>_o<COUT>_s<STRIDE>_k<KS>_a<ACT>_f<OUTF32>_tw<TW>_th<TH>_wm<WM>_g<COUTG>_kc<KC>_nn<NN>_h<FUSEHEAD>_db<DBUF>
[_p<CINP>][_cg<CG>][_hn<HN>][_dbg]_cl.spv (../nn/cm_k16_build.py key_defs, pass_run.cpp CmNet).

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
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WB = HERE.parent.parent
SRC = HERE / "passes.slang"
NN_DIR = HERE.parent / "nn"
sys.dont_write_bytecode = True
sys.path.insert(0, str(NN_DIR))   # (python -I leaves the script's folders out)
import cm_k16_build as cm  # noqa: E402   the tools, and the matrix-unit modules' names and defines

SLANGC = SPIRV_VAL = SPIRV_OPT = None   # found in main (cm.find_tools)
unchecked = 0                           # SPIR-V modules built without spirv-val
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
# The SPIR-V capabilities that a module may declare, by its name: what pass_run.cpp enables for it (createDevice). One more is invalid
# there, and the all-fp32 modules are for the GPUs without 16-bit types (2027-01-01: a single f16tof32 in passes.slang shut
# these out; neither spirv-val nor a driver that has the types says so)
CAPS = {r"_(x32|dbg|f32|f32dbg)$": {1}, r"_(prod|dbg16|p32|sall)$": {1, 9, 4433, 4434}, r"_(f16|f16dbg)$": {1, 9, 22},
        r"^cm3_": {1, 9, 22, 5345, 5346, 6022}}
CAP_NAMES = {1: "Shader", 9: "Float16", 22: "Int16", 4433: "StorageBuffer16BitAccess", 4434: "UniformAndStorageBuffer16BitAccess"}


def extra_caps(spv):
    """The capabilities that a module declares beyond those of CAPS, as text ("": none)."""
    ok = next(c for name, c in CAPS.items() if re.search(name, spv.stem))
    w = struct.unpack(f"<{spv.stat().st_size // 4}I", spv.read_bytes())
    i, more = 5, []
    while i < len(w) and w[i] & 0xffff == 17:   # OpCapability: the first instructions after the header of 5 words
        if w[i + 1] not in ok:
            more.append(CAP_NAMES.get(w[i + 1], str(w[i + 1])))
        i += w[i] >> 16
    return ", ".join(more)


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
    global unchecked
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
        if not SPIRV_OPT:
            print(f"spirv-opt not found (Vulkan SDK or PATH), needed for {out.name}")
            return False
        tmp = out.with_suffix(".opt.spv")
        ro = subprocess.run([str(SPIRV_OPT), "-O", str(out), "-o", str(tmp)], capture_output=True, text=True)
        if ro.returncode != 0 or not tmp.exists():
            print(f"spirv-opt FAILED {out.name}:\n{ro.stdout}{ro.stderr}")
            return False
        tmp.replace(out)
    more = extra_caps(out)
    if more:
        print(f"{out.stem:28s} FAILED: it declares {more}, which pass_run does not enable for it (CAPS)")
        return False
    if not SPIRV_VAL:
        unchecked += 1
        print(f"{out.stem:28s} {out.stat().st_size:7d} bytes  not validated" + (f"\n  slangc: {msg[:600]}" if msg else ""))
        return True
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
    global SLANGC, SPIRV_VAL, SPIRV_OPT
    parts = [a for a in sys.argv[1:] if a in ("--passes", "--nn", "--cm")]
    dxil = "--dxil" in sys.argv
    if len(parts) + dxil != len(sys.argv) - 1 or (dxil and "--cm" in parts):
        print(__doc__)
        return 2
    SLANGC, SPIRV_VAL, SPIRV_OPT = cm.find_tools(not dxil)
    out_dir, ext = (OUT_DXIL, "dxil") if dxil else (OUT, "spv")
    variants = {k: VARIANTS[k] for k in DXIL_VARIANTS} if dxil else VARIANTS
    nn_extra = " -DIN_UAV=1" if dxil else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    do_passes = not parts or "--passes" in parts
    do_nn = not parts or "--nn" in parts
    do_cm = not dxil and (not parts or "--cm" in parts)   # (D3D12 has no matrix-unit network)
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
    if do_cm:
        (out_dir / "cm").mkdir(exist_ok=True)
        for k, d in sorted(cm.jobs([True, False]).items()):
            bad += 0 if compile_one(cm.SRC, "main", out_dir / "cm" / f"{k}.spv", d, False) else 1
    print(("all ok" if not bad else f"{bad} problems") + (f", {unchecked} modules not validated (no spirv-val)" if unchecked else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
