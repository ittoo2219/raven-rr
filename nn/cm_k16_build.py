"""Open RR release preparation (2026-12-16): compile and validate the cm network's SPIR-V for devices whose only fp16
cooperative-matrix shape is 16x16x16 (pass_run --cm-shapes k16 / --net auto on such a device), with no GPU.

The keys and defines mirror pass_run.cpp CmNet (k16: KC 16 and NN 16 everywhere, CINP / CG / HN padding where they
differ from the defaults), for the default tiles (DefaultTileCM) and the RTX 5070 tile preset (--nn-tile-preset 5070),
in the production and the DEBUGOOB build. Output: _build/shaders_spv/<key>.spv (pass_run's cache) and, with --kit DIR,
copies in DIR/cm/ (the release kit, which has no compiler). Every module goes through spirv-val.

    py -3.10 -I cm_k16_build.py [--kit <spv dir>] [--mixed]     # --mixed: also the RTX 5070's own (mixed-shape) keys

passes/build_spv.py builds the same modules (both shape sets) into passes/_build/spv/cm, where pass_run looks first
(2027-01-01); it takes the keys (jobs) and the tools (find_tools) from here.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WB = HERE.parent.parent


def find_tool(name, *dirs):
    """A command-line tool in one of dirs or on PATH, with and without .exe (this system's own form first); None: not there."""
    for d in dirs:
        for n in ((name + ".exe", name) if os.name == "nt" else (name, name + ".exe")):
            if d and (Path(d) / n).is_file():
                return Path(d) / n
    w = shutil.which(name)
    return Path(w) if w else None


def find_tools(spirv=True):
    """slangc, spirv-val, spirv-opt (the last two None when missing; spirv: say so). slangc: $SLANGC, else the copy next to this tree
    (tools/slang-2026.23.1), else on PATH; the shaders were built with Slang 2026.23.1. The SPIR-V tools: in the Vulkan SDK
    ($VULKAN_SDK, Bin on Windows, bin elsewhere), else on PATH (Linux packages: spirv-tools)."""
    env = os.environ.get("SLANGC")
    slangc = (Path(env) if Path(env).is_file() else find_tool(env)) if env else find_tool("slangc", WB / "tools" / "slang-2026.23.1" / "bin")
    if not slangc:
        sys.exit(f"slangc not found{f' (SLANGC={env})' if env else ''}: install Slang 2026.23.1 and put slangc on PATH, or set SLANGC=<path to slangc>")
    sdk = os.environ.get("VULKAN_SDK")
    dirs = [Path(sdk) / "Bin", Path(sdk) / "bin"] if sdk else []
    val, opt = find_tool("spirv-val", *dirs), find_tool("spirv-opt", *dirs)
    if spirv and not val:
        print("WARNING: spirv-val not found (the Vulkan SDK with VULKAN_SDK set, or spirv-tools on PATH): the SPIR-V is not validated")
    return slangc, val, opt


SRC = HERE / "nn_conv_cm.slang"
CACHE = HERE / "_build" / "shaders_spv"

# nn_net.h NetLayers: name, cin, c1, cout, stride, ks, act, outf32, output height
LAYERS = [("inc.convs.0", 24, 0, 8, 1, 3, 1, 0, 360), ("down.0.0", 8, 0, 16, 2, 3, 1, 0, 180),
          ("down.0.2.convs.0", 16, 0, 16, 1, 3, 1, 0, 180), ("down.0.2.convs.1", 16, 0, 16, 1, 3, 1, 0, 180),
          ("down.1.0", 16, 0, 32, 2, 3, 1, 0, 90), ("down.1.2.convs.0", 32, 0, 32, 1, 3, 1, 0, 90),
          ("down.1.2.convs.1", 32, 0, 32, 1, 3, 1, 0, 90), ("down.2.0", 32, 0, 64, 2, 3, 1, 0, 45),
          ("down.2.2.convs.0", 64, 0, 64, 1, 3, 1, 0, 45), ("down.2.2.convs.1", 64, 0, 64, 1, 3, 1, 0, 45),
          ("down.3.0", 64, 0, 128, 2, 3, 1, 0, 23), ("down.3.2.convs.0", 128, 0, 128, 1, 3, 1, 0, 23),
          ("down.3.2.convs.1", 128, 0, 128, 1, 3, 1, 0, 23), ("up.0.convs.0", 192, 128, 64, 1, 3, 1, 0, 45),
          ("up.0.convs.1", 64, 0, 64, 1, 3, 1, 0, 45), ("up.1.convs.0", 96, 64, 32, 1, 3, 1, 0, 90),
          ("up.1.convs.1", 32, 0, 32, 1, 3, 1, 0, 90), ("up.2.convs.0", 48, 32, 16, 1, 3, 1, 0, 180),
          ("up.2.convs.1", 16, 0, 16, 1, 3, 1, 0, 180), ("up.3.convs.0", 24, 16, 16, 1, 3, 1, 0, 360)]   # + the fused head
PRESET_5070 = {"inc.convs.0": (32, 8, 8, 8, 1), "down.0.0": (16, 4, 4, 16, 1), "down.0.2.convs.0": (32, 4, 4, 16, 0),
               "down.0.2.convs.1": (32, 4, 4, 16, 0), "down.1.0": (16, 4, 4, 32, 0), "down.1.2.convs.0": (16, 8, 8, 16, 1),
               "down.1.2.convs.1": (16, 8, 8, 16, 1), "down.2.0": (16, 4, 4, 32, 0), "down.2.2.convs.0": (32, 4, 4, 16, 0),
               "down.2.2.convs.1": (32, 4, 4, 16, 0), "down.3.0": (16, 2, 2, 32, 1), "down.3.2.convs.0": (16, 4, 4, 16, 1),
               "down.3.2.convs.1": (16, 4, 4, 16, 1), "up.0.convs.0": (16, 8, 4, 16, 1), "up.0.convs.1": (32, 4, 4, 16, 0),
               "up.1.convs.0": (16, 8, 4, 32, 1), "up.1.convs.1": (16, 8, 8, 16, 1), "up.2.convs.0": (16, 8, 4, 16, 1),
               "up.2.convs.1": (32, 4, 4, 16, 0), "up.3.convs.0": (32, 4, 4, 16, 0)}


def default_tile(cout, oh):   # pass_run.cpp DefaultTileCM
    return {360: (64, 2, 4, cout, 1), 180: (32, 4, 4, 16, 1), 90: (32, 2, 4, 32, 1), 45: (16, 4, 4, 32, 1)}.get(oh, (16, 2, 2, 32, 1))


def up(x, m):
    return (x + m - 1) // m * m


def key_defs(layer, tile, k16, dbg):
    name, cin, c1, cout, s, ks, act, o32, oh = layer
    head = name == "up.3.convs.0"
    tw, th, wm, g, db = tile
    kc = 16 if (k16 or (cin % 16 == 0 and c1 % 16 == 0)) else 8
    nn = 16 if (k16 or (kc == 16 and g % 16 == 0)) else 8
    cg, cinp, hn = up(g, nn), up(cin, kc), (16 if head and k16 else 8)
    defs = (f"-DCIN={cin} -DC1={c1} -DCOUT={cout} -DSTRIDE={s} -DKS={ks} -DACT={act} -DOUTF32={o32}"
            f" -DTW={tw} -DTH={th} -DWM={wm} -DCOUTG={g} -DKC={kc} -DNN={nn} -DFUSEHEAD={int(head)} -DDEBUGOOB={int(dbg)} -DCHUNKLOOP=1 -DDBUF={db}")
    pad = ""
    if cinp != cin:
        defs += f" -DCINP={cinp}"; pad += f"_p{cinp}"
    if cg != g:
        defs += f" -DCG={cg}"; pad += f"_cg{cg}"
    if hn != 8:
        defs += f" -DHN={hn}"; pad += f"_hn{hn}"
    key = (f"cm3_c{cin}_l{c1}_o{cout}_s{s}_k{ks}_a{act}_f{o32}_tw{tw}_th{th}_wm{wm}_g{g}_kc{kc}_nn{nn}_h{int(head)}_db{db}{pad}"
           + ("_dbg_cl" if dbg else "_cl"))
    return key, defs.split()


def jobs(modes):
    """{key: defines} of every module of these shape sets (True: 16x16x16 only, False: mixed), for both tile sets, in the
    production and the DEBUGOOB build; the keys are the file names that pass_run looks for."""
    out = {}
    for k16 in modes:
        for tiles in ("default", "5070"):
            for dbg in (False, True):
                for L in LAYERS:
                    t = PRESET_5070[L[0]] if tiles == "5070" else default_tile(L[3], L[8])
                    k, d = key_defs(L, t, k16, dbg)
                    out[k] = d
    return out


def main():
    kit = Path(sys.argv[sys.argv.index("--kit") + 1]) / "cm" if "--kit" in sys.argv else None
    todo = jobs([True, False] if "--mixed" in sys.argv else [True])
    slangc, spirv_val, _ = find_tools()
    CACHE.mkdir(parents=True, exist_ok=True)
    if kit:
        kit.mkdir(parents=True, exist_ok=True)
    bad = 0
    for k, d in sorted(todo.items()):
        out = CACHE / f"{k}.spv"
        if not (out.exists() and out.stat().st_mtime > SRC.stat().st_mtime):
            r = subprocess.run([str(slangc), str(SRC), "-target", "spirv", "-profile", "spirv_1_6", "-entry", "main", "-O3", *d, "-o", str(out)],
                               capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                print(f"slangc FAILED {k}\n{r.stdout}{r.stderr}")
                bad += 1
                continue
        v = subprocess.run([str(spirv_val), "--target-env", "vulkan1.3", str(out)], capture_output=True, text=True) if spirv_val else None
        ok = v is None or v.returncode == 0
        bad += not ok
        print(f"{'not validated' if v is None else 'ok  ' if ok else 'BAD '} {k}" + ("" if ok else f"\n  {v.stdout}{v.stderr}"))
        if kit and ok:
            shutil.copy2(out, kit / out.name)
    print(f"{len(todo)} modules, {bad} problems" + ("" if spirv_val else f", {len(todo) - bad} not validated (no spirv-val)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
