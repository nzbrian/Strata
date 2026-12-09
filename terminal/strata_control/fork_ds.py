"""DeepSeek-V4.1-Flash: the fork's family - setup data, dispatch and the strata-dsv41 build path.

Fork-owned file: upstream never touches it, so pulling upstream never conflicts here.  setup.py keeps a small
seam: it imports DEEPSEEK_FAMILIES / ds_wanted / ds_setup and binds the setup helpers this module's functions call by
name (the bind loop in setup.py), and the retired guard steps aside for these names via names_requested().  Upstream
removed DeepSeek in the "DeepSeek out" series (0.2.14); this fork brings it back, built from this checkout's source
(engine/src/dsv41, cmake/fork_dsv41.cmake) instead of the old feed engine package.

The model sets are ISTA-DASLab's official 2-bit GGUFs (the split's 6th shard is the Engram table) with Unsloth's
metadata shard (the engram geometry), the DSpark drafter and the vision tower; the pack is written by
tools/dsv41/pack_gguf.py (Project Maya's tool, MIT - third_party/project-maya/NOTICE.md).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_HF_BASE = "https://huggingface.co"   # setup-only download base; setup.py's guarded download() opens it (behind acquisition.require)

DEEPSEEK_FAMILIES = {
    "deepseek41": {
        "title": "DeepSeek-V4.1-Flash",
        "by": "DeepSeek; the 2-bit GGUFs by ISTA-DAS",
        "about": "a big mixture-of-experts model that runs on a PC with a 12 GB card and 40-64 GB of RAM "
                 "(about 5-7 tokens a second); the strata-dsv41 engine, compiled from this checkout's engine/ "
                 "for your GPUs",
        "name": "deepseek41", "arch": "deepseek41", "ds": True, "tag": "deepseek-v4.1-flash-",
        "license": f"DeepSeek's model license: {_HF_BASE}/unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        "models": {
            "IST-DAS-2.00bpw": {"about": "the smaller official version: 138 GB of model + 111 GB engram table + 8 GB drafter "
                                         "(257 GB of disk); 40-64 GB of RAM",
                                "quant": "IQ2_XXS", "ram_gb": 40, "download_gb": 257.7},   # measured: shards 138.2 + engram 110.6 + drafter 8.0 + tower 1.0 + meta
            "IST-DAS-2.25bpw": {"about": "the better official version: 155 GB of model + 111 GB engram table + 8 GB drafter "
                                         "(274 GB of disk); about 44 GB of RAM",
                                "quant": "IQ2_XS", "ram_gb": 44, "download_gb": 274.7},
            "IST-DAS-1.75bpw": {"about": "the smallest official version: 121 GB of model + 111 GB engram table + 8 GB drafter "
                                         "(239 GB of disk); runs where 2.00 is tight (32-40 GB of RAM)",
                                "quant": "IQ1_M", "ram_gb": 34, "download_gb": 240.2},
        },
    }
}

_DS_ISTA_REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF"
_DS_UNSLOTH_REPO = "unsloth/DeepSeek-V4.1-Flash-1017-GGUF"
_DS_ENGRAM = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"                    # the split's 6th shard, 111 GB
_DS_META = "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf"    # Unsloth's 5.8 MB metadata shard: the engram geometry
_DS_DSPARK = "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"                # the drafter, 8.0 GB
_DS_MMPROJ = "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf"                # the vision tower, ~1 GB


def _ds_shard_names(quant):
    """The five model shards of a set (the sixth of the split is the Engram, downloaded beside them)."""
    return [f"DeepSeek-V4.1-Flash-1017-GSQ-RCO-{quant}-{i:05d}-of-00006.gguf" for i in range(1, 6)]


def _ds_files(model):
    """Every file the pack needs for a size: the five shards, the Engram, the metadata shard, the drafter, the tower."""
    quant = model["quant"]
    out = [(f"{_HF_BASE}/{_DS_ISTA_REPO}/resolve/main/{n}", n) for n in _ds_shard_names(quant)]
    out.append((f"{_HF_BASE}/{_DS_ISTA_REPO}/resolve/main/{_DS_ENGRAM}", _DS_ENGRAM))
    out.append((f"{_HF_BASE}/{_DS_UNSLOTH_REPO}/resolve/main/UD-Q8_K_XL/{_DS_META}", _DS_META))
    out.append((f"{_HF_BASE}/{_DS_UNSLOTH_REPO}/resolve/main/{_DS_DSPARK}", _DS_DSPARK))
    out.append((f"{_HF_BASE}/{_DS_ISTA_REPO}/resolve/main/{_DS_MMPROJ}", _DS_MMPROJ))
    return out


def names_requested(family, model) -> bool:
    """fork: do these --family/--model values (as typed, before argparse) name the fork's DeepSeek family?  The
    retired guard in setup.py steps aside for them; every other DeepSeek name stays refused."""
    if family and family in DEEPSEEK_FAMILIES:
        return True
    if model and not family:
        sizes = DEEPSEEK_FAMILIES["deepseek41"]["models"]
        if any(str(model).lower() == k.lower() for k in sizes):
            return True
    return False


def owns_config(cfg) -> bool:
    """fork: is this run config one the fork's DeepSeek engine runs?  The fields retired.config_reason reads: an arch
    that is DeepSeek's (the server infers it from the tokenizer before this check), the strata-dsv41 engine, or a
    DeepSeek model name.  Upstream's refusal stays for every other config."""
    if not isinstance(cfg, dict):
        return False
    arch = cfg.get("arch")
    if isinstance(arch, str) and arch.strip().lower().startswith("deepseek"):
        return True
    exe = cfg.get("exe")
    if isinstance(exe, str) and exe.replace("\\", "/").rsplit("/", 1)[-1].lower().startswith("strata-dsv41"):
        return True
    name = cfg.get("model_name")
    return isinstance(name, str) and "deepseek" in name.lower()


def ds_wanted(a) -> bool:
    """Does this request mean DeepSeek-V4.1-Flash?  The family says it; a size name says it only when no other
    family table claims that name."""
    if a.family in DEEPSEEK_FAMILIES:
        return True
    if a.family or not a.model or a.model not in DEEPSEEK_FAMILIES["deepseek41"]["models"]:
        return False
    others = {**OWN_PATH_FAMILIES, **HY4_FAMILIES, **INKLING_FAMILIES}
    return a.model not in MODELS and not any(a.model in sizes_of_family(f) for f in others.values())


def _ds_ask_quant(models):
    say("  which version?")
    for i, (name, m) in enumerate(models.items(), 1):
        say(f"   {i}. {name} - {m['about']}")
    while True:
        try:
            ans = input(f"  [1-{len(models)}] ").strip()
        except EOFError:
            return next(iter(models))
        if ans.isdigit() and 1 <= int(ans) <= len(models):
            return list(models)[int(ans) - 1]
        if ans in models:
            return ans
        say("  pick a number")


def _ds_gather_files(model, models_dir):
    """Every file of the set (a DEEPSEEK_FAMILIES model entry), as paths: already there (and marked done) when it is,
    downloaded to models_dir when it is not.  No Hugging Face cache in place: the sizes are pinned here, the files are
    taken from the repository's current revision."""
    folder = Path(models_dir) / "DeepSeek-V4.1-Flash"
    folder.mkdir(parents=True, exist_ok=True)
    files = _ds_files(model)
    say(f"  finding the model files in {folder} ({len(files)} files, about 257 GB of disk)")
    out = []
    for url, name in files:
        dst = folder / name
        if dst.exists() and done(dst):
            out.append(dst)
            continue
        say(f"  downloading {name} (Hugging Face; the size is checked, the hash is not)")
        download(url, dst, name)
        out.append(dst)
    return folder, out


def _ds_pack_cmd(folder, paths, pack):
    """The pack recipe for an official ISTA-DAS set - this and nothing else (the old setup's line, kept: another recipe
    packs without an error and gives garbage text).  The drafter's noise token (128799) and markov rank (256) are
    stated: the ISTA-DAS GGUFs do not carry them.  --shards names the five files, so the Engram and the other sets in
    the same folder are not read as part of the model.  `paths` are the gathered files (folder / name)."""
    by_name = {p.name: p for p in paths}
    shards = [p for p in paths if p.name.startswith("DeepSeek-V4.1-Flash-1017-GSQ-RCO-")]
    return [sys.executable, str(ROOT / "tools" / "dsv41" / "pack_gguf.py"), "--model", str(folder),
            "--shards", *[p.name for p in shards],
            "--engram", str(by_name[_DS_ENGRAM]), "--engram-meta", str(by_name[_DS_META]),
            "--dspark-gguf", str(by_name[_DS_DSPARK]),
            "--dspark-noise-token", "128799", "--dspark-markov-rank", "256",
            "--mmproj", str(by_name[_DS_MMPROJ]), "--out", str(pack)]


def _ds_build_engine(chosen, a):
    """Compile strata-dsv41 from this checkout's engine/ for the chosen GPUs (CUDA or HIP); the path to the binary."""
    build_dir = ROOT.parent / "build-dsv41"
    exe = build_dir / "strata-dsv41"
    if exe.exists() and not a.setup:
        ok(f"the strata-dsv41 engine is already built ({exe})")
        return exe
    if chosen[0].get("vendor") == "amd":
        return _ds_build_engine_hip(chosen, a, build_dir, exe)
    return _ds_build_engine_cuda(chosen, a, build_dir, exe)


def _ds_build_engine_cuda(chosen, a, build_dir, exe):
    """The NVIDIA (CUDA) build of strata-dsv41."""
    from strata_control.fork_m3 import _m3_find_cuda
    cuda_home, nvcc = _m3_find_cuda()
    if nvcc is None:
        fail("no NVIDIA CUDA toolkit found (looked in CUDA_PATH and /usr/local/cuda-*); "
             "install one to compile the strata-dsv41 engine")
    archs = ";".join(f"{x}-real" for x in sorted(set(c["arch"] for c in chosen)))
    say(f"  compiling the strata-dsv41 engine for {archs} (CUDA {cuda_home.name}) - a few minutes ...")
    cfg = ["cmake", "-S", str(ROOT.parent / "engine"), "-B", str(build_dir),
           "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_DSV41=ON",
           f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={archs}"]
    _ds_run_build(cfg, build_dir, exe, "the CUDA toolkit matches your driver")
    return exe


def _ds_build_engine_hip(chosen, a, build_dir, exe):
    """The AMD (HIP) build of strata-dsv41: the same .cu sources through the gfx compat layer, ROCm from the system or TheRock wheels."""
    archs = sorted({c["arch"] for c in chosen})
    root, dirs = rocm_root(archs)
    bitcode = next((p for p in (root / "lib" / "llvm" / "amdgcn" / "bitcode", root / "amdgcn" / "bitcode") if p.is_dir()),
                   root / "amdgcn" / "bitcode")
    libs = [str(Path(d).parent) for d in dirs[1:]]
    os.environ.update({"HIP_PLATFORM": "amd", "HIP_COMPILER": "clang", "HIP_RUNTIME": "rocclr",
                       "ROCM_PATH": str(root), "HIP_PATH": str(root)})
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([str(root / "bin"), str(rocm_clang(root).parent), os.environ.get("PATH", "")])
    say(f"  compiling the strata-dsv41 engine for {', '.join(archs)} (HIP, ROCm {root.name}) - a few minutes ...")
    cfg = ["cmake", "-S", str(ROOT.parent / "engine"), "-B", str(build_dir),
           "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
           "-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_ENABLE_CUDA=OFF", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_BUILD_DSV41=ON",
           "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(archs),
           f"-DCMAKE_HIP_COMPILER={rocm_clang(root)}",
           f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root}",
           "-DCMAKE_PREFIX_PATH=" + ";".join([str(root), *libs]),
           f"-DCMAKE_HIP_FLAGS=-w -isystem {root}/include --rocm-path={root} --rocm-device-lib-path={bitcode}"]
    _ds_run_build(cfg, build_dir, exe, "ROCm matches your driver")
    return exe


def _ds_run_build(cfg, build_dir, exe, toolkit_hint):
    """Run the cmake configure + ninja build live (no capture, no timeout) so the user sees the progress."""
    for cmd in (cfg, ["ninja", "-C", str(build_dir), "strata-dsv41"]):
        rc = subprocess.call(cmd)
        if rc != 0:
            fail(f"the strata-dsv41 engine build failed (exit {rc})",
                 "check that cmake, ninja and a C++ compiler are installed, and that " + toolkit_hint)
    if not exe.exists():
        fail("the build finished but strata-dsv41 is not where it should be", str(exe))
    ok(f"the strata-dsv41 engine is built ({exe})")


def ds_setup(a) -> int:
    """DeepSeek-V4.1-Flash: the self-contained strata-dsv41 path (see DEEPSEEK_FAMILIES)."""
    say("Strata - DeepSeek-V4.1-Flash on a normal PC (a GPU + system RAM + CPU)")
    step(1, "checking your GPUs")
    cards = gpus()
    if not cards:                                     # no NVIDIA card: the AMD (HIP) path, from the kernel's KFD topology
        cards = amd_gpus()
    if not cards:
        fail("no supported GPU found; the strata-dsv41 engine needs an NVIDIA (CUDA) or AMD (HIP) card")
    n_want = len(cards)
    if a.gpus and a.gpus != "all":
        n_want = max(1, min(len([x for x in str(a.gpus).split(",") if x.strip()]), len(cards)))
    elif a.gpu is not None:
        n_want = 1
    n_want = max(1, min(n_want, len(cards)))
    by_index = {c["index"]: c for c in cards}
    chosen = [by_index[i] for i in range(n_want) if i in by_index]
    if not chosen:
        fail(f"none of the requested GPUs ({a.gpus or a.gpu}) are usable cards")
    for c in chosen:
        arch = c["arch"]
        label = arch if c.get("vendor") == "amd" else f"sm_{arch}"
        say(f"  GPU{c['index']}: {c['name']} ({c['vram_gb']:.0f} GB, {label})" + (" (main)" if c["index"] == 0 else ""))
    step(2, "choosing the version")
    models = DEEPSEEK_FAMILIES["deepseek41"]["models"]
    name = a.model if a.model in models else _ds_ask_quant(models)
    model = models[name]
    say(f"  {name} ({model['about']})")
    step(3, "finding the model files")
    data, _ = data_folder_for(a)
    models_dir = a.models_dir or str(data / "models")
    folder, files = _ds_gather_files(model, models_dir)
    pack = folder / "maya-ds4"
    step(4, "writing the engine's pack")
    if (pack / "ds4.txt").is_file():
        ok(f"the pack is already written ({pack})")
    else:
        say("  packing the model (a few minutes; the tensors are read, not copied) ...")
        rc = subprocess.call(_ds_pack_cmd(folder, files, pack))
        if rc != 0:
            fail("the pack step failed (exit code)", "run it again; the download is kept")
        ok(f"the pack is written ({pack})")
    step(5, "building the strata-dsv41 engine")
    exe = _ds_build_engine(chosen, a)
    step(6, "writing the run config")
    tag = f"deepseek-v4.1-flash-{name.lower()}"
    cfg_path = home() / f"strata-{tag}.json"
    # the engine's --gpus names the cards it uses by index (ds4_main's parse_ids), not a count
    args = ["--pack", str(pack), "--gpus", ",".join(str(c["index"]) for c in chosen)]
    cfg = {
        "exe": str(exe), "args": args, "cwd": str(ROOT.parent),
        "tokenizer": str(pack / "tokenizer"),
        "model_name": "deepseek-v4.1-flash",
        "log": str(home() / f"strata-{tag}.log"),
        "port": a.port or 8081,
        "sampling": {"temperature": 1.0, "top_p": 1.0},
    }
    cfg_path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    ok(f"the run config is {cfg_path}")
    step(7, "writing the run script")
    script = write_run_script(tag, cfg_path, a.port or 8081, open_browser=a.browser is not False)
    ok(f"the run script is {script}")
    if a.no_start:
        ok(f"done (not started). Start it with: {script}")
        return 0
    step(8, "starting the model")
    say("  loading the model (the first start takes a while: the experts are read from disk) ...")
    from strata_control import acquisition
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata",
           "--config", str(cfg_path), "--port", str(a.port or 8081)]
    return subprocess.call(cmd, env={**os.environ, acquisition.ENV: "1"})