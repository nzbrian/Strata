"""MiniMax-M3.1-Flash: the fork's own family - setup data, dispatch and the strata-m3 build path.

Fork-owned file: upstream never touches it, so pulling upstream never conflicts here.  setup.py keeps a small
seam: it imports M3_FAMILIES / m3_wanted / m3_setup and binds the setup helpers this module's functions call by
name (the bind loop in setup.py, where the old M3 block used to be).  A future fork family (DeepSeek's return)
follows this pattern: its own fork module here, a few stable lines in the shared files.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# MiniMax-M3.1-Flash: a separate engine (strata-m3, built from source), so its setup is a self-contained path
# (m3_setup) rather than the Qwen flow - no MTP draft layer, no vision encoder, no pack.  The GGUFs are the
# multi-shard files from Hugging Face; the engine mmap's the experts from them.  No SHA-256 pins yet: the files
# are taken from the repository's current revision (the size is checked, the hash is not - announced).
_HF_BASE = "https://huggingface.co"   # setup-only download base; setup.py's guarded download() opens it (behind acquisition.require)

M3_FAMILIES = {
    "minimax-m3": {
        "title": "MiniMax-M3.1-Flash", "by": "MiniMax; GGUFs by unsloth and AtomicChat",
        "about": "a 32B mixture-of-experts (128 experts, 4 active) with sparse indexer attention; runs the strata-m3 "
                 "engine, compiled from this checkout's engine/ for your GPUs (no ready-made build)",
        "name": "minimax-m3", "arch": "minimax-m3", "m3": True, "tag": "minimax-m3-",
        "license": f"MiniMax-M3.1-Flash: {_HF_BASE}/MiniMax/MiniMax-M3.1-Flash",
        "models": {
            "UD-Q2_K_XL": {"about": "2-bit (Unsloth Dynamic), the smallest", "repo": "unsloth/MiniMax-M3.1-Flash-GGUF",
                          "shards": 4, "ram_gb": 48, "download_gb": 143.9},   # measured: the four shards
            "UD-Q3_K_XL": {"about": "3-bit (Unsloth Dynamic), closer to the full model", "repo": "unsloth/MiniMax-M3.1-Flash-GGUF",
                          "shards": 5, "ram_gb": 52, "download_gb": 194.0},
            "AD-Q2_K": {"about": "2-bit (AtomicChat)", "repo": "AtomicChat/MiniMax-M3.1-Flash-GGUF",
                       "shards": 4, "ram_gb": 48, "download_gb": 161.6},
        },
    }
}

# ------------------------------------------------------------------------------------------------ MiniMax-M3.1-Flash
# A self-contained setup path for the strata-m3 engine (see M3_FAMILIES): a separate engine compiled from this
# checkout's engine/, with no MTP draft layer, no vision encoder and no pack.  The steps: check the GPUs, choose
# the quant, find or download the GGUF shards, compile the engine for the GPUs, size the expert caches to the
# VRAM, and write the run config and script.

def _m3_shard_names(quant, shards):
    total = f"{shards:05d}"
    return [f"MiniMax-M3.1-Flash-{quant}-{i:05d}-of-{total}.gguf" for i in range(1, shards + 1)]


def _m3_hf_hub_root():
    """The Hugging Face hub cache folder: $HF_HOME/hub when set, else ~/.cache/huggingface/hub."""
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _m3_hf_cache_shard(repo, quant, shard_name):
    """The shard in the Hugging Face hub cache, wherever its layout puts it (the engine mmap's it: no copy)."""
    org, repo_name = repo.split("/", 1)
    cache_root = _m3_hf_hub_root() / f"models--{org}--{repo_name}"
    if not cache_root.exists():
        return None
    for h in cache_root.glob(f"**/{shard_name}"):
        if h.is_file():
            return h
    return None


def _m3_gather_shards(quant, model, models_dir):
    """Every shard of `quant` (a M3_FAMILIES model entry), as paths: from models_dir when already there, from the
    Hugging Face cache when not (read in place), downloaded to models_dir when in neither."""
    names = _m3_shard_names(quant, model["shards"])
    repo = model["repo"]
    dsts = [Path(models_dir) / f"MiniMax-M3.1-Flash-{quant}" / n for n in names]
    if all(d.exists() and done(d) for d in dsts):
        ok(f"the {quant} files are already in {models_dir}")
        return dsts
    cached = []
    for n in names:
        c = _m3_hf_cache_shard(repo, quant, n)
        if c is None:
            cached = []
            break
        cached.append(c)
    if len(cached) == len(names):
        ok(f"the {quant} files are in the Hugging Face cache ({cached[0].parent}); using them in place")
        return cached
    for n, d in zip(names, dsts):
        if d.exists() and done(d):
            continue
        url = f"{_HF_BASE}/{repo}/resolve/main/{quant}/{n}"
        say(f"  downloading {n} (Hugging Face; no SHA-256 pin: the size is checked, the hash is not)")
        download(url, d, n)
    return dsts


def _m3_find_cuda():
    """(cuda_home, nvcc) for compiling the engine: CUDA_PATH, then /usr/local/cuda-*, then /usr/local/cuda."""
    cands = []
    if os.environ.get("CUDA_PATH"):
        cands.append(Path(os.environ["CUDA_PATH"]))
    cands.extend(sorted(Path("/usr/local").glob("cuda-*"), reverse=True))
    cands.append(Path("/usr/local/cuda"))
    for c in cands:
        nvcc = c / "bin" / "nvcc"
        if nvcc.exists():
            return c, nvcc
    return None, None


def _m3_build_engine(chosen, a):
    """Compile strata-m3 from this checkout's engine/ for the chosen GPUs (CUDA or HIP); the path to the binary."""
    build_dir = ROOT.parent / "build-m3"
    exe = build_dir / "strata-m3"
    if exe.exists() and not a.setup:
        ok(f"the strata-m3 engine is already built ({exe})")
        return exe
    if chosen[0].get("vendor") == "amd":
        return _m3_build_engine_hip(chosen, a, build_dir, exe)
    return _m3_build_engine_cuda(chosen, a, build_dir, exe)


def _m3_build_engine_cuda(chosen, a, build_dir, exe):
    """The NVIDIA (CUDA) build of strata-m3."""
    cuda_home, nvcc = _m3_find_cuda()
    if nvcc is None:
        fail("no NVIDIA CUDA toolkit found (looked in CUDA_PATH and /usr/local/cuda-*); "
             "install one to compile the strata-m3 engine")
    archs = ";".join(f"{x}-real" for x in sorted(set(c["arch"] for c in chosen)))
    say(f"  compiling the strata-m3 engine for {archs} (CUDA {cuda_home.name}) - a few minutes ...")
    cfg = ["cmake", "-S", str(ROOT.parent / "engine"), "-B", str(build_dir),
           "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
           f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={archs}"]
    _m3_run_build(cfg, build_dir, exe, "the CUDA toolkit matches your driver")
    return exe


def _m3_build_engine_hip(chosen, a, build_dir, exe):
    """The AMD (HIP) build of strata-m3: the same .cu sources through the gfx compat layer, ROCm from the system or TheRock wheels."""
    archs = sorted({c["arch"] for c in chosen})
    root, dirs = rocm_root(archs)
    bitcode = next((p for p in (root / "lib" / "llvm" / "amdgcn" / "bitcode", root / "amdgcn" / "bitcode") if p.is_dir()),
                   root / "amdgcn" / "bitcode")
    libs = [str(Path(d).parent) for d in dirs[1:]]
    os.environ.update({"HIP_PLATFORM": "amd", "HIP_COMPILER": "clang", "HIP_RUNTIME": "rocclr",
                       "ROCM_PATH": str(root), "HIP_PATH": str(root)})
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([str(root / "bin"), str(rocm_clang(root).parent), os.environ.get("PATH", "")])
    say(f"  compiling the strata-m3 engine for {', '.join(archs)} (HIP, ROCm {root.name}) - a few minutes ...")
    cfg = ["cmake", "-S", str(ROOT.parent / "engine"), "-B", str(build_dir),
           "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
           "-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_ENABLE_CUDA=OFF", "-DSTRATA_BUILD_TESTS=OFF",
           "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(archs),
           f"-DCMAKE_HIP_COMPILER={rocm_clang(root)}",
           f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root}",
           "-DCMAKE_PREFIX_PATH=" + ";".join([str(root), *libs]),
           # -w: the shared kernels emit hundreds of nodiscard / sign-compare / unused warnings under
           # clang; suppress them so a real compile error is not buried in the noise
           f"-DCMAKE_HIP_FLAGS=-w -isystem {root}/include --rocm-path={root} --rocm-device-lib-path={bitcode}"]
    _m3_run_build(cfg, build_dir, exe, "ROCm matches your driver")
    return exe


def _m3_run_build(cfg, build_dir, exe, toolkit_hint):
    """Run the cmake configure + ninja build live (no capture, no timeout) so the user sees the progress."""
    for cmd in (cfg, ["ninja", "-C", str(build_dir), "strata-m3"]):
        rc = subprocess.call(cmd)
        if rc != 0:
            fail(f"the strata-m3 engine build failed (exit {rc})",
                 "check that cmake, ninja and a C++ compiler are installed, and that " + toolkit_hint)
    if not exe.exists():
        fail("the build finished but strata-m3 is not where it should be", str(exe))
    ok(f"the strata-m3 engine is built ({exe})")


def _m3_slots(g, baseline_gb, margin_gb=0.8):
    """Expert-cache slots (32 MiB each) for card `g`: what its usable VRAM has left once the model's own
    footprint (`baseline_gb`) is paid for.  effective_vram_gb() is nvidia-smi's FREE memory, so a card another
    server already holds is not over-committed - the arena cudaMalloc would fail and the engine would die.
    0 means no expert cache on that card, which the engine serves (slower); it is not an error."""
    free = effective_vram_gb(g) - baseline_gb - margin_gb
    return max(0, min(256, int(free / 0.032)))


def _m3_ask_quant(models):
    say("  which quantization?")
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


def m3_wanted(a) -> bool:
    """Does this request mean MiniMax-M3.1-Flash? The family says it; a size name says it only when no other family
    claims that name - UD-Q2_K_XL and UD-Q3_K_XL are Unsloth's names that the qwen and Inkling-2-Mini tables use
    too, so `--family qwen --model UD-Q2_K_XL` is the qwen model, not strata-m3."""
    if a.family in M3_FAMILIES:
        return True
    if a.family or not a.model or a.model not in M3_FAMILIES["minimax-m3"]["models"]:
        return False
    others = {**OWN_PATH_FAMILIES, **HY4_FAMILIES, **INKLING_FAMILIES}
    return a.model not in MODELS and not any(a.model in sizes_of_family(f) for f in others.values())


def m3_setup(a) -> int:
    """MiniMax-M3.1-Flash: the self-contained strata-m3 path (see M3_FAMILIES)."""
    say("Strata - MiniMax-M3.1-Flash on a normal PC (a GPU + system RAM + CPU)")
    step(1, "checking your GPUs")
    cards = gpus()
    if not cards:                                     # no NVIDIA card: the AMD (HIP) path, from the kernel's KFD topology
        cards = amd_gpus()
    if not cards:
        fail("no supported GPU found; the strata-m3 engine needs an NVIDIA (CUDA) or AMD (HIP) card")
    # the strata-m3 engine's --gpus is a COUNT: it always uses the first N cards (indices 0..N-1), GPU 0 the main.
    # so the number asked for is what the engine will run, on cards 0..N-1.
    if a.gpus == "all" or a.gpus is None and a.gpu is None:
        n_want = len(cards)
    elif a.gpus:
        n_want = len([x for x in str(a.gpus).split(",") if x.strip()])
    else:
        n_want = 1
    n_want = max(1, min(n_want, len(cards)))
    by_index = {c["index"]: c for c in cards}
    chosen = [by_index[i] for i in range(n_want) if i in by_index]
    if not chosen:
        fail(f"none of the requested GPUs ({a.gpus or a.gpu}) are usable NVIDIA cards")
    for c in chosen:
        arch = c["arch"]
        label = arch if c.get("vendor") == "amd" else f"sm_{arch}"
        say(f"  GPU{c['index']}: {c['name']} ({c['vram_gb']:.0f} GB, {label})" + (" (main)" if c["index"] == 0 else ""))
    step(2, "choosing the quantization")
    models = M3_FAMILIES["minimax-m3"]["models"]
    quant = a.model if a.model in models else _m3_ask_quant(models)
    model = models[quant]
    say(f"  {quant} ({model['about']})")
    step(3, "finding the model files")
    data, _ = data_folder_for(a)
    models_dir = a.models_dir or str(data / "models")
    shards = _m3_gather_shards(quant, model, models_dir)
    # the tokenizer is read from the GGUF once into the repo pack (gitignored); the engine and the server read it from there
    tok_pack = ROOT.parent / "pack" / "minimax-m3"
    if not (tok_pack / "tokenizer" / "vocab.json").is_file():
        say("  extracting the tokenizer from the model ...")
        sys.path.insert(0, str(ROOT / "tools"))
        import strata_tokenizer
        strata_tokenizer.extract(shards[0], tok_pack)
        ok("the tokenizer is extracted")
    step(4, "building the strata-m3 engine")
    exe = _m3_build_engine(chosen, a)
    step(5, "sizing the expert caches to your VRAM")
    # What the model itself occupies on each card before any expert cache, measured on UD-Q2_K_XL: ~11.8 GB on
    # the main card (the quantised weights' VRAM-resident part + KV + scratch), ~9.2 GB on each helper (its share
    # of the F32 KV block pool).  Bigger quants use a little more; _m3_slots's margin absorbs it.
    M3_MAIN_BASELINE_GB, M3_HELPER_BASELINE_GB = 12.0, 9.5
    main_gpu = chosen[0]                                  # the engine's GPU 0: model weights + KV + the vexperts cache
    vexperts = _m3_slots(main_gpu, M3_MAIN_BASELINE_GB)
    helpers = chosen[1:]
    # every helper shares one --expslots count: size it to the SMALLEST helper so none runs out of VRAM
    expslots = min((_m3_slots(c, M3_HELPER_BASELINE_GB) for c in helpers), default=0) if helpers else 0
    # a card whose free memory does not even cover the model itself is not the cache's problem: say so, because
    # the run dies in the model load and the error ("vexp arena" / OOM) would otherwise not point at the tenant
    for g, need in [(main_gpu, M3_MAIN_BASELINE_GB)] + [(c, M3_HELPER_BASELINE_GB) for c in helpers]:
        if effective_vram_gb(g) < need:
            warn(f"GPU {g['index']} ({g['name']}) has only {effective_vram_gb(g):.1f} GB free and the model needs "
                 f"~{need:.1f} GB there: another process holds its memory (a desktop, a browser or a second "
                 f"server). Stop it first or strata-m3 will not start.")
    ctx = a.context or 8192
    say(f"  GPU{main_gpu['index']} (main): {vexperts} expert slots" +
        (f"; helpers: {expslots} slots each" if expslots else ""))
    say(f"  context: {ctx}")
    step(6, "writing the run config")
    cuda_home, _ = _m3_find_cuda()
    tag = f"minimax-m3-{quant.lower()}"
    cfg_path = home() / f"strata-{tag}.json"
    args = ["--model", str(shards[0]), "--quant", "--gpus", str(len(chosen)), "--vexperts", str(vexperts)]
    if expslots:
        args += ["--expslots", str(expslots)]
    args += ["--ctx", str(ctx)]
    cfg = {
        "exe": str(exe), "args": args, "cwd": str(ROOT.parent),
        "tokenizer": str(ROOT.parent / "pack" / "minimax-m3" / "tokenizer"),
        "model_name": f"minimax-m3.1-flash-{quant.lower()}",
        "log": str(home() / f"strata-{tag}.log"),
        "lib_dirs": ([str(cuda_home / "bin"), str(cuda_home / "lib64")] if cuda_home else []),
        "port": a.port or 8081,
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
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
    say("  loading the model (the first start takes a minute or two) ...")
    from strata_control import acquisition
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata",
           "--config", str(cfg_path), "--port", str(a.port or 8081)]
    return subprocess.call(cmd, env={**os.environ, acquisition.ENV: "1"})

