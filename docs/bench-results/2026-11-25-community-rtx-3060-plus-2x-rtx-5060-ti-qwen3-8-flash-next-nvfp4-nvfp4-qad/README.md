# Community benchmark on NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 5060 Ti + NVIDIA GeForce RTX 5060 Ti

Measured on 2026-11-25 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 5060 Ti + NVIDIA GeForce RTX 5060 Ti, 44 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2630 v2 @ 2.60GHz (12 cores, 24 threads); installed RAM: 247.6 GiB; storage: sda     SMC2208; sdb     SMC2208; sdc     SMC2208; nvme0n1 KBG40ZNS256G NVMe KIOXIA 256GB nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 620.70.10; CUDA (driver supports up to): 13.5
- Strata: project 0.1.68, commit not a git checkout; engine 0.1.68
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=50.78, pcie=gen3 x16, pstate=P2, temp_c=52.09
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=49.03, pcie=gen3 x8, pstate=P1, temp_c=45.11
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=78.09, pcie=gen3 x8, pstate=P1, temp_c=56.05
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-nvfp4-nvfp4-qad
- Context: 524288 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata --pack pack --native dense.gguf --native-dense-gguf dense.gguf --ple-gguf ple-nvfp4.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill auto --spec 4 --mtp rt --max-context 524288 --rope-scaling yarn --rope-scale 2 --kv int8 --ple-io ram --kv-resident 32768 --vision --pcie-frac 0.20 --spec-min-p 0.70 --adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 44.7 (39.5-53.7) | 1.01 (0.91-1.20) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 431.5 (428.1-433.6) | not measured | 9.35 (9.32-9.43) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 862.7 (856.2-866.0) | not measured | 18.66 (18.59-18.82) |
| agent session, follow-up turns | 14880 (14870-14883) at the last turn | see below | up to 64 | 3 | see below | 62.8 (50.9-78.8) | 9.09 (8.44-9.63) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.9 % (70.9-70.9); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13996 (13996-13997) new tokens of the files are read once); first turn (nothing cached) first token: 6.84 s (6.25-6.95). Corpus: `repo_docs` (2b296b05373b) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 98.1 | 6.255 | 23.4 |
| 1 | 4992 | 618 | 4374 | 457.1 | 9.635 | 50.9 |
| 2 | 6528 | 5055 | 1473 | 173.0 | 8.555 | 51.5 |
| 3 | 9825 | 6591 | 3234 | 353.0 | 9.208 | 60.1 |
| 4 | 11922 | 9888 | 2034 | 234.0 | 8.735 | 69.6 |
| 5 | 14870 | 11984 | 2886 | 321.4 | 9.025 | 52.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 300 s.
