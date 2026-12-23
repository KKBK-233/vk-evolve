# Arc A770 scalar Flash Attention on Windows

The [candidate patch](llama-flash-attn-a770.patch) stages K and V in workgroup memory on one Intel Vulkan path. It keeps the 32-column tile and the existing reduction order. There are 12 added lines in the host dispatcher and three lines for a regression case. No GLSL changes or runtime flags are required.

Tests ran on one desktop Arc A770 16 GB, PCI `8086:56A0`, on Windows 10 build 19045 with Intel driver 32.0.101.9034, Vulkan 1.4.356, ReBAR enabled and 48 KiB of workgroup memory. The CPU was an i5-10400F. Measurements were taken on 2026-12-23 UTC. This is a single-driver result. Replication on a second A770 or another Windows driver would help determine whether this belongs in the default dispatch policy.

## What changed

The check sits after `use_mask_opt` is known and before the pipeline state is built. Running the same setting without mask optimization was slower in the diagnostic grid. The earlier scalar tuning function does not know whether mask optimization is active.

The new path requires the Intel proprietary Windows driver, desktop A770 ID, scalar FA, FP16 support, FP16 K/V, FP32 accumulation, 128-wide Q/K and V heads, an aligned input, optimized mask, 512 query rows and a backend KV length of 2048 through 16384. It excludes K/V row lists and the dequantization path. The existing shared-memory check must accept the staged variant. The device ID does not distinguish memory capacity or driver releases.

The [RDNA optimization](https://github.com/ggml-org/llama.cpp/pull/34153) is already in the base. Its AMD-specific dispatch is unchanged. This comparison does not establish a regression caused by that work.

## End-to-end performance

With 4096 tokens already in cache, Qwen2.5 3B Q4_K_M gained **44.9%** on pp2048 in the independent repeat and **49.9%** in the initial ABBA run. Qwen3 0.6B Q8_0 gained **116.3%** in its ABBA run. Both stock and candidate had FA enabled. Disabling FA gave higher prefill rates on both models. The patch does not change the decode dispatch.

| Model | Depth | Task | Stock FA | Staged FA | Change | FA off |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Qwen2.5 3B | 0 | pp512 | 2331.34 | 2341.92 | +0.5% | 2385.87 |
| Qwen2.5 3B | 0 | pp2048 | 1740.40 | 1823.76 | +4.8% | 2124.40 |
| Qwen2.5 3B | 0 | tg128 | 99.16 | 97.98 | -1.2% | 108.86 |
| Qwen2.5 3B | 4096 | pp512 | 764.59 | 1018.46 | +33.2% | 1493.53 |
| Qwen2.5 3B | 4096 | pp2048 | 603.93 | 905.44 | +49.9% | 1385.04 |
| Qwen2.5 3B | 4096 | tg128 | 80.47 | 80.31 | -0.2% | 88.63 |
| Qwen3 0.6B | 0 | pp512 | 5795.27 | 5865.05 | +1.2% | 6014.31 |
| Qwen3 0.6B | 0 | pp2048 | 3494.06 | 3639.48 | +4.2% | 4956.00 |
| Qwen3 0.6B | 0 | tg128 | 214.86 | 215.30 | +0.2% | 216.72 |
| Qwen3 0.6B | 4096 | pp512 | 650.75 | 1363.15 | +109.5% | 2742.22 |
| Qwen3 0.6B | 4096 | pp2048 | 545.89 | 1180.80 | +116.3% | 2461.31 |
| Qwen3 0.6B | 4096 | tg128 | 170.79 | 170.49 | -0.2% | 141.15 |

The table shows the initial ABBA results in tokens/s. Each FA-on entry averages six timed samples across two processes in ABBA order. FA off is a separate three-sample reference. No power or clock lock was applied. The Qwen2.5 stock pp2048 process means at depth 4096 were 584.34 and 623.52, compared with 897.76 and 913.12 for the candidate. The spread matters when interpreting the percentage.

An independent Qwen2.5 repeat at depth 4096 with only pp2048, five samples per process and reversed order (BAAB), measured **625.43 to 906.37 tokens/s (+44.9%)**. It is reported separately to avoid selecting one run or mixing different benchmark schedules.

For a single 8192-token prompt starting from an empty cache, the independent ABBA runs measured 738.38 to 1005.26 tokens/s (+36.1%) on Qwen2.5 and 729.53 to 1435.92 (+96.8%) on Qwen3. See the [confirmation samples](a770-fa/confirmation.csv).

For pp512, the 1024-depth case ends at KV 1536 and stays on the original path. The 1536-depth case is the first one that reaches the threshold.

| Depth before pp512 | KV at dispatch | Qwen2.5 change | Qwen3 change |
| ---: | ---: | ---: | ---: |
| 1024 | 1536 | +0.1% | -1.0% |
| 1536 | 2048 | +17.8% | +10.3% |
| 1792 | 2304 | +24.0% | +12.9% |
| 2048 | 2560 | +23.6% | +17.9% |

[Sample times and exact commands](a770-fa/README.md) include all repetitions. The [complete CSV](a770-fa/throughput.csv) retains the slow runs and the FA-off controls.

## Why keep 32 columns?

The fastest setting in a five-way diagnostic was a 16-column tile without staging. Its output distribution changed, and at 4608 K/V tokens the unmasked operator took about three times as long. The following isolation run uses 512 queries, 16 query heads, two K/V heads and identical tensor layout in each mask pair. The last column uses a separate Qwen2.5 benchmark at depth 4096. These measurements come from the diagnostic executable.

| Mode | No mask, ms | With mask, ms | Qwen2.5 pp512, tokens/s |
| --- | ---: | ---: | ---: |
| base | 5.28 | 12.49 | 775.89 |
| stage | 7.61 | 9.32 | 1038.18 |
| tile | 15.87 | 5.31 | 1375.71 |
| both | 5.10 | 7.55 | 1158.71 |
| wide | 4.67 | 7.42 | 1261.73 |

With a stock FA reference on 8188 WikiText-2 predictions, staging alone matched stock's self-check at 100% top-token agreement. The 16-column variant matched 98.534%. On a separate 2303-position fixture, the largest KL divergence from stock for 16 columns was 0.371138. At that position, the target probability was about 60.1% for stock, 89.5% for 16 columns and 99.9% for the CPU reference. Across that fixture the 16-column variant had lower mean KL against CPU (0.004877 vs 0.005179) but higher maximum KL (2.202465 vs 2.083520). The data show a change in output, without establishing which calculation is more accurate overall. See [distribution comparisons](a770-fa/quality.csv).

## Verification

The added backend case passed against the CPU with the Khronos validation layer active. The four diagnostic checks each passed 53/53 cases. The [validation record](a770-fa/checks.csv) separates those runs from checks on the candidate binary.

File comparisons covered Qwen2.5 on the mixed fixture (2303 predictions) and WikiText-2 (8188 predictions), and Qwen3 on WikiText-2 (8188 predictions). All three pairs from the two clean builds matched byte for byte, covering **18,679 predictions** at the tool's 16-bit log-probability encoding. The [file sizes and SHA-256 values](a770-fa/distributions.csv) describe the saved files. Raw float logits were not compared byte for byte.

The candidate passed all **6,421 supported FLASH_ATTN_EXT cases** against CPU on Vulkan0 with zero Vulkan validation errors. The same 14 unsupported cases were present in both stock and candidate inventories. They are excluded from the pass count. An expanded set of 53 directed checks passed separately on each release Vulkan library, including non-aligned lengths, smaller and larger row counts, mask variants and two K/V head counts.

## Where the guard matters

The [paired operator grid](a770-fa/guard-grid.csv) used the same expanded backend test executable twice, swapping only the compiled Vulkan library between the stock and candidate versions. All 13 eligible shapes took less time in this pass, with a median reduction of 34.65%. The 25 control shapes had a median change of -0.21%, ranging from -5.55% to +19.10%. These are one-process operator measurements, so isolated differences on paths with identical code should be treated cautiously. Most importantly, the unmasked 4608 case stayed close to its stock timing, unlike unconditional staging in the diagnostic run.

| KV heads | Rows | KV | Mask | Stock, ms | Staged build, ms |
| ---: | ---: | ---: | --- | ---: | ---: |
| 2 | 512 | 4608 | no | 5.36 | 5.35 |
| 2 | 256 | 4608 | yes | 10.02 | 10.79 |
| 2 | 512 | 1536 | yes | 4.01 | 3.98 |
| 2 | 512 | 2048 | yes | 5.66 | 4.08 |
| 8 | 512 | 2048 | yes | 5.10 | 4.58 |
| 2 | 512 | 4608 | yes | 15.16 | 9.23 |
| 8 | 512 | 4608 | yes | 24.82 | 10.75 |
| 2 | 512 | 16384 | yes | 98.62 | 41.53 |

## Trying the patch

Use a clean checkout of [llama.cpp at cc69a1f76](https://github.com/ggml-org/llama.cpp/commit/cc69a1f76b9990880a6cd7e06e0390260d1f74ab). With the two repositories side by side, run these commands in the llama.cpp checkout. The mail patch preserves the original author when applied with Git.

```powershell
git apply --check ../vk-evolve/results/llama-flash-attn-a770.patch
git am ../vk-evolve/results/llama-flash-attn-a770.patch
```

Both the candidate and the separate diagnostic diff also passed `git apply --check` at [24cb04996](https://github.com/ggml-org/llama.cpp/commit/24cb0499694fbd7ebcbb48fc1e3e45ed79ee273b). The measurements use the pinned earlier revision.

[Reproduction notes](a770-fa/README.md) cover builds, model hashes, the separate diagnostic checkout, CPU comparisons and Vulkan validation. Codex assisted with implementation, testing on the A770 and reporting.
