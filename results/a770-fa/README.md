# Arc A770 measurement notes

The [candidate](../llama-flash-attn-a770.patch) and the [diagnostic build](diagnostic.patch) are separate diffs against [cc69a1f76](https://github.com/ggml-org/llama.cpp/commit/cc69a1f76b9990880a6cd7e06e0390260d1f74ab). Apply each to its own clean checkout. The candidate contains a Vulkan dispatch change and one additional backend case. Only the diagnostic diff adds environment switches.

## Inputs

| Input | SHA-256 |
| --- | --- |
| [Qwen2.5-3B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf) | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` |
| [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf) | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| [WikiText-2](https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip), extracted `wiki.test.raw` | `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08` |
| Mixed Chinese, English and code generated with [make_input.py](make_input.py) | `1e3f2b540eff8b324aba85ace5b3eea796179d23c9228cf91428d71b2510c824` |

The models have 16 query heads with 2 and 8 K/V heads respectively. Both use 128-wide heads and FP16 K/V caches. The weight quantization differs from the cache format.

## Build

Use a VS 2022 x64 developer shell with Vulkan SDK headers 1.4.370, Ninja and CMake. The compiler was MSVC 19.42. Both release builds use the standard ternary operator rules to preserve array references. The local build labels identify the tested snapshots. The source revision and diff above identify the code.

```powershell
$env:CL = '/utf-8 /Zc:ternary'
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF -DGGML_RPC=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build --target llama-bench llama-perplexity test-backend-ops -j 5
```

## Clean A/B

Use the same model path for both binaries. Start with no `GGML_*`, `LLAMA_*`, `ARC_TEST_*` or Vulkan validation overrides. Run stock, candidate, candidate, stock in separate processes, then one stock process with `-fa 0`. Repeat for the second model. No logger was active during throughput measurements.

```powershell
.\build\bin\llama-bench.exe -m $model -fa 1 -p 512,2048 -n 128 -d 0,4096 -b 2048 -ub 512 -r 3 --delay 1 -o json
.\build\bin\llama-bench.exe -m $model -fa 1 -p 512 -n 0 -d 1024,1536,1792,2048 -b 2048 -ub 512 -r 3 --delay 1 -o json
```

The second command probes the transition and runs with FA enabled in both builds. [Throughput samples](throughput.csv) include elapsed nanoseconds. For each task, divide its token count by each sample duration, then average the six rates per build. `depth` counts tokens already in the cache at the start of a measurement. A 512-row prefill at depth 4096 ends at KV 4608. The gate uses the backend KV dimension, which can include padding.

Run CPU comparisons and Vulkan validation separately from speed tests. Put the SDK validation manifest in `VK_LAYER_PATH` if the SDK is portable.

```powershell
$env:VK_INSTANCE_LAYERS = 'VK_LAYER_KHRONOS_validation'
$env:VK_LOADER_DEBUG = 'layer'
.\build\bin\test-backend-ops.exe test -b Vulkan0 -o FLASH_ATTN_EXT -p 'hsk=128,hsv=128,nh=2,nr23=\[8,1\],kv=4608,nb=512,mask=1'
.\build\bin\test-backend-ops.exe test -b Vulkan0 -o FLASH_ATTN_EXT
```

Use a separate shell without validation overrides to write `stock.kld` and `candidate.kld` from the respective binaries. Keep each model and corpus in a different output directory. Compare the hashes. These files contain tokens and 16-bit encoded log probabilities for the scored positions. Equality at that precision does not guarantee bitwise equality of the original float logits.

```powershell
.\build\bin\llama-perplexity.exe -m $model -f wiki.test.raw -c 4096 -b 2048 -ub 512 -ngl all -fa on --chunks 4 --kl-divergence-base $outFile
Get-FileHash -Algorithm SHA256 -LiteralPath $outFile
```

For the mixed fixture, run `python make_input.py` in a new directory and substitute `-f probe.txt -c 4608 --chunks 1`. The scored positions are the second half of each window except the last position.

## Isolating the cause

The diagnostic executable uses the same three MSVC array-reference compatibility edits in all variants. To reproduce that build, set the compiler environment to `$env:CL = '/utf-8'` with MSVC 19.42 before configuring. These edits affect DMMV macro expressions. Neither release build contains those edits. The diagnostic diff also records KL outliers and adds test shapes without relaxing any numerical tolerances.

| Mode | Workgroup | Rows | Cols | Row split | D split | K/V staging |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 128 | 8 | 32 | 8 | 8 | 0 |
| stage | 128 | 8 | 32 | 8 | 8 | 1 |
| tile | 128 | 8 | 16 | 8 | 8 | 0 |
| both | 128 | 8 | 16 | 8 | 8 | 1 |
| wide | 256 | 8 | 16 | 8 | 16 | 1 |

Unset `ARC_TEST_MODE` for base. Set it to the listed mode for the others. With no scope override, the diagnostic gate targets 512 rows at KV 2048 through 6144 in steps of 512. [Alternating runs](diagnostic-bench.csv) used Qwen2.5, `-p 512 -n 0 -d 4096` and the same batch, repeat and delay settings as above. The second pass reverses the order.

For the [operator grid](operator-grid.csv), set `ARC_TEST_SCOPE=screen` and run each mode separately. This deliberately includes short, unmasked and other out-of-scope shapes. Test masks are generated by the backend test harness. The production guard is narrower.

```powershell
$env:ARC_TEST_SCOPE = 'screen'
$shape = 'hsk=128,hsv=128,nh=(2,nr23=\[8,1\]|8,nr23=\[2,1\]),kv=[0-9]+,nb=[0-9]+,mask=[01],sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,2,1,3\]'
.\build\bin\test-backend-ops.exe perf -b Vulkan0 -o FLASH_ATTN_EXT -p $shape
```

The [per-operator profile](profile.csv) uses a separate process for each model and variant. It contains both the initial warmup and the timed pass from a single profiled invocation. Use it to inspect dispatch costs only. The diagnostic switches and logger add overhead.

```powershell
$env:ARC_TEST_SCOPE = 'screen'
$env:ARC_TEST_TRACE = '1'
$env:GGML_VK_PERF_LOGGER = '1'
.\build\bin\llama-bench.exe -m $model -fa 1 -p 8192 -n 0 -d 0 -b 2048 -ub 512 -r 1 --delay 1 -o json -v 2> profile.log
```

For the [distribution comparisons](quality.csv), clear the scope, trace and timing variables. Use the perplexity command above to write a reference, then repeat with `--kl-divergence` and the same reference file. The `synth` and `wiki4` groups use stock Vulkan FA as the reference. The `cpu46` group uses the mixed fixture with `-ngl 0 -fa off --device none --no-op-offload` for the reference, then Vulkan for each comparison. `off` means Vulkan without FA. Use `ARC_TEST_POSITIONS=1` to record individual KL values above 0.001. Positions are zero-based within each window. Compare each mode with its own reference self-check where available, since the reference format has finite precision.

## Independent repetitions

[Additional timings](confirmation.csv) are separate from the original ABBA table. Run the pp2048 command with the Qwen2.5 model in candidate, stock, stock, candidate order. Run the pp8192 command once per process in stock, candidate, candidate, stock order with each model.

```powershell
.\build\bin\llama-bench.exe -m $model -fa 1 -p 2048 -n 0 -d 4096 -b 2048 -ub 512 -r 5 --delay 1 -o json
.\build\bin\llama-bench.exe -m $model -fa 1 -p 8192 -n 0 -d 0 -b 2048 -ub 512 -r 3 --delay 1 -o json
```

## Verification details

The [checks](checks.csv) distinguish three groups.

- `guard-*` used the diagnostic build with the expanded correctness cases. Base and both used the default scope. Stage and tile used `ARC_TEST_SCOPE=aligned`.
- `fin-*` used the clean candidate. The small check selects the added 4608 case. The full run uses the entire FLASH_ATTN_EXT suite and reports the CPU comparisons.
- `actual-*` used the expanded backend test executable with each clean Vulkan DLL. The same two libraries produced the [guard measurements](guard-grid.csv). Only the Vulkan DLL differed between the two test directories.

For the last group, build a third copy with just the expanded `attention.cpp` cases from the diagnostic diff. The release host implementation never sees diagnostic switches. Use the matching build options and source revision. Copy the resulting test directory twice, then place the clean stock and clean candidate `ggml-vulkan.dll` in their respective copies.

```powershell
git apply --include=tests/test-backend-ops/attention.cpp ../vk-evolve/results/a770-fa/diagnostic.patch
```

To run the 53 directed checks with the validation settings from the clean A/B section, use this filter. To run the separate 38-shape performance pass in each directory, use the earlier `perf` command with `$shape` and no validation overrides.

```powershell
$cases = 'hsk=128,hsv=128,nh=(2,nr23=\[8,1\]|8,nr23=\[2,1\]),kv=[0-9]+,nb=512,|hsk=128,hsv=128,nh=2,nr23=\[8,1\],kv=4608,nb=(1|64|128|256|384|511|513|1024),'
.\build\bin\test-backend-ops.exe test -b Vulkan0 -o FLASH_ATTN_EXT -p $cases
```

The support check is separate from execution. Compare its `supported` column with the actual test outcomes before counting passes.

```powershell
.\build\bin\test-backend-ops.exe support -b Vulkan0 -o FLASH_ATTN_EXT --output csv
```
