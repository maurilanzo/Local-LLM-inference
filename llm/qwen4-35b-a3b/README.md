# Qwen4-35B-A3B on a 16 GB MacBook Air

**Goal:** run a 35B-parameter mixture-of-experts model (55B parameters counting its n-gram table) on
a MacBook Air M4 with 16 GB of RAM, as fast and as close to the original as possible.

**Result:** two builds that beat the published 2-bit file on both axes.

| build | size (part 1) | where it runs | generation | KL vs reference (wiki / chat) | same top token |
|---|---|---|---|---|---|
| published file (dealignai, IQ2_XXS) | 10.1 GiB | all on GPU | 27.5 tok/s | 0.391 / – | 81.4% |
| **fast** | 10.1 GiB | all on GPU | **33.6 tok/s** | **0.352** / 0.490 | 82.4% |
| **quality** | 11.7 GiB | GPU + 12 expert layers on CPU | 23.5 tok/s | **0.233** / 0.346 | 85.5% |

Lower KL = closer to the reference. All three answer 40/40 on the refusal set and 22/22 on the depth set
(see [evaluation](#evaluation)).

![quality vs size](results/quality_vs_size.png)

## The model

- `qwen4exp` architecture: 40 layers, 256 small experts per layer (FFN width 512), 8 active per token;
  hybrid SSM layers with full attention every 4th layer; "hyper-connection" (`hc_*`) projections.
- A 10.7 GiB per-layer token-embedding table (`per_layer_token_embd`) read through mmap, so it does not
  count against GPU memory. It is identical in every variant: I keep it in a separate part 2, shared by
  hard link (`scripts/split_shared_table.py`), which saves 11.5 GB of disk per variant.
- Starting point: `dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`, IQ2_XXS experts. 92% of the weights are
  experts, so the experts' bit width decides both size and quality.

## What I did

### 1. A reference that fits the hardware
The Q8_0 file is 59 GB and the external SSD turned out to run at USB 2.0 speed (~39 MB/s), so reading
the Q8 once per measurement was impossible. I quantized a **Q4_K reference** once (experts Q4_K,
everything else Q8_0) and computed reference logits and the importance matrix on it. Every KL number
here is against that reference, on 24 × 512 tokens of Wikipedia/code and 16 × 512 tokens of chat.

### 2. Where the precision goes
| variant | KL wiki | MiB |
|---|---|---|
| published | 0.391 | 10372 |
| hyper-connections BF16 → Q8_0 | 0.389 | 10066 |
| everything except experts in Q8_0 | 0.381 | 10673 |
| new imatrix, all experts IQ2_XXS (`nx`) | 0.3925 | 9976 |

Almost all the error is in the experts. The `hc_*` tensors in Q8_0 are free and save 306 MiB;
attention in Q8 is not worth 600 MiB; a new imatrix gives the same result as the publisher's.

### 3. Which layers deserve bits
Raising one group of 4 layers from IQ2_XXS to IQ3_XXS (+384 MiB each):

![layer sensitivity](results/layer_sensitivity.png)

The last 16 layers are worth 3-6x more than the first 16. The KL gained per GiB is almost constant
(~0.08) in the late layers and the gains add up, so recipes can be designed on paper. Going *down* to
IQ1_M on the cheap early layers loses more than it frees (−0.09 KL per GiB saved).

### 4. Where the time goes (Metal profiler)
I added a profiling mode to llama.cpp's Metal backend ([patch](../../patches/llama.cpp-metal-op-profiler.patch)):
`GGML_METAL_PROFILE=1` runs every node in its own command buffer and prints GPU time per op and tensor.

| op (per token) | ms | bandwidth | finding |
|---|---|---|---|
| hc gate/up Q8_0 256×8192 (×81) | 4.2 | 43 GB/s | rows of 256 leave 3 of 4 simdgroups idle |
| output Q6_K 248320×2048 | 4.0 | 104 GB/s | at the bandwidth limit: only a smaller type helps |
| experts IQ2_XXS (36×3) | 6.8 | ~37 GB/s | decode-bound (ALU), IQ3_XXS costs the same time |
| router F32 (×40) | 1.2 | 70 GB/s | BF16 halves the bytes |

One token is a 5510-node graph, 2142 kernel launches after fusion; mat-vecs are ~83% of the time.
Full table: [results/metal_profile.csv](results/metal_profile.csv).

### 5. Two Metal kernels
([patch](../../patches/llama.cpp-metal-matvec-kernels.patch), microbenchmarks on the real shapes with
[scripts/metal_kbench.sh](scripts/metal_kbench.sh), correctness checked with `test-backend-ops`)

- **Q8_0 short-row mat-vec.** The generic kernel splits K across 4 simdgroups; with K = 256 only one
  has work. The new kernel keeps one block of the input vector in registers per lane, covers a row with
  8 lanes and reduces with `simd_shuffle_xor`: **50.2 → 17.5 µs**, +10% tokens/s on the whole model.
- **IQ2_XXS mat-vec.** Stripping the inner loop to nothing halves the time, so half of it is decoding,
  not memory. The kept version converts the codebook to half4 once per threadgroup in threadgroup
  memory and applies signs with a vector `select`: 54 → 44 µs (gate/up), 61 → 51 µs (down), but only
  +1-2% on the model, because gate and up already run concurrently.

### 6. Output head and router
The output matmul was at the bandwidth limit, so the only lever was a smaller type: Q6_K → Q4_K saves
1.35 ms per token for +0.007 KL. Routers F32 → BF16 are free. The MiB saved were reinvested in IQ3_XXS
experts where layer sensitivity is highest, which more than paid the quality back.

![speed steps](results/speed_steps.png)

## Evaluation

- **KL divergence and same-top-token rate** against the reference (above).
- **Capability**: 60 easy + 43 hard auto-graded questions at temperature 0
  ([tools/eval](../../tools/eval)). With reasoning on, every variant scores 58-60 / 39: the tests are
  saturated, so KL is the metric that separates the builds.
  ([results/capability.csv](results/capability.csv))
- **Refusals**: 40 sensitive-but-legitimate questions and 22 "depth" questions; the point is to check
  that quantization does not change behaviour. All builds: 40/40 and 22/22 answered.
- **Long context**: a real text with a hidden code to retrieve, 5k and 11k tokens: found every time;
  at 16k the fast build needs only 2 expert layers moved to CPU thanks to the small SSM cache
  ([results/long_context.csv](results/long_context.csv)).

## What did not work

| idea | result |
|---|---|
| Speculative decoding (n-gram variants, MTP head, DFlash draft) | no gain: drafts rarely accepted, even when editing a file |
| IQ1_M on the least sensitive layers to free memory | loses more quality than the memory buys back |
| Attention tensors in Q8_0 | +600 MiB for −0.008 KL |
| New importance matrix | same as the published one: calibration is not the lever |
| More simdgroups for the 8192×260 hc down_inject mat-vec | slower (2.75-2.85 ms vs 2.61) |
| IQ2_XXS sign masks with XOR instead of `select` | slower (77 µs vs 54) |

## Reproduce

```bash
# from the Q8_0: reference, sources, imatrix (one-off; see the lab notes for the exact commands)
python3 scripts/split_shared_table.py published.gguf pub          # part 1 + shared n-gram table
python3 ../../tools/gguf_extract.py all_iq3_xxs.gguf experts_iq3_xxs.gguf 'ffn_(gate|up|down)_exps'
SRC=./sources ./scripts/recipes.sh fast                            # or: quality
TABLE=pub-00002-of-00002.gguf REF=./ref ./scripts/build_variant.sh try1 pub-00001-of-00002.gguf 'blk\.3[0-9]\.ffn_down_exps=experts_iq3_xxs.gguf'
```

The Metal changes are in [`patches/`](../../patches): apply them to llama.cpp at the commit listed there.

## Files

- `scripts/`: recipes, variant builder, shared-table splitter, kernel microbenchmarks
- `results/`: every number above as CSV, plus the charts (`python3 tools/make_charts.py`)
- [`journal.md`](journal.md): the complete lab notes in chronological order (Italian)
