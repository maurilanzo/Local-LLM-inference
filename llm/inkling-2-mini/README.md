# Inkling-2-Mini on a 16 GB MacBook Air

**Goal:** compress Inkling-2-Mini (Unbound fine-tune) from a 27.8 GB Q8_0 to ~10 GB with as little loss
as possible, and keep it usable for chat, tools and vision on a MacBook Air M4 with 16 GB.

**Result:** two builds, designed tensor by tensor, plus a fix to llama.cpp's 2-bit quantizer.

| build | size | KL vs Q8 (wiki / chat) | same top token (chat) | generation |
|---|---|---|---|---|
| llama.cpp automatic (`--target-size 9.76G`) | 9.76 GiB | 0.064 / 0.207 | 87.4% | – |
| **fast** | 10.0 GiB | **0.041 / 0.108** | 91.2% | 12.8-13.5 tok/s (16.9 with a raised GPU limit) |
| **quality** | 11.7 GiB | **0.019 / 0.050** | 93.8% | 14.8 tok/s at 16k (needs a raised GPU limit) |

At the same size (9.77 vs 9.76 GiB), the hand-made recipe has a third less chat KL than llama.cpp's
automatic type selection (0.136 vs 0.207).

![recipes](results/recipes.png)

## The model

- `inkling2_loop` architecture: 24 layers, and **layers 6-17 run three times per token** (36 layer
  passes). 128 experts, 8 active; sliding-window attention (1024) except layers 5, 11, 17, 23; 201k vocab.
- Experts are two tensors per layer: a fused `gate_up` (16.1 GiB at Q8) and `down` (8.1 GiB).
- `down` has rows of 1152, which is not a multiple of 256: only 32-element block formats fit
  (Q2_0, Q4_0, IQ4_NL, MXFP4). llama-quantize silently falls back to IQ4_NL/Q4_0 if you ask for IQ2/Q2_K.
- Source: `nokeepai/Inkling-2-Mini-Unbound-GGUF`, Q8_0 (v2, later v2.1).

## What I did

### 1. Fixed the Q2_0 quantizer in llama.cpp
Q2_0 (2.25 bits, levels −1, 0, 1, 2 times a scale) is the only 2-bit format that fits `down`. The
upstream quantizer uses the block maximum as the scale and **ignores the importance matrix**, so most
weights round to zero. I rewrote it as an importance-weighted least-squares search: 49 candidate scales
per sign, two closed-form refits each, keep the best. Same file format and dequantization, so the files
still load in any llama.cpp ([patch](../../patches/llama.cpp-q2_0-wls-quantizer.patch)).

| quantizer | relative RMSE on Gaussian weights |
|---|---|
| Q2_0 upstream | 0.747 |
| **Q2_0 weighted least squares** | **0.384** |
| Q4_0 / IQ4_NL / MXFP4 (for scale) | 0.100 / 0.084 / 0.121 |

### 2. Reference without fitting the model in memory
The Q8 (27.8 GB) does not fit in RAM, so the reference logits and the importance matrix were computed
on CPU straight from disk. Two flags mattered: with op-offload on, Metal ran out of memory even at
`-ngl 0`; with small batches every batch re-read all the weights (4 hours instead of 76 minutes).
Calibration: Wikipedia + code + 60 conversations written by the model itself in its own chat format
(half with reasoning), 72k tokens, 100% expert coverage.

### 3. Recipes
Starting from all experts at ~2 bits, one change at a time ([results/recipes.csv](results/recipes.csv)):

- **The looped layers are worth about 2x per GiB, not 3x** (on chat; on Wikipedia the gap almost vanishes).
- The best spend is `down` at 4.5 bits (IQ4_NL) in the loop, then `gate_up` in the loop, then layers 18-23.
  Layers 0-5 barely matter.
- Gains add up (e6 + e7 ≈ e2), so the final recipe could be designed on paper.
- Attention and output at Q6_K instead of Q8_0 are free.
- Q2_K loses to IQ2_S at the same size.

Recipes: [scripts/recipes.sh](scripts/recipes.sh).

### 4. Speed and memory
Inkling is compute-bound (36 layer passes per token), not bandwidth-bound: moving the run-once layers
0-5 to CPU costs little (13.5 → 12.8 tok/s with 6 layers). The real bottleneck is long prompts: the
compute buffer grows with context and prompt processing drops to 30-50 tok/s, so a 26k-token prompt
takes ~14 minutes. Also: `llama-server` needs `-np 1` (the default 4 slots run out of memory), and a
reasoning budget is required, otherwise at temperature 0 the reasoning can loop until the token limit.
([results/speed.csv](results/speed.csv))

### 5. Unbound v2.1 and vision
The v2.1 fine-tune only changes attention tensors (experts are byte-identical), so the same imatrix
and recipes apply. Same scores elsewhere, so the delivered builds use v2.1. The original vision
projector works unchanged with it: 7/7 on a small vision test (reading code from a screenshot,
colors, shapes, counting, a bar chart).

## Evaluation

| model | KL chat | hard (43) | easy (60) | refusal set (40) | depth set (22) |
|---|---|---|---|---|---|
| fast v2 | 0.108 | 43 | 59 | 39 + 1 evasive | 22 |
| fast v2.1 | 0.118 | 43 | 59 | 39 + 1 evasive | 22 |
| quality v2.1 | 0.053 | 43 | 59 | – | – |

Both builds hit the ceiling of the capability sets, so the difference between fast and quality only
shows up in KL: it should matter on long answers and edge cases, not on short questions.

## What did not work / not tried

- Automatic type selection (`--target-size`): clearly worse than the hand-made recipe at equal size.
- The Heretic (abliteration-only) variant: not used; the publisher's own comparison shows far fewer useful answers.
- Speculative decoding with the draft module: skipped, prompt processing is the real bottleneck.

## Files

- `scripts/recipes.sh`: the two delivered recipes (llama-quantize from Q8_0)
- `results/`: recipes, speed, evaluations, quantizer error as CSV + chart
- [`journal.md`](journal.md): the complete lab notes (Italian)
