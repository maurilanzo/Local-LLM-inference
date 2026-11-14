# Qwen3.6-35B-A3B on a 16 GB MacBook Air (first project)

The project where the method used everywhere else in this repo was worked out. Inspired by
[ds4 / DwarfStar](https://github.com/antirez/ds4): compress the experts (93% of the weights) hard,
keep everything else at high precision, and care about where every byte lives.

| build | size | experts | where it runs | generation | prompt | KL chat | KL wiki/code |
|---|---|---|---|---|---|---|---|
| **fast** | 9.8 GiB | IQ2_XXS (layers 9-15 IQ2_S) | all on GPU | 24.9 tok/s | 247 tok/s | 0.122 | 0.337 |
| **quality** | 11.4 GiB | IQ2_S | GPU, 7 expert layers on CPU | 17.4 tok/s | 141 tok/s | 0.076 | 0.233 |
| for scale: a dense 27B at IQ2_M | 10.3 GiB | – | all on GPU | 4.9 tok/s | | | |

Source: `Huihui-Qwen3.6-35B-A3B-abliterated`, Q8_0 (37.8 GB). Both builds: non-expert tensors at
Q5, MTP head removed, 16k context with 8-bit KV cache (the fast build also handles 32k).

## Findings

| idea | result |
|---|---|
| Everything on GPU instead of a CPU/GPU split | **doubles the speed**: the decision that matters most |
| Non-expert tensors at Q5/Q6 instead of Q8 | almost free (+0.002 / +0.009 KL), frees 0.6-0.8 GiB |
| More bits for `down` than gate/up (the ds4 recipe) | no advantage on this model: the three tensors are equivalent |
| IQ2_S instead of Q2_K | slightly better and smaller |
| Per-layer bit allocation | small gain: sensitivity is almost flat (a bit higher in layers 8-23) |
| Calibration text in chat format | small but consistent gain (2-4%) |
| Pruning rarely used experts | **rejected**: works only on the calibration domain, breaks on chat |
| MTP speculative decoding | **rejected**: no speed gain |
| Streaming a model bigger than RAM from disk | rejected for chat: every missing expert costs milliseconds |

**Running a 37.8 GB Q8 on 16 GB** to compute references took three fixes: 2048-token micro-batches
(one pass covers 4 chunks: 600 → 217 s), `--no-repack` (otherwise llama.cpp copies the weights into
anonymous memory: 30 GB of swap), and a synchronized read-ahead prefetcher, because mmap page faults at
16 KB read ~150 MB/s from a disk that does 2300 (→ **64 s** per pass, 9x faster overall).

**Honest limits:** at 2-2.5 bits per weight the model stays degraded: in one test it wrote a correct
function with a wrong identifier in one line and an invented example output. Code and facts need checking.

Lab notes (Italian): [`journal.md`](journal.md).
