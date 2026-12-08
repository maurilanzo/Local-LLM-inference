# Local LLM inference

**Big language and image models on a 16 GB fanless MacBook Air.**

Experiments in running large language and image models **locally on a base MacBook Air M4 with 16 GB
of RAM**: mixed-precision quantization designed tensor by tensor, measured with KL divergence, plus
custom Metal kernels and fixes to llama.cpp where the profiler pointed.

| project | type | challenge | result |
|---|---|---|---|
| [**Qwen4-35B-A3B**](llm/qwen4-35b-a3b) | LLM, MoE | 55B parameters (with n-gram table) in a ~10.9 GB GPU budget | **33.6 tok/s** all on GPU (published 2-bit file: 27.5) and closer to the reference; two new Metal kernels |
| [**Inkling-2-Mini**](llm/inkling-2-mini) | LLM, MoE with looped layers | 27.8 GB Q8 → 10 GB without breaking chat | chat KL 0.108 at 10 GiB (llama.cpp automatic selection at 9.76 GiB: 0.207); fixed llama.cpp's 2-bit Q2_0 quantizer (error 0.75 → 0.38) |
| [**Image editing / Krea 2**](image/image-editing) | diffusion | 5-7B editing models on an M4 GPU, offline | three models through ComfyUI on MPS, one CLI, patched GGUF loader, server that deletes every photo on exit |
| [Qwen3.6-35B-A3B](llm/qwen3.6-35b-a3b) | LLM, MoE (first project) | the method's first iteration | 24.9 tok/s all on GPU vs 4.9 for a dense 27B; SSD read-ahead to run a 38 GB model from disk |

<p align="center"><img src="llm/qwen4-35b-a3b/results/quality_vs_size.png" width="720" alt="Qwen4 quality vs size"></p>

## Highlights

- **Kernel work**: profiled every op of a token on the GPU (new `GGML_METAL_PROFILE` mode), found a
  Q8_0 mat-vec using 1 of 4 simdgroups, wrote a dedicated kernel: 50.2 → 17.5 µs, +10% end to end.
  Found that IQ2_XXS decoding is ALU-bound, not memory-bound, and optimized it.
- **Quantization research**: per-layer and per-tensor sensitivity sweeps; recipes that beat both the
  published files and llama.cpp's automatic type selection; a weighted least-squares quantizer for Q2_0.
- **Measurement discipline**: KL divergence against a reference on held-out text, interleaved speed
  runs against thermal drift, auto-graded capability sets with computed answer keys, behaviour checks.
- **Systems tricks for 16 GB**: shared mmap'd tensors via hard links, tensor-level mixing in seconds
  instead of re-quantizing, a read-ahead prefetcher that made a 38 GB model usable from disk (9x).
- **Negative results kept**: speculative decoding (3 kinds), expert pruning, IQ1_M, new imatrix, kernel
  variants that lost. Each is measured and explained.

## Repository layout

```
docs/          hardware limits, how things were measured, lessons learned
llm/<model>/   README (goal, results, what worked and what did not), scripts/, results/ (CSV + charts),
               journal.md (complete lab notes, Italian)
image/         image editing: CLI, ComfyUI setup, timings
tools/         shared: GGUF tensor mixing/extraction, KL and capability evaluation, chart generation
patches/       changes to llama.cpp and ComfyUI-GGUF, with the upstream commit each applies to
```

Start with [docs/methodology.md](docs/methodology.md) and the [Qwen4 write-up](llm/qwen4-35b-a3b).

## Setup

- llama.cpp built from source with the [patches](patches) (Metal backend), Python 3.10+ with `gguf`,
  `numpy`, `matplotlib` (`pip install -r requirements.txt`).
- Model weights are not included: each README names the source model; recipes rebuild the variants.
- `python3 tools/make_charts.py` regenerates every chart from the CSVs.


## License

Patches to upstream projects follow those projects' licenses. Models belong to their authors and keep
their own licenses.
