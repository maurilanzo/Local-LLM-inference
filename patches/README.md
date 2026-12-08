# Patches to upstream projects

Each patch applies with `git apply` to the upstream commit listed (verified with `git apply --check`).

| patch | project @ commit | what it does |
|---|---|---|
| [llama.cpp-metal-matvec-kernels.patch](llama.cpp-metal-matvec-kernels.patch) | llama.cpp @ `59b7165` | New Metal kernel for Q8_0 mat-vec with short rows (K = 256: 50.2 → 17.5 µs); faster IQ2_XXS mat-vec (half4 codebook in threadgroup memory, vector `select` for signs, 16 rows per simdgroup). Off with `GGML_Q8S_OFF=1`. |
| [llama.cpp-metal-op-profiler.patch](llama.cpp-metal-op-profiler.patch) | llama.cpp @ `59b7165` | `GGML_METAL_PROFILE=1`: every node in its own command buffer, GPU time per op type and tensor printed at exit. No cost when off. |
| [llama.cpp-qwen4-perf-cases.patch](llama.cpp-qwen4-perf-cases.patch) | llama.cpp @ `59b7165` | `test-backend-ops` perf cases with Qwen4's real decode shapes (dense and MUL_MAT_ID). |
| [llama.cpp-perplexity-parse-special.patch](llama.cpp-perplexity-parse-special.patch) | llama.cpp @ `59b7165` | Lets `llama-perplexity` honour `--parse-special`, needed to measure KL on chat-formatted text. |
| [llama.cpp-q2_0-wls-quantizer.patch](llama.cpp-q2_0-wls-quantizer.patch) | llama.cpp @ `c212d25` | Importance-weighted least-squares Q2_0 quantizer (relative error 0.747 → 0.384). Same format. `GGML_Q2_0_REF=1` restores the original. |
| [comfyui-gguf-newer-archs.patch](comfyui-gguf-newer-archs.patch) | ComfyUI-GGUF @ `6ea2651` | Loads GGUF diffusion models newer than the loader (Qwen-Image 2.1, FLUX 3, Krea 2) by deferring to ComfyUI's model detection. |

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 59b7165
git apply ../patches/llama.cpp-metal-matvec-kernels.patch
cmake -B build -DLLAMA_BUILD_TESTS=ON && cmake --build build -j --config Release
./build/bin/test-backend-ops test -b MTL0 -o MUL_MAT     # correctness against the CPU backend
```
