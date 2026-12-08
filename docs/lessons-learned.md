# Lessons learned across projects

1. **Placement beats precision.** Fitting the whole model on the GPU doubled the speed of the first
   35B build; no quantization trick came close. Decide the memory budget first, then the recipe.
2. **Measure where the error is before spending bits.** In every MoE model here almost all the KL was in
   the experts; attention, output head and router could go to cheaper types for free or nearly free.
3. **Sensitivity is not uniform, and it is model-specific.** Qwen4's last 16 layers are worth 3-6x more
   than its first 16; Inkling's looped layers about 2x; Qwen3.6 was almost flat. One sweep per model
   (one group of layers at a time) is enough to design the recipe.
4. **Gains add up.** Per-tensor and per-layer improvements were close to additive in all three models,
   so recipes can be designed on paper and verified once.
5. **Hand-made recipes beat automatic selection** (Inkling: a third less chat KL than
   `llama-quantize --target-size` at the same size).
6. **Profile before optimizing kernels.** The two biggest wins came from the profiler: an op that used
   1 of 4 simdgroups (fixed with a new kernel, +10%) and an output head at the bandwidth limit (fixed
   with a smaller type). A kernel that was 20% faster in isolation gave only 1-2% end to end.
7. **Read the tools' source when numbers look wrong.** llama.cpp's Q2_0 quantizer ignored the importance
   matrix; perplexity ignored `--parse-special`; a capability grader missed answers on the next line.
   Each looked like a model problem first.
8. **Small benchmarks saturate.** Once all variants scored 59-60/60, only KL could tell them apart.
9. **Negative results are results.** Speculative decoding, expert pruning, IQ1_M, a new importance
   matrix: all measured, all rejected, all documented.
10. **Reproducibility is cheap if planned.** Quantize once per type, then build variants by copying
    tensors (`tools/gguf_mix.py`) in seconds; share identical tensors on disk with hard links.
