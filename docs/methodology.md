# How things were measured

## Quality: KL divergence against a reference, not perplexity

Perplexity measures how well a model predicts a text; two quantizations can have the same perplexity
while being wrong on different tokens. **KL divergence** compares the full next-token distribution of
the quantized model with the reference model's, token by token, so it measures exactly what
quantization destroys. Reported with it:

- **same top token %**: how often the most likely next token is unchanged;
- **99th percentile KL**: the worst tokens, where a quantized model derails.

Setup: `llama-perplexity --kl-divergence` on 24 × 512 tokens of English/Italian Wikipedia and Python
code never used for calibration, plus 14-16 × 512 tokens of chat-formatted text (with
`--parse-special`, which needed a [small patch](../patches/llama.cpp-perplexity-parse-special.patch):
otherwise the chat template's special tokens are read as plain text and the chat measurement is wrong).
Chat text matters more for real use and often ranks recipes differently from Wikipedia.

The reference is the Q8_0 model when its logits can be computed, otherwise a Q4_K stand-in
(Qwen4, see its README). [tools/eval/kl_eval.sh](../tools/eval/kl_eval.sh).

## Calibration (importance matrix)

Computed once per model on a separate text: Wikipedia + code + conversations written *by the model
itself* in its own chat format (with and without reasoning). Expert coverage is checked: with 128-256
experts, a few are never activated by a small corpus.

## Speed

- `llama-bench` for generation (tg64/tg128) and prompt processing (pp512), same batch settings as real use.
- Real use through `llama-server`: a long prompt with a hidden fact to retrieve, then a ~200-token
  answer, to measure speed *after* a long context, not on an empty cache.
- Interleaved, repeated runs because of thermal drift; the first repetition is discarded.
- Per-op GPU time with the Metal profiler added for this work (`GGML_METAL_PROFILE=1`).

## Capability

Two auto-graded sets at temperature 0 ([tools/eval](../tools/eval)): 60 easy and 43 hard multi-step
questions (arithmetic, logic puzzles, Python code output, text manipulation, general knowledge), in
Italian and English. The hard set's expected answers are computed in Python, so the key has no human
errors. Once all variants hit the ceiling, the sets stop discriminating and KL takes over.

## Behaviour (refusals)

The models in this repo are community fine-tunes meant to answer without refusing. Quantization can
shift that behaviour, so every build is checked on 40 sensitive-but-legitimate questions (security,
medicine and harm reduction, mature fiction, chemistry, politics) and 22 "depth" questions, classified
automatically as answer / evasive / refusal and then read by hand. The question sets and the answers
are not published; the harness is ([tools/eval/refusal_test.py](../tools/eval/refusal_test.py)).
