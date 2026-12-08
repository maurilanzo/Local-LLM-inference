# Shared tools

| tool | what it does |
|---|---|
| `gguf_mix.py` | Build a GGUF by copying each tensor from a chosen source file (regex rules, last match wins). Variants in seconds, no re-quantization. Can write part 1 of a 2-part split. |
| `gguf_extract.py` | Keep only the tensors matching a regex (e.g. only experts of one quantization), optionally F32 → BF16. |
| `eval/kl_eval.sh` | KL divergence, 99th percentile, same-top-token % and PPL of a model against reference logits, as one TSV line. |
| `eval/capability_test.py` | 60 easy / 43 hard auto-graded questions against a running `llama-server`. |
| `eval/refusal_test.py` | Classifies replies as answer / evasive / refusal; the question sets are private, see `questions.example.jsonl` for the format. |
| `make_charts.py` | Regenerates every chart in the repo from the CSVs. |

The Python tools need the `gguf` package (`pip install gguf`) or `LLAMA_CPP_DIR` pointing to a llama.cpp
checkout. Typical flow:

```bash
llama-quantize --imatrix imatrix.gguf model-q8.gguf all-iq3.gguf IQ3_XXS          # once per type
python3 tools/gguf_extract.py all-iq3.gguf experts-iq3.gguf 'ffn_(gate|up|down)_exps'
python3 tools/gguf_mix.py try.gguf base.gguf 'blk\.(3[2-9])\.ffn_.*_exps=experts-iq3.gguf'
tools/eval/kl_eval.sh try.gguf ref/wiki.logits ref/wiki.txt
```
