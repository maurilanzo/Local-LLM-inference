# Local LLM inference

**Big language models on a 16 GB fanless MacBook Air.**

Experiments in running large models **locally on a base MacBook Air M4 with 16 GB of RAM**:
mixed-precision quantization designed tensor by tensor, measured with KL divergence against a
reference model.

| project | type | challenge | result |
|---|---|---|---|
| [Qwen3.6-35B-A3B](llm/qwen3.6-35b-a3b) | LLM, MoE | a 37.8 GB Q8 model on a 16 GB laptop | 24.9 tok/s all on GPU vs 4.9 for a dense 27B; SSD read-ahead to run a 38 GB model from disk |

## License

Models belong to their authors and keep their own licenses.
