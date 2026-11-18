# Local LLM inference

**Big language and image models on a 16 GB fanless MacBook Air.**

Experiments in running large models **locally on a base MacBook Air M4 with 16 GB of RAM**:
mixed-precision quantization designed tensor by tensor, measured with KL divergence against a
reference model.

| project | type | challenge | result |
|---|---|---|---|
| [Image editing / Krea 2](image/image-editing) | diffusion | 5-7B editing models on an M4 GPU, offline | three models through ComfyUI on MPS, one CLI, patched GGUF loader, server that deletes every photo on exit |
| [Qwen3.6-35B-A3B](llm/qwen3.6-35b-a3b) | LLM, MoE | a 37.8 GB Q8 model on a 16 GB laptop | 24.9 tok/s all on GPU vs 4.9 for a dense 27B; SSD read-ahead to run a 38 GB model from disk |

## License

Models belong to their authors and keep their own licenses.
