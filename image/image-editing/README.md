# Local image editing on a 16 GB MacBook Air

**Goal:** edit real photos with plain-language instructions ("change the sky to a sunset, keep
everything else identical") entirely offline, on the M4's GPU, with 5-7B diffusion models.

**Result:** three instruction-editing models running through ComfyUI on MPS, driven by one command-line
tool, with a server that never leaves localhost and deletes every photo when it stops.

| model | params | quant | steps | images per edit | time per image (1024 px) |
|---|---|---|---|---|---|
| **Krea 2 Turbo edit** (main) | – | Q4_K_M GGUF | 8 (turbo) | 1 | ~17 min (12 at 768 px) |
| Qwen-Image 2.1 Omni + 6-step LoRA | 7B | Q5_K_M GGUF | 6 | up to 10 | ~9 min |
| FLUX 3 Image Klein | 5.6B | Q5_K GGUF | 16 (distilled) | up to 10 | ~16 min |

![timings](results/timings.png)

## Why Krea 2 Turbo is the main model

- **One-image editing with strong identity preservation**: it is a community merge of the Krea 2 edit
  model with turbo, identity and skin-detail LoRAs fused in, so it keeps the same person across
  edits. That makes it the right tool for **batches**: one source photo, one prompt per line,
  a consistent subject across all outputs (`edit.py --batch`).
- **8 turbo steps at cfg 1**: no negative pass, so each step costs one forward pass instead of two.
- **Q4_K_M** keeps the diffusion transformer small enough to share 16 GB with the 4B text encoder and
  the VAE, with the models unloaded between jobs.
- At 768 px it runs at ~12 min per image, i.e. ~40 images in an unattended 8-hour batch.

## What I learned about speed

- The base M4 GPU does ~2.6 TFLOPS: on these models a step is almost all compute, so the real levers are
  **fewer steps** (turbo models, the 6-step LoRA on Qwen-Image) and **lower resolution**
  (`--res 768` ≈ half the time). Quantization is what makes the models fit in memory.
- **Reference images are expensive**: each one adds its tokens to every step. Downscaling references
  separately from the main photo (`--ref-res`, default 640 px) cut a one-reference edit from 24 to
  13 minutes; with many references use 384-512 px.
- **Swap kills it**: closing heavy apps matters more than any flag.

| Qwen-Image 2.1, 1024 px output, 6 steps | time |
|---|---|
| no reference | ~9 min (measured) |
| 1 reference at full resolution | ~24 min (measured) |
| 1 reference at 640 px | ~13 min (measured) |
| 3 references at 640 px | ~25 min (estimate) |
| 9 references at 384 px | ~25 min (estimate) |

## Engineering

- **`edit.py`**: builds each model's ComfyUI graph (following the model authors' workflows), uploads
  the images through ComfyUI's HTTP API, queues the job, polls for completion and saves the PNG.
  Pre-scales main image and references separately; reproducible seeds; batch mode with a per-batch log.
- **ComfyUI-GGUF patch** ([patches/comfyui-gguf-newer-archs.patch](../../patches/comfyui-gguf-newer-archs.patch)):
  the GGUF loader rejected architectures newer than itself. The patch registers them and, when detection
  fails, hands the tensors to ComfyUI's own model detection instead of aborting.
- **Memory**: `--disable-smart-memory` (unload after every job), `--reserve-vram 1.5`,
  `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` so MPS can use all unified memory.
- **Privacy by design**: the server listens only on `127.0.0.1`, starts with `--offline
  --disable-partner-nodes` and Hugging Face offline mode, and a trap on exit deletes every input copy,
  intermediate and result (`scripts/cleanup.sh`), also when the terminal is closed.

## Use

```bash
./scripts/setup.sh                 # ComfyUI + ComfyUI-GGUF at pinned commits, patch, venv
./scripts/download_models.sh krea2 # or q21, flux3, all
./scripts/start_comfy.sh           # keep it running; move results out of ./outputs before stopping it
.venv/bin/python edit.py krea2 photo.jpg "Change the sky to a sunset, keep everything else identical"
.venv/bin/python edit.py krea2 photo.jpg --batch prompts.txt --prefix "Same person as in the photo." --res 768
```

## Licenses

Model weights are not redistributed here. Qwen-Image 2.1 and derivatives: Qwen Research License
(non-commercial). FLUX 3 Klein: its own non-commercial license. Check each model card,
including Krea 2's, before any use beyond personal experiments.
