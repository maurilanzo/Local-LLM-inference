#!/usr/bin/env zsh
# One-time setup: ComfyUI + ComfyUI-GGUF at the commits used here, the GGUF loader patch, a Python venv.
# Run from image/image-editing:   ./scripts/setup.sh
set -euo pipefail
cd "${0:A:h}/.."
COMFY_COMMIT=0263e48806e5be43fa926d3961caac29cd268d84
GGUF_COMMIT=6ea2651e7df66d7585f6ffee804b20e92fb38b8a

[[ -d ComfyUI ]] || git clone https://github.com/comfyanonymous/ComfyUI.git
git -C ComfyUI checkout -q $COMFY_COMMIT
[[ -d ComfyUI/custom_nodes/ComfyUI-GGUF ]] || git clone https://github.com/city96/ComfyUI-GGUF.git ComfyUI/custom_nodes/ComfyUI-GGUF
git -C ComfyUI/custom_nodes/ComfyUI-GGUF checkout -q $GGUF_COMMIT
# Lets the GGUF loader hand newer architectures (Qwen-Image 2.1, FLUX 3, Krea 2) to ComfyUI's own detection
git -C ComfyUI/custom_nodes/ComfyUI-GGUF apply ../../../../../patches/comfyui-gguf-newer-archs.patch

python3 -m venv .venv
.venv/bin/pip install -q -r ComfyUI/requirements.txt -r ComfyUI/custom_nodes/ComfyUI-GGUF/requirements.txt \
  "huggingface_hub[hf_transfer]"
echo "done: now ./scripts/download_models.sh krea2"
