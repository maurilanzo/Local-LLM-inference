#!/usr/bin/env zsh
# Download the model files into ComfyUI/models (needs internet; the server itself runs offline).
#   ./scripts/download_models.sh krea2|q21|flux3|all
set -euo pipefail
cd "${0:A:h}/.."
M=ComfyUI/models; export HF_HUB_ENABLE_HF_TRANSFER=1

get() {  # repo  file-in-repo  destination-dir  [new-name]
  local out="$3/${4:-${2:t}}"
  [[ -f $out ]] && { echo "ok  $out"; return; }
  echo ">>  $1/$2"
  .venv/bin/hf download "$1" "$2" --local-dir .hf_tmp >/dev/null
  mkdir -p "$3"; mv ".hf_tmp/$2" "$out"
}

krea2() {  # Krea 2 Turbo edit (community GGUF merge, Q4_K_M), shares the text encoder with FLUX 3
  get diablomike20/krea2-turbo-uncensored-v1.1 split/diffusion_models/Krea2_turbo_uncensored_edit_v1.1-Q4_K_M.gguf $M/diffusion_models
  get diablomike20/krea2-turbo-uncensored-v1.1 split/vae/qwen_image_vae.safetensors $M/vae
  get Comfy-Org/Krea-2 text_encoders/qwen3vl_4b_int8_convrot.safetensors $M/text_encoders
}
q21() {  # Qwen-Image 2.1 Omni (community merge, Q5_K_M) + 6-step speed LoRA
  get chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized qwen-image-2.1-step90000-Q5_K_M.gguf $M/diffusion_models qwen-image-2.1-uncensored-omni-Q5_K_M.gguf
  get Comfy-Org/Qwen-Image-2.1 text_encoders/qwen3vl_8b_w4a8.safetensors $M/text_encoders
  get Comfy-Org/Qwen-Image-2.1 vae/qwen_image_2.1_vae_bf16.safetensors $M/vae
  get Comfy-Org/Qwen-Image-2.1 loras/p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors $M/loras
}
flux3() {  # FLUX 3 Image Klein (5.6B, 16-step distilled), ungated GGUF
  get AtomicChat/FLUX-3-Image-Klein-GGUF FLUX-3-Image-Klein-AD-Q5_K.gguf $M/diffusion_models
  get Comfy-Org/Krea-2 text_encoders/qwen3vl_4b_int8_convrot.safetensors $M/text_encoders
  get AtomicChat/FLUX-3-Image-Klein-GGUF vae/ae.safetensors $M/vae flux3-klein-ae.safetensors
}

case ${1:-} in
  krea2|q21|flux3) $1 ;;
  all) krea2; q21; flux3 ;;
  *) sed -n 2,3p "$0"; exit 1 ;;
esac
rm -rf .hf_tmp
