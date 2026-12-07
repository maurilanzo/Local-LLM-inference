#!/usr/bin/env zsh
# The two delivered Qwen4-35B-A3B variants, as tensor-mixing recipes.
#
#   recipes.sh fast|quality
#
# Inputs (folder SRC):
#   pub-part1.gguf        part 1 of the published IQ2_XXS file (split_shared_table.py)
#   ref-full.gguf         reference: experts Q4_K, everything else Q8_0 (quantized once from Q8_0)
#   experts_iq2_xxs.gguf  experts only, IQ2_XXS, new imatrix  (gguf_extract.py ... 'ffn_(gate|up|down)_exps')
#   experts_iq3_xxs.gguf  experts only, IQ3_XXS
#   out_q4_k.gguf         output head Q4_K re-quantized from Q8_0 (llama-quantize --output-tensor-type q4_k)
#   router_bf16.gguf      routers converted F32 -> BF16 (gguf_extract.py --bf16)
# The result is part 1; part 2 is the shared n-gram table.
set -euo pipefail
tools=${0:A:h}/../../../tools
src=${SRC:?set SRC to the folder with the source files}
mix() { python3 "$tools/gguf_mix.py" "$@" --split-off per_layer_token_embd.weight; }

# Base: published file, hyper-connections (hc_*) in Q8_0 instead of BF16 (same quality, -306 MiB),
# all experts IQ2_XXS from the new imatrix (the published file has 5 down tensors in Q2_K).
common=(
  "hc_=$src/ref-full.gguf"
  "ffn_(gate|up|down)_exps=$src/experts_iq2_xxs.gguf"
  '^output\.weight$='"$src/out_q4_k.gguf"        # 4.1 -> 2.75 ms per token on the output matmul
  'ffn_gate_inp\.weight$='"$src/router_bf16.gguf" # routers F32 -> BF16: free
)

case ${1:-} in
  fast)     # 10.1 GiB, all on GPU: ~33 tok/s, KL wiki 0.352
    mix Qwen4-fast-00001-of-00002.gguf "$src/pub-part1.gguf" $common \
      "blk\.(3[4-9])\.ffn_(gate|up|down)_exps=$src/experts_iq3_xxs.gguf" ;;
  quality)  # 11.7 GiB, 12 expert layers on CPU: ~23.5 tok/s, KL wiki 0.233
    mix Qwen4-quality-00001-of-00002.gguf "$src/pub-part1.gguf" $common \
      "blk\.(1[6-9]|2[0-3])\.ffn_(gate|up)_exps=$src/experts_iq3_xxs.gguf" \
      "blk\.(19|2[0-3])\.ffn_down_exps=$src/experts_iq3_xxs.gguf" \
      "blk\.(2[4-9]|3[0-9])\.ffn_(gate|up|down)_exps=$src/experts_iq3_xxs.gguf" ;;
  *) sed -n 2,4p "$0"; exit 1 ;;
esac
