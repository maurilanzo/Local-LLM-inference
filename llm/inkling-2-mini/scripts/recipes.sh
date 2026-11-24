#!/usr/bin/env zsh
# The two delivered Inkling-2-Mini variants, as llama-quantize recipes from the Q8_0 file.
#
#   recipes.sh fast|quality Q8.gguf IMATRIX.gguf OUT.gguf
#
# Needs patches/llama.cpp-q2_0-wls-quantizer.patch: without it Q2_0 ignores the imatrix and rounds
# most weights to zero. Env: LLAMA_BIN (folder with llama-quantize, default: PATH).
#
# Layer map: 24 layers; layers 6-17 run three times per token (the "loop"), so they weigh more.
# Experts are two tensors: fused gate_up [2304 -> 2*1152] and down [1152 -> 2304]. 1152 is not a
# multiple of 256, so down can only use 32-element block types (Q2_0, Q4_0, IQ4_NL, MXFP4).
set -euo pipefail
(( $# == 4 )) || { sed -n 2,5p "$0"; exit 1; }
recipe=$1 q8=$2 imatrix=$3 out=$4
quantize=${LLAMA_BIN:+$LLAMA_BIN/}llama-quantize

LOOP='blk\.([6-9]|1[0-7])\.'      # looped layers
LATE='blk\.(1[89]|2[0-3])\.'      # layers after the loop
GU=ffn_gate_up_exps DN=ffn_down_exps
common=(--tensor-type 'attn_(q|k|v|output|gate)\.weight=q6_k' --output-tensor-type q6_k)  # Q6_K: free vs Q8_0

case $recipe in
  fast)     # 10.0 GiB: KL chat 0.108, same-top-token 91.2%
    types=(--tensor-type "$LOOP$GU=iq3_xxs" --tensor-type "$LATE$GU=iq3_xxs" --tensor-type "$GU=iq2_xxs"
           --tensor-type "$LOOP$DN=iq4_nl"  --tensor-type "$DN=q2_0") ;;
  quality)  # 11.7 GiB: KL chat 0.050, same-top-token 93.8%
    types=(--tensor-type "$LOOP$GU=iq4_xs"  --tensor-type "$LATE$GU=iq3_xxs" --tensor-type "$GU=iq2_xxs"
           --tensor-type "$LOOP$DN=iq4_nl"  --tensor-type "$LATE$DN=iq4_nl"  --tensor-type "$DN=q2_0") ;;
  *) sed -n 2,5p "$0"; exit 1 ;;
esac

"$quantize" --allow-requantize --imatrix "$imatrix" $common $types "$q8" "$out" Q8_0 8
