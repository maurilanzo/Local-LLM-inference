#!/usr/bin/env zsh
# Build one Qwen4 variant by mixing tensors, measure its KL divergence, delete it unless KEEP=1.
#
#   build_variant.sh NAME BASE_PART1.gguf 'REGEX=SOURCE.gguf' ...
#
# Env:
#   TABLE   shared part 2 (the n-gram table, see split_shared_table.py)          required
#   REF     folder with wiki.logits / chat.logits and wiki.txt / chat.txt        required
#   OUT     output folder (default ./variants)
#   NCMOE   expert layers kept on CPU while measuring (default 0)
#   KEEP=1  keep the variant after measuring
set -euo pipefail
here=${0:A:h}; tools=$here/../../../tools
name=$1 base=$2; shift 2
: "${TABLE:?set TABLE to the shared part-2 file}" "${REF:?set REF to the reference folder}"
out=${OUT:-./variants}; mkdir -p "$out"
p1=$out/$name-00001-of-00002.gguf p2=$out/$name-00002-of-00002.gguf

python3 "$tools/gguf_mix.py" "$p1" "$base" "$@" --split-off per_layer_token_embd.weight
ln -f "$TABLE" "$p2"   # hard link: no extra disk space

NCMOE=${NCMOE:-0} "$tools/eval/kl_eval.sh" "$p1" "$REF/wiki.logits" "$REF/wiki.txt" 24 -- -fa on
NCMOE=${NCMOE:-0} "$tools/eval/kl_eval.sh" "$p1" "$REF/chat.logits" "$REF/chat.txt" 16 -- -fa on --parse-special

[[ -n ${KEEP:-} ]] || rm -f "$p1" "$p2"
