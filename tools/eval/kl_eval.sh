#!/usr/bin/env zsh
# KL divergence of a quantized model against reference logits, as one TSV line.
#
#   kl_eval.sh MODEL.gguf REF.logits TEXT.txt [CHUNKS] [-- extra llama-perplexity args]
#
# REF.logits comes from the reference model (Q8_0, or a Q4_K stand-in when Q8 does not fit) with
#   llama-perplexity -m REF.gguf -f TEXT.txt -c 512 --chunks N --kl-divergence-base REF.logits
# Output columns: model, mean KLD, 99th percentile KLD, same-top-token %, PPL(Q), out-of-memory flag.
# For chat-formatted text pass `-- --parse-special` (needs patches/llama.cpp-perplexity-parse-special.patch).
# Env: LLAMA_BIN (folder with llama-perplexity, default: PATH), NGL (default 99), NCMOE (expert layers on CPU, default 0).
set -euo pipefail
(( $# >= 3 )) || { sed -n 2,10p "$0"; exit 1; }
model=$1 ref=$2 text=$3 chunks=${4:-24}
shift $(( $# >= 4 ? 4 : 3 )); [[ ${1:-} == "--" ]] && shift
bin=${LLAMA_BIN:+$LLAMA_BIN/}llama-perplexity
log=$(mktemp -t kl_eval)

"$bin" -m "$model" -f "$text" -c 512 -b 512 --chunks "$chunks" -ngl "${NGL:-99}" -ncmoe "${NCMOE:-0}" \
  --kl-divergence-base "$ref" --kl-divergence "$@" >"$log" 2>&1 || true

field() { grep -m1 -E "$1" "$log" | awk "{print \$$2}"; }
printf '%s\tKLD=%s\tp99=%s\ttop1=%s\tppl=%s\toom=%s\n' "$(basename "$model" .gguf)" \
  "$(field '^Mean +KLD' 3)" "$(field '^99.0% +KLD' 3)" "$(field '^Same top p' 4)" \
  "$(field '^Mean PPL\(Q\) ' 4)" "$(grep -c 'Insufficient Memory' "$log" || true)"
rm -f "$log"
