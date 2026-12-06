#!/usr/bin/env zsh
# Metal mat-vec microbenchmarks on Qwen4's real decode shapes (needs patches/llama.cpp-qwen4-perf-cases.patch).
#
#   metal_kbench.sh [perf|test]      perf = timings, test = correctness against the CPU backend
#
# Env: LLAMA_BUILD (llama.cpp build folder, default ./build), built with -DLLAMA_BUILD_TESTS=ON.
# Caveat: small weights stay in cache between repetitions, so timings for tensors of a few MB are optimistic.
set -euo pipefail
bin=${LLAMA_BUILD:-./build}/bin/test-backend-ops
mode=${1:-perf}
shapes='m=8192,n=1,k=256,|m=260,n=1,k=8192|m=248320|m=12288,n=1,k=2048|m=256,n=1,k=2048|n_mats=256'
strip_color() { sed -E 's/\x1b\[[0-9;]*m//g'; }

"$bin" "$mode" -b MTL0 -o MUL_MAT -p "$shapes" 2>&1 | strip_color \
  | grep -E '^  MUL_MAT|OK|FAIL' | grep -v MUL_MAT_ID | sed -E 's/,bs=.*\):/:/'
"$bin" "$mode" -b MTL0 -o MUL_MAT_ID -p "$shapes" 2>&1 | strip_color \
  | grep -E '^  MUL_MAT_ID' | sed -E 's/,m_v=.*\):/:/'
