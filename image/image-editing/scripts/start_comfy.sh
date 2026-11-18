#!/usr/bin/env zsh
# Start ComfyUI on http://127.0.0.1:8188, tuned for a 16 GB Apple Silicon Mac.
# Privacy: localhost only, offline, no telemetry. When the server stops (Ctrl+C, closing the terminal,
# pkill) every photo it received or produced is deleted by cleanup.sh: move results out of ./outputs first.
set -uo pipefail
root=${0:A:h}/..
cd "$root/ComfyUI"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0   # let MPS use all unified memory instead of capping early
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1

cleanup() {
  trap '' INT TERM HUP; trap - EXIT
  [[ -n ${cleaned:-} ]] && return; cleaned=1
  [[ -n ${pid:-} ]] && kill "$pid" 2>/dev/null && wait "$pid" 2>/dev/null
  "$root/scripts/cleanup.sh"
}
trap cleanup INT TERM HUP EXIT

# --disable-smart-memory: unload the models after every job, so the memory is free between runs
# --reserve-vram 1.5: keep 1.5 GB of unified memory for the rest of the system
../.venv/bin/python main.py --listen 127.0.0.1 --port 8188 --offline --disable-partner-nodes \
  --disable-smart-memory --reserve-vram 1.5 "$@" &
pid=$!
wait "$pid"
