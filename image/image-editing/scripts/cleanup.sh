#!/usr/bin/env zsh
# Delete every photo copied or produced by the editing runs: ComfyUI/input, ComfyUI/output, ComfyUI/temp
# and ./outputs. ComfyUI's own placeholder files are kept. Runs automatically when the server stops.
cd "${0:A:h}/.."
dirs=(ComfyUI/input ComfyUI/output ComfyUI/temp outputs)
keep=(! -name example.png ! -name _output_images_will_be_put_here)
n=$(find $dirs -type f $keep 2>/dev/null | wc -l | tr -d ' ')
find $dirs -type f $keep -delete 2>/dev/null
find ComfyUI/input ComfyUI/output outputs -mindepth 1 -type d -empty ! -name 3d -delete 2>/dev/null
echo "cleanup: $n files deleted"
