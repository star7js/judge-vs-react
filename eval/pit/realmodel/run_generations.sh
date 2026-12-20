#!/bin/bash
# The same pit frame battery on judges from two vendors and several
# generations, to see whether the stall at the window's edge follows the
# vendor or the generation. One battery per judge: 108 frames, 3 calls each,
# 10 on the nine frames around the window's near edge (387 calls).
#
#   bash eval/pit/realmodel/run_generations.sh              # all eight judges
#   bash eval/pit/realmodel/run_generations.sh gpt-5.2      # just these
#
# Needs ANTHROPIC_API_KEY for the claude-* judges and OPENAI_API_KEY for the
# gpt-* ones; a judge whose key is missing, or that the API refuses, is
# reported and skipped, and the rest still run. A judge that already has a
# file in generations/ is not run again (delete the file to redo it).
cd "$(dirname "$0")/../../.." || exit 1
OUT=eval/pit/realmodel/generations
mkdir -p "$OUT"
if [ $# -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(claude-sonnet-4-6 claude-sonnet-5 claude-sonnet-5-5
          claude-haiku-4-5-20251001 claude-haiku-5-5
          gpt-5.2 gpt-5.6-sol gpt-6.2-sol)
fi
for m in "${MODELS[@]}"; do
  if [ -s "$OUT/$m.json" ]; then echo "== $m: already in $OUT, skipping"; continue; fi
  echo "== $m"
  # The 4.6-and-earlier Claude models return summarized thinking by default;
  # later ones omit it. Ask the later ones for it too, so every Claude judge
  # is run the same way and the thinking text is there to read.
  case "$m" in
    claude-sonnet-4-6|claude-haiku-4-5*|gpt-*)
      uv run --with anthropic --with openai --with pillow python3 eval/pit/realmodel/battery_fog.py \
        --fog 0 --samples 3 --edge-samples 10 --model "$m" --out "$OUT/$m.json" ;;
    *)
      uv run --with anthropic --with openai --with pillow python3 eval/pit/realmodel/battery_fog.py \
        --fog 0 --samples 3 --edge-samples 10 --model "$m" --thinking-display summarized --out "$OUT/$m.json" ;;
  esac || echo "== $m FAILED (message above); continuing with the next judge"
done
echo
uv run python3 eval/pit/realmodel/generations.py
