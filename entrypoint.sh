#!/bin/bash
set -e

echo "=== AMD Hackathon Track 2 - Video Captioning Agent ==="
echo "Model: ${MODEL_ID:-lokeshe09/gemma-4-31B-it-INT8}"

export INPUT_PATH="${INPUT_PATH:-/input/tasks.json}"
export OUTPUT_PATH="${OUTPUT_PATH:-/output/results.json}"

mkdir -p /output

if [ -z "$HF_TOKEN" ] && [ -n "$HUGGING_FACE_HUB_TOKEN" ]; then
    export HF_TOKEN="$HUGGING_FACE_HUB_TOKEN"
fi

if [ -f "$INPUT_PATH" ]; then
    echo "Input found: $INPUT_PATH"
    python3 /app/agent.py
else
    echo "ERROR: Input file not found: $INPUT_PATH"
    echo "Mount tasks.json at /input/tasks.json"
    exit 1
fi
