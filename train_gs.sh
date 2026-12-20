#!/usr/bin/env bash
set -euo pipefail

PYTHON=python
SCRIPT=train_gs.py

GPU_ID="${GPU_ID-0}"
SRC_PATH="${SRC_PATH:-}"
MODEL_PATH="${MODEL_PATH:-}"
DEPTH_PATH="${DEPTH_PATH:-}"

fail() {
  printf 'Error: %s\n' "$1" >&2
  exit 1
}

[[ "$GPU_ID" =~ ^[0123456789]+$ ]] || fail "GPU_ID must be a non-negative integer."
[[ -n "$SRC_PATH" ]]   || fail "SRC_PATH is required and cannot be empty."
[[ -n "$MODEL_PATH" ]]   || fail "PLY_PATH is required and cannot be empty."
[[ -n "$DEPTH_PATH" ]] || fail "STYLE_PATH is required and cannot be empty."
[[ -d "$SRC_PATH" ]]   || fail "SRC_PATH must point to an existing directory: $SRC_PATH"
[[ -d "$MODEL_PATH" ]]   || fail "MODEL_PATH must point to an existing directory: $MODEL_PATH"
[[ -d "$DEPTH_PATH" ]]   || fail "DEPTH_PATH must point to an existing directory: $DEPTH_PATH"

keys=("fern" "flower" "horns" "trex" "counter" "garden")

extra_args=()
for key in "${keys[@]}"; do
  if [[ "$SRC_PATH" == *"$key"* ]]; then
    extra_args+=(--norm_depth)
  fi
done

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON}" "${SCRIPT}" \
  -s "${SRC_PATH}" \
  -m "${MODEL_PATH}" \
  -d "${DEPTH_PATH}" \
  "${extra_args[@]}"