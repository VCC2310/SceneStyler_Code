#!/usr/bin/env bash
set -euo pipefail

PYTHON=python
SCRIPT=train_style.py
RENDER=render.py

GPU_ID="${GPU_ID-0}"
SRC_PATH="${SRC_PATH:-}"
PLY_PATH="${PLY_PATH:-}"
STYLE_PATH="${STYLE_PATH:-}"
STYLE_MODEL_PATH="${STYLE_MODEL_PATH:-}"

fail() {
  printf 'Error: %s\n' "$1" >&2
  exit 1
}

[[ "$GPU_ID" =~ ^[0123456789]+$ ]] || fail "GPU_ID must be a non-negative integer."
[[ -n "$SRC_PATH" ]]   || fail "SRC_PATH is required and cannot be empty."
[[ -n "$PLY_PATH" ]]   || fail "PLY_PATH is required and cannot be empty."
[[ -n "$STYLE_PATH" ]] || fail "STYLE_PATH is required and cannot be empty."
[[ -d "$SRC_PATH" ]]   || fail "SRC_PATH must point to an existing directory: $SRC_PATH"
[[ -f "$PLY_PATH" ]]   || fail "PLY_PATH must point to an existing file: $PLY_PATH"
[[ -f "$STYLE_PATH" ]] || fail "STYLE_PATH must point to an existing file: $STYLE_PATH"

if [[ -z "$STYLE_MODEL_PATH" ]]; then
  scene_name="$(basename -- "$SRC_PATH")"
  style_file="$(basename -- "$STYLE_PATH")"
  style_name="${style_file%.*}"
  STYLE_MODEL_PATH="./style-output/${scene_name}_${style_name}"
fi

mkdir -p -- "$STYLE_MODEL_PATH"

extra_args=()
if [[ "$SRC_PATH" == *llff* ]]; then
  extra_args+=(--llff_scene)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON}" "${SCRIPT}" \
  -s "${SRC_PATH}" \
  -m "${STYLE_MODEL_PATH}" \
  --ply_path "${PLY_PATH}" \
  --style_path "${STYLE_PATH}" \
  "${extra_args[@]}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON}" "${RENDER}" \
  -m "${STYLE_MODEL_PATH}" \
  --render_style