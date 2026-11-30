#!/usr/bin/env bash
set -euo pipefail

exp=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$exp/../.." && pwd)
variant="${1:-round2-selected}"
case "$variant" in
  original|round2-selected) ;;
  *) echo "Usage: bash replay.sh [original|round2-selected]"; exit 2 ;;
esac

py=$(command -v "${PYTHON_BIN:-$repo/.venv/bin/python}")
test -s "$repo/policies/chair-push-v10.onnx" || {
  echo "Place the upstream v10 model at $repo/policies/chair-push-v10.onnx"
  exit 1
}

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
out=$(mktemp -d "$HOME/g1-round2-replay-XXXXXX")
cp -a "$repo/deploy" "$work/"
cp "$exp"/deploy/{sunday_reference.py,run_seat_swivel_trial.py} "$work/deploy/"
mkdir -p "$work/deploy/assets/chair_scene"
cp -a "$exp/chair_scene/." "$work/deploy/assets/chair_scene/"
ln -s "$repo/policies" "$work/policies"
cd "$work"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export G1_ANGLE=5 G1_FRICTION=0.585 G1_DAMPING=0.164
export G1_DWELL=0.50 G1_ARM_RATE=0.25
export G1_POINTS="$exp/grip-points.json"
export G1_RESIDUAL="$exp/checkpoints/$variant.npz"

"$py" -u deploy/run_seat_swivel_trial.py deploy/sunday_reference.py \
  --sim --command planner --policy policies/chair-push-v10.onnx \
  --layout A --level 0.2 --seed 2 --duration 25 --max-speed 0.38 \
  --video "$out/replay.mp4" --log "$out/replay.jsonl" \
  2>&1 | tee "$out/replay.txt"

test -s "$out/replay.mp4"
echo "Replay files: $out"
