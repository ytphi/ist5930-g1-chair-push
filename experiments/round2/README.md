# G1 chair push · Round 2

The upstream v10 ONNX policy runs alongside a separate post-release residual.
Seed 2 is the held-out simulation setup. The trained weights are in checkpoints/round2-selected.npz.

From the repository root on Linux, with Python 3.10 and FFmpeg installed:

    python3.10 -m venv .venv
    .venv/bin/python -m pip install -r experiments/round2/requirements.txt
    bash experiments/round2/replay.sh round2-selected
    bash experiments/round2/replay.sh original

The launcher uses policies/chair-push-v10.onnx from the upstream repo and saves an MP4 and logs in your home directory.
Both seed-2 replays reached 18.4° peak release tilt. The original recorded zero desk-contact samples and the selected residual recorded two.
