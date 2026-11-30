from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

root = Path(os.environ["SUNDAY_ROOT"])
out = root / "results"
out.mkdir(exist_ok=True)
python = os.environ["G1_SIM_PYTHON"]
baseline = root / "checkpoints/baseline.npz"
warm = root / "checkpoints/warm-start.npz"
best_path = out / "best.npz"
deadline = time.monotonic() + 3600
speed = "0.38"
scenarios = [(1, 3), (1, 7), (4, 3), (4, 7)]
rng = np.random.default_rng(5931)

def load(path):
    with np.load(path, allow_pickle=False) as data:
        return data["hidden"].copy(), data["output"].copy()

def save(path, hidden, weights):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, hidden=hidden, output=weights)
    temp.replace(path)

def record(rows):
    with (out / "metrics.jsonl").open("a") as stream:
        for row in rows:
            line = json.dumps(row)
            print(line, file=stream)
            print(line, flush=True)

def rollout(label, seed, angle, checkpoint, video=False):
    stem = out / f"{label}-seed{seed}-angle{angle:+d}"
    log = stem.with_suffix(".txt")
    trace = stem.with_suffix(".jsonl")
    env = dict(os.environ, G1_ANGLE=str(angle), G1_RESIDUAL=str(checkpoint))
    cmd = [
        python, "-u", "deploy/run_seat_swivel_trial.py", "deploy/sunday_reference.py",
        "--sim", "--command", "planner", "--policy", "policies/chair-push-v10.onnx",
        "--layout", "A", "--level", "0.2", "--seed", str(seed), "--duration", "25",
        "--max-speed", speed, "--log", str(trace),
    ]
    if video:
        cmd += ["--video", str(stem.with_suffix(".mp4"))]

    with log.open("w") as stream:
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=120)

    lines = log.read_text().splitlines()
    with trace.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    release = [row for row in rows if "release_elapsed" in row]
    tilt = max((row["tilt_deg"] for row in release), default=90.0)
    contact = any(row.get("robot_desk_contact", False) for row in release)
    success = any(line.strip() == "SUCCESS" for line in lines)
    clean = success and len(release) >= 150 and not contact
    return dict(trial=label, seed=seed, angle_deg=angle, speed=float(speed),
                success=success, clean=clean, release_samples=len(release),
                peak_release_tilt=tilt, desk_contact=contact,
                report=next((line for line in reversed(lines)
                             if line.startswith("SWIVEL peak=")), None))

def rank(rows):
    # Prefer more complete, desk-contact-free runs. Break ties by the
    # worst release tilt, then the mean release tilt.
    tilts = [row["peak_release_tilt"] for row in rows]
    return (sum(row["clean"] for row in rows), -max(tilts), -float(np.mean(tilts)))

def select(label, checkpoint, rows):
    hidden, weights = load(checkpoint)
    save(best_path, hidden, weights)
    (out / "best-selection.json").write_text(json.dumps(
        dict(candidate=label, rank=rank(rows), scenarios=rows), indent=2
    ) + "\n")
    return hidden, weights, rank(rows)

# Preserve an original checkpoint even if a later batch is interrupted.
hidden, best = load(baseline)
save(best_path, hidden, best)

with ThreadPoolExecutor(max_workers=4) as pool:
    def evaluate(label, checkpoint):
        futures = [pool.submit(rollout, label, seed, angle, checkpoint)
                   for seed, angle in scenarios]
        rows = [future.result() for future in futures]
        record(rows)
        return rows

    original_rows = evaluate("original", baseline)
    warm_rows = evaluate("warm-start", warm)
    if rank(warm_rows) > rank(original_rows):
        hidden, best, best_rank = select("warm-start", warm, warm_rows)
    else:
        hidden, best, best_rank = select("original", baseline, original_rows)

    if any(row["release_samples"] for row in original_rows + warm_rows):
        generation = 0
        # Reserve time for both seed-2 replays.
        while time.monotonic() + 270 < deadline:
            generation += 1
            label = f"gen{generation:04d}"
            sigma = 0.025 if generation % 5 == 0 else 0.010
            candidate = best + rng.normal(0, sigma, best.shape).astype(best.dtype)
            path = out / "candidate.npz"
            save(path, hidden, candidate)
            rows = evaluate(label, path)
            if rank(rows) > best_rank:
                hidden, best, best_rank = select(label, path, rows)
                print(f"NEW BEST {label} {best_rank}", flush=True)
    else:
        print("No training scenario reached release. Saving diagnostics and replaying the original.", flush=True)

    final = [
        pool.submit(rollout, "seed2-original", 2, 5, baseline, True),
        pool.submit(rollout, "seed2-selected", 2, 5, best_path, True),
    ]
    record([future.result() for future in final])
