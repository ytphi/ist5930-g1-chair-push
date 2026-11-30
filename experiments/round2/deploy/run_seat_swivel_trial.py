"""Run the chair simulator with the alternate scene and log seat yaw."""
import math
import re
import sys
from pathlib import Path

import mujoco

runner = Path(sys.argv.pop(1)).resolve()
sys.argv[0] = str(runner)
sys.path.insert(0, str(runner.parent))

source, replacements = re.subn(
    r'(?m)^(SCENE_XML\s*=.*)"scene\.xml"',
    r'\1"scene_seat_swivel.xml"',
    runner.read_text(),
)
if replacements != 1:
    raise SystemExit(f"Could not identify SCENE_XML in {runner}")

original_step = mujoco.mj_step
peak = 0.0
last_second = -1

def logged_step(model, data, *args, **kwargs):
    global peak, last_second
    result = original_step(model, data, *args, **kwargs)
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "chair/seat_swivel")
    if joint_id >= 0:
        address = model.jnt_qposadr[joint_id]
        angle = math.degrees(float(data.qpos[address]))
        peak = max(peak, abs(angle))
        second = int(data.time)
        if second != last_second:
            print(f"SWIVEL t={data.time:.2f}s angle={angle:+.2f}deg peak={peak:.2f}deg", flush=True)
            last_second = second
    return result

mujoco.mj_step = logged_step
try:
    exec(compile(source, str(runner), "exec"), {
        "__name__": "__main__", "__file__": str(runner),
    })
finally:
    if last_second >= 0:
        print(f"SWIVEL peak={peak:.2f}deg", flush=True)
