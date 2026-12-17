# G1 Chair-Push Gripper (3D-printed)

[中文版](README_zh.md)

A printed end effector that replaces the G1's stock rubber hand for the chair-push task. It snaps onto the wrist with no screws. In place of the palm it has a groove that holds the chair's backrest edge, so the hands don't slide off while pushing. It replaces the tape we used for the taped-hands runs.

**Status (2026-12-17):** collecting measurements. CAD comes next (parametric OpenSCAD, mirrored left/right), then a PLA fit test and the final print in PETG with a TPU pad, on a Bambu Lab H2C.

## Design

- **Wrist mount:** copies the shape of the stock aluminum hand base (Figure B) and sits on the wrist end the same way (Figure A), but held by a snap fit instead of screws. A zip-tie slot or a ring around the Ø60 mm wrist motor serves as a backup, so a sideways load can't pop the gripper off mid-push.
- **Backrest groove:**
  - About 8 mm wide (the backrest edge is 5 mm thick and rounded), with a flared mouth of about 16 mm so the edge guides itself in.
  - At least 20 mm deep and at least 60 mm long, with a 1.5 mm TPU liner.
  - One end is closed. The two grooves face each other, so the chair can't leave sideways, forward or backward. Closing one end blocks the last escape direction, sliding along the edge.
- **Position:** the groove center sits where the original palm point was, about 38 mm from the mounting face (80 mm from the wrist yaw joint in the MuJoCo model). The deploy script computes the chair pose from palm forward kinematics, so this keeps it valid.
  - We don't extend the groove forward. The G1 wrist pitch and yaw motors are rated about 5 N·m, so even 60 N of sideways force at 80 mm uses all of it.
- **Strength:**
  - The target is at least 200 N per hand.
  - PETG or PA body with walls of at least 4 mm and 2 mm fillets at the groove root.
  - Print it lying down, so the layer lines run along the push force.
- **Mass:** keep it close to the stock rubber hand, since the policy was trained with that mass.

## Measurements needed

Use calipers; all values in mm. Fill in the blanks and open a PR or send them to Yutong.

### Figure A: Wrist end (rubber hand removed)
<img src="images/A_wrist_end_en.jpg" width="420">

- [ ] ① Aluminum block length: ___ width: ___ height: ___; top is flat / curved (radius ___)
- [ ] ② Gap between the block and the frame: left ___ right ___
- [ ] ③ Tab with hole: width ___ thickness ___ hole diameter ___; hole center to block surface ___
- [ ] ④ Lower tab and small pin: width ___ thickness ___ diameter ___; center distance between the two tabs ___
- [ ] ⑤ Inner opening of the C-frame (inner wall to inner wall): ___

### Figure B: Stock hand base
<img src="images/B_hand_base_en.jpg" width="420">

- [ ] ① Ear hole center distance: ___ hole diameter: ___
- [ ] ② U-channel inner width: ___ depth: ___
- [ ] ③ Disc diameter: ___; 4-hole diagonal center distance: ___
- [ ] ④ Thickness: at the ears ___ at the disc ___
- [ ] ⑤ Overall height: ___

### Figure C: Rubber hand mounted (side view)
<img src="images/C_rubber_hand_en.jpg" width="420">

- [ ] ① Base width: ___
- [ ] ② Outer face of the base to palm center: ___
- [ ] ③ Base side height: ___
- [ ] ④ Weight: left ___ g, right ___ g

### Backrest (at the grip points, both sides)
- [ ] Edge thickness: ___, rounded: ___
- [ ] Straight, unobstructed edge length: ___; space behind the edge: ___
- [ ] Photos: one from behind the backrest, one looking straight down the edge, with a ruler in both

## Reference

- Unitree's wrist camera brackets (STEP) are in [unitreerobotics/xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate/blob/main/Device.md). Their wrist ring has an inner diameter of about 60–62 mm and uses M3 screws. These files are camera mounts, not a hand mount.
- The rubber-hand and wrist meshes used in simulation are in `deploy/assets/chair_scene/assets/`.
