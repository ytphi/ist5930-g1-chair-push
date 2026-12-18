# Assets and licenses

This repository is **public**. Every non-code file in it is listed here with where it
came from and whether it may be published. Check this list before you add a 3D model,
image, video or dataset, and add a row for it in the same pull request.

The code is under the [MIT License](LICENSE). The files below keep their own licenses.

## Files in this repository

| Path | What it is | Source | License | Public? |
|---|---|---|---|---|
| `deploy/assets/chair_scene/assets/*.STL` | G1 robot meshes (35 files) | [MuJoCo Menagerie `unitree_g1`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1), via [mjlab](https://github.com/mujocolab/mjlab); originally Unitree's [`unitree_ros`](https://github.com/unitreerobotics/unitree_ros) | BSD-3-Clause, © Unitree Robotics ([`LICENSE`](deploy/assets/chair_scene/assets/LICENSE) in the folder) | Yes, keep the license file |
| `deploy/assets/chair_attached_scene/assets/*.STL` | Same G1 meshes (identical files) | Same as above | BSD-3-Clause ([`LICENSE`](deploy/assets/chair_attached_scene/assets/LICENSE)) | Yes, keep the license file |
| `deploy/assets/*/scene.xml` | Simulation scenes exported from mjlab: G1 model + our chair and table built from boxes | G1 part: Menagerie (BSD-3-Clause). Chair, table, floor: ours | BSD-3-Clause (G1 part) / MIT (ours) | Yes |
| `hardware/gripper/cad/ref_unitree_meshes/*.STL` | Stock G1 rubber hand and wrist meshes, used only for size comparison renders | [`unitree_ros` g1_description](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description/meshes), unmodified | BSD-3-Clause, © Unitree Robotics ([`LICENSE`](hardware/gripper/cad/ref_unitree_meshes/LICENSE)) | Yes, keep the license file |
| `hardware/gripper/cad/` (all other files) | Chair-push gripper CAD: CadQuery and Blender scripts, STL/STEP/blend outputs | Ours, modeled from our own caliper measurements | MIT | Yes |
| `hardware/gripper/images/*.jpg`, `*.png` | Measurement diagrams and photos of our G1; Blender renders | Ours. The `hand_compare` renders include the Unitree rubber-hand mesh (BSD-3-Clause) | MIT (Unitree part: BSD-3-Clause) | Yes |
| `hardware/chair/` (PR #2) | Steelcase Shortcut chair as simple collision shapes, measurements, FBX converter | Ours; dimensions measured from Steelcase's Revit model. Dimensions are facts; the Steelcase mesh itself is **not** included | MIT | Yes |
| `policies/*.onnx` | Trained chair-push policies (v9, v10) | Ours, trained with mjlab on NRP | MIT | Yes |
| `media/v10_512_robots.gif`, `media/video_thumbnail.jpg` | Simulation renders | Ours | MIT | Yes |
| `deploy/apriltags/apriltags_tag36h11.pdf` | Printable AprilTags (tag36h11) and floor map | Tag patterns: [AprilRobotics apriltag-imgs](https://github.com/AprilRobotics/apriltag-imgs); layout: ours | BSD-2-Clause (tag patterns) / MIT (layout) | Yes |
| Release `videos-2026-11-18` (mp4s) | Narrated explainer and training videos | Ours | MIT | Yes. Before adding a new video, check that its music and footage are ours or licensed |

## Never commit these

Use them on your own machine or in the lab's private storage. Each one is blocked in
`.gitignore` where possible.

| What | Why | Where it lives instead |
|---|---|---|
| Steelcase Shortcut chair mesh (`shortcut_chair.stl`, `Shortcut_5star_chair_m.obj`, Revit `.rfa`, `.fbx` exports) | © Steelcase Inc. Free to download for design use, not to redistribute | Rebuild it locally: see `hardware/chair/README.md` |
| Lucky Engine CGI-112 models (`SOC_Revised.glb`, `CGI112_Table.glb`) | Not ours, license unknown | Lucky Engine project `soc_ta` |
| Raw motion-capture data of people (QTM files, retargeted clips) | Recordings of students and staff: privacy and consent | Lab storage (`~/datasets/`) |
| Anything for a paid course (LabReady) | Commercial material | A private repository |

## Adding a new asset

1. Find out who made it and under which license. No license means **do not** publish it.
2. Open-source license (MIT, BSD, Apache, CC-BY): you may add it. Keep the upstream
   license file next to it and add a row above.
3. "Free to download" from a company: usually means no redistribution. Keep it out of git;
   commit a script or instructions that rebuild it instead.
4. Made by us: add a row above. It is MIT unless we decide otherwise.
5. If unsure, ask before merging.
