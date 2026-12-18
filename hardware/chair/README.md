# Hardware: Steelcase Shortcut 5-star chair (MuJoCo)

The chair the robot learns to push. This folder has a MuJoCo model built from simple
collision shapes, the chair's measurements, and a tool to add the detailed 3D mesh
on your own machine.

| File | What it is |
|---|---|
| `shortcut_chair.xml` | MuJoCo model (MJCF). Free-moving chair made of boxes, capsules and spheres. |
| `shortcut_chair_measurements.json` | All measurements in meters, in the same frame as the model. |
| `tools/fbx_to_stl.py` | Converts your own Revit FBX export into `shortcut_chair.stl` (optional visual mesh). |

## Quick start

```bash
pip install mujoco
python -m mujoco.viewer --mjcf=hardware/chair/shortcut_chair.xml
```

To use it in a scene, add `<include file="shortcut_chair.xml"/>` or copy the
`<body name="chair">` block into your own MJCF.

## Frame and units

- Meters and kilograms, Z up.
- Origin is on the floor directly under the swivel post.
- −Y is the front edge of the seat, +Y is the backrest.

## Key measurements (m)

| Part | Value |
|---|---|
| Overall width × depth × height | 0.685 × 0.664 × 0.856 |
| Seat top height (with cushion) | 0.505 |
| Seat pan width × depth | 0.513 × 0.421 |
| Backrest width | 0.541 |
| Hand-hole in backrest | ~0.20 wide × 0.13 tall, center 0.60 high |
| Base arm span | 0.657 |
| Casters | 5, wheel ~0.063 diameter, ~0.33 from the post |

The real seat height adjusts (Steelcase spec: 0.421–0.538 m without cushion); the
model is set at one height.

## Grasp sites

`handhole_center`, `back_top_center` and `seat_top_center` are `<site>` points on the
chair body for grasp and push planning. The backrest collision boxes leave the
hand-hole open, so a gripper can reach through it.

## Values to tune

- **Mass (estimate):** about 9.75 kg in total, spread over the parts. Not measured.
  Weigh the real chair and scale the `mass=` values.
- **Caster friction:** `0.08`, set low because real casters roll. `priority="1"` makes
  this value win over the floor's. Raise it to 0.15–0.3 if the chair slides too easily.
- The casters and seat swivel are not separate joints; the chair moves as one body.

## Compared with the chair in `deploy/assets/chair_scene/scene.xml`

The training scene's chair is a simplified stand-in. This model is measured from the real
Shortcut chair, so the two differ in places (meters):

| | Scene chair | Shortcut (this model) |
|---|---|---|
| Seat top height | 0.46 | 0.505 |
| Backrest top height | 0.81 | 0.856 |
| Backrest width | 0.46 | 0.541 |
| Hand-hole in backrest | none | ~0.20 × 0.13, center 0.60 high |
| Caster radius | 0.025 | ~0.0315 |
| Caster distance from post | 0.30 | ~0.33 |
| Caster friction | 0.06 | 0.08 |
| Total mass | ~8.3 kg | ~9.75 kg (estimate) |

The frames also differ: in the scene chair the backrest is toward −X, while here it is
toward +Y. Rotate this body by +90° about Z (`euler="0 0 90"`) to match.
Nothing in the scene or the policies was changed.

## Adding the detailed 3D mesh (optional)

The Steelcase 3D model is © Steelcase Inc. and is **not** included in this repository.
To see the real chair instead of the simple shapes:

1. Download the Shortcut Revit families from Steelcase:
   https://www.steelcase.com/resources/revit/
2. In Revit 2026 or newer, load `Steelcase_AP_Seating_Education_Shortcut.rfa`
   into a project, place one chair, open the 3D view, and use
   **File → Export → FBX**.
3. Convert it into this model's frame:
   ```bash
   cd hardware/chair
   python tools/fbx_to_stl.py path/to/your_export.fbx
   ```
   This writes `shortcut_chair.stl` next to the XML.
4. In `shortcut_chair.xml`, uncomment the two lines marked *Optional visual mesh*.

`shortcut_chair.stl` is listed in `.gitignore` so it is not committed by accident.

## Sources

- Measurements: taken from the Revit model exported to FBX, and checked against
  Steelcase's Turnstone Shortcut seating specification guide.
