<!-- esasim: cover -->
![IntelliMan Picking](assets/cover.jpg)
<!-- /esasim: cover -->

# IntelliMan Picking

**A UR5e with the Ad4pto 1.0 reconfigurable four-finger gripper (IntelliMan project) learns to see fruit and objects on a conveyor belt, grasp them and put them in a bin, in MuJoCo. A second scene has the same arm on a rover, picking apples off a free-standing apple tree.**

## The gripper: Ad4pto 1.0

The gripper is **Ad4pto 1.0**, made by CurlRobotics S.r.l. (Milan). It was developed in the EU IntelliMan project by the University of Genova, with the Università della Campania "Luigi Vanvitelli".

- **Paper:** M. Baggetta, O. Pennacchio, S. Pirozzi, G. Berselli, *A Reconfigurable Four-Finger Gripper for Versatile Application in the Agri-Food Industry*.
- **Uses:** agri-food (fruit and vegetables, vertical farming, gentle handling) and space.
- **Related products** from the same company: R3grip and In2it.

### Its design

| Part | What it is |
|---|---|
| Fingers | 4 fingers. Each has a **compliant link**: a knurled rubber belt that closes a parallelogram, so the fingertip wraps round the object |
| Fingertips | A **multi-modal sensor**: a sensor pad and a sensor board on each fingertip. The sensor data in the video show a tactile signal, accelerations and angular rates |
| Actuators | **6 Dynamixel XC330-T288-T** servos: 4 finger flexions and a 2-DOF palm mechanism that turns the finger pairs. Also on board: a Dynamixel driver, a sensor driver and a fan |
| Tendons | A cable tensioner, external cables and flex cables |
| Build | Prototype printed in white **SLS nylon**. Black servos and fingertip sensors, dark rubber belts |

### Its five grip configurations

1. **Envelope**
2. **Pinch**
3. **Hybrid**
4. **Multi-pick**
5. **Scoop**

### Tests in the video

All on a UR5e:

- Parallel grasp of an eggplant
- Spherical grasp of an orange
- Tripod grasp of a banana
- Multi-pick of a box and a sphere
- Scoop of 3 spheres
- Enclosure grasp of an orange

### Specification

The website and the video's technical-specification slide give slightly different figures. Both are listed.

| | Website | Video slide |
|---|---|---|
| Pinch force | 48 N | 24–48 N, set by the servo current limit (350–700 mA) |
| Pull-out force (envelope) | 100 N | Payload 5–10 kg "minimum, further tests needed"; tested holding a 5 kg bag |
| Weight | 1.3 kg | 1.3 kg |
| Actuators (DOA) | 6 | 6 |
| Grip configurations | 5 | 5 |
| Dimensions | 268 × 245 mm | 26.8 cm (H) × 24.5 cm (W) |
| Working temperature | 10–50 °C | — |
| Sensors | Force, at the fingertips | Multi-modal fingertip sensor |

## How the simulation compares

| | Ad4pto 1.0 | This simulation | Note |
|---|---|---|---|
| Fingers and actuators | 4 fingers, 6 XC330 | 4 flexions plus 2 spreads, each spread driving a gear-coupled pair. The servos are position-controlled, torque limit 0.9 N·m (the XC330-T288's stall torque at 12 V) | Matches |
| Compliant link | Knurled rubber belt, parallelogram | Each belt is 6 hinged segments (bending stiffness 0.51 N·m/rad, TPU 95A, about 10 mm of bend at 10 N); it bows and the tip turns in round the object | Matches the mechanism. Stiffness is from the material, not measured on the real belt |
| Fingertip sensing | Multi-modal (tactile, accelerations, angular rates) | 4 pad touch sensors (normal force) and 4 belt sensors, giving 8 readings for the policy | No accelerometer or gyroscope yet |
| Grip configurations | 5 | The pairs are parallel, or at 90° round a fruit. Used: envelope, pinch-like and (on the tree) deep parallel grasps | Hybrid, multi-pick and scoop not yet exercised |
| Grip force | Pinch 24–48 N | Measured on the pads at full torque: about 14.5 N per finger, about 58 N with all four. A two-pad pinch gives about 29 N, inside the 24–48 N band | To check against the real current-limit settings |
| Pull-out (envelope) | 100 N / 5–10 kg | Not tested yet in simulation | Planned check |
| Mass | 1.3 kg | 1.51 kg from the CAD volumes and materials | 16% heavier. Can be scaled to the real 1.3 kg |
| Size | 268 × 245 mm | From the CAD (`gripper_v2.stp`) | Matches the CAD |
| Look | White SLS nylon, black servos and sensors, dark belts | The same finishes | Matches |

## The robot (conveyor cell)

| | |
|---|---|
| Arm | UR5e: Universal Robots' kinematics (DH parameters) and official visual meshes, 85 cm reach. Joint torques 150 N·m (base to elbow) and 28 N·m (wrists). On a pedestal 25 cm above the belt. **Self-collision is on** |
| Tool cable | A black cable runs from the UR's tool connector to the round socket on the gripper's body (drawn only) |
| Camera | On a pole across the belt, out of the arm's reach. Its dome and pole collide with the arm |
| Collision | One box per convex piece of the gripper's CAD (40), plus the pads and the belt segments. That is lean enough for 1024 cells in MuJoCo Warp |

## Flows

| Flow | What it does |
|---|---|
| 1 · Learn to see | Trains the camera network for this cell |
| 2 · Learn to reach | PPO on the GPU (MuJoCo Warp, 1024 cells) |
| 3 · Learn to grasp | PPO on the GPU, from the reach policy |
| 4 · Learn to place | PPO on the GPU. It first imitates the scripted controller |
| 5 · Test with new objects | One cell in real time, driven by the learned policy or the scripted controller |
| 6 · Apples from the tree | The mobile picker takes apples off an apple tree and puts them in its crate, in real time |
| Maintenance · Rebuild the 3D models | Writes the 3D view's models and scenes into the assets |

During learning, the 3D view replays episodes recorded from the learning cells. Each stage's network and learning curve go to the **intelliman-networks** dataset and to the project's files under `policies/`.

## Apples from the tree

- **The tree:** grown from a seed: a trunk planted in mulched soil inside a ring of stones, a central leader, four scaffold limbs, 15 laterals, about 110 twigs and 2500 leaves. Bark, leaves, apples, grass, mulch and stones are textured (textures made procedurally in the block).
- **Its physics:** every limb and lateral is a chain of segments on two-axis joints. Each joint's stiffness is the wood's bending stiffness EI over the segment's length (fresh green wood, E 4.5 GPa; the young laterals 3 GPa, 7.2 to 3.2 mm thick), with damping at 20% of critical. Pulled, a branch bends, resists and springs back.
- **The stems:** each apple hangs on its stem (a ball joint at its spur), welded to it. The weld breaks (abscission) when the stem's pull, low-passed over 30 ms, exceeds about 22 N straight, falling to about 6 N once the stem is bent 60°.
- **The robot:** the UR5e with the gripper on the lift column of a wheeled rover (the rover's motion is kinematic), with a camera on its mast and a crate on its deck.
- **A pick:** the rover drives round the ring to face the apple. The hand comes in level, the finger pairs open side to side, until the apple is deep in the gripper against its palm (where the compliant belts wrap it). It closes, pulls straight out (with a turn of the wrist if the stem holds), and drops the apple in the crate. A branch in the way, or an apple not centred, makes it back out and try another direction.
- **The rover's camera:** what it sees (rays cast in the physics scene), with the apples it sees boxed and the one it is after highlighted.
- **Results so far** (local tests, 4 rounds of different apple layouts on the same tree): **27 of 29 apples in the crate** (93%). Apples came off at 12–18 N, and the branches bent 1.5–6 cm before they let go.

## Status

- **Scripted controller on the conveyor** (CPU, before learning): 17 of 19 in the bin (89%). It missed the flat box and the T block.
- **Learning** (RTX 3070): Learn to see reached 0.8 cm centre, 0.6 cm size and 5° long-axis error on unseen objects. Learn to reach: 75% success, the hand ending 7.4 cm from the grasp point on average. Learn to grasp and place follow.

## Links and credits

- **Ad4pto 1.0 and CurlRobotics:** https://curlrobotics.it/
- **IntelliMan project:** https://intelliman-project.eu/
- **Video:** https://youtu.be/txdh53saG_E
- **UR5e:** Universal Robots' kinematics and visual meshes (Universal_Robots_ROS2_Description).
- **Gripper geometry:** from its CAD (`gripper_v2.stp`).
- **Conveyor and security camera:** as in the conveyor grasping project (Sketchfab, by scailman and Maxitaxx).
- **Apple tree, rover, ground:** made procedurally by the project's block.

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (Robotics & manipulation).

### Blueprints in this repository

- [1 · Learn to see](blueprints/1-learn-to-see.json) · 9 blocks · version 3
- [2 · Learn to reach](blueprints/2-learn-to-reach.json) · 11 blocks · version 2
- [3 · Learn to grasp](blueprints/3-learn-to-grasp.json) · 10 blocks · version 1
- [4 · Learn to place](blueprints/4-learn-to-place.json) · 10 blocks · version 1
- [5 · Test with new objects](blueprints/5-test-with-new-objects.json) · 9 blocks · version 3
- [6 · Apples from the tree](blueprints/6-apples-from-the-tree.json) · 9 blocks · version 5
- [Maintenance · Check the arm's meshes](blueprints/maintenance-check-the-arm-s-meshes.json) · 2 blocks · version 1
- [Maintenance · Rebuild the 3D models](blueprints/maintenance-rebuild-the-3d-models.json) · 6 blocks · version 5
- [Maintenance · Rebuild the orchard models](blueprints/maintenance-rebuild-the-orchard-models.json) · 2 blocks · version 3

### Workspace blocks it uses

- [IntelliMan picking (UR + 4-finger gripper)](blocks/ws-intelliman-picking-ur-4-finger-gripp) · version 49
- [Camera picture](blocks/ws-camera-picture) · version 1
- [IntelliMan · arm mesh check](blocks/ws-intelliman-arm-mesh-check) · version 3

### Assets

The files the project's views draw with (3D models, textures, sounds), in [assets/](assets/):

- [covers/preview-64.webp](assets/covers/preview-64.webp) · 31 KB
- [intelliman_gripper_parts.npz](assets/intelliman_gripper_parts.npz) · 226 KB
- [models/apple.glb](assets/models/apple.glb) · 367 KB
- [models/apple_crate.wav](assets/models/apple_crate.wav) · 39 KB
- [models/apple_pull.wav](assets/models/apple_pull.wav) · 40 KB
- [models/apple_snap.wav](assets/models/apple_snap.wav) · 39 KB
- [models/apple_thud.wav](assets/models/apple_thud.wav) · 26 KB
- [models/apple_tree.glb](assets/models/apple_tree.glb) · 11 MB
- [models/apple_tree_source.npz](assets/models/apple_tree_source.npz) · 196 KB
- [models/arm_joint.wav](assets/models/arm_joint.wav) · 86 KB
- [models/belt_hum.wav](assets/models/belt_hum.wav) · 250 KB
- [models/belt_objects.robot.json.gz](assets/models/belt_objects.robot.json.gz) · 75 KB
- [models/birds.wav](assets/models/birds.wav) · 1.5 MB
- [models/branch_hit.wav](assets/models/branch_hit.wav) · 40 KB
- [models/breeze.wav](assets/models/breeze.wav) · 517 KB
- [models/butterfly.glb](assets/models/butterfly.glb) · 1.6 MB
- [models/camera_base.glb](assets/models/camera_base.glb) · 2.9 KB
- [models/camera_head.glb](assets/models/camera_head.glb) · 5.5 MB
- [models/camera_mount.glb](assets/models/camera_mount.glb) · 5.5 MB
- [models/camera_pole.glb](assets/models/camera_pole.glb) · 8.7 KB
- [models/camera_yoke.glb](assets/models/camera_yoke.glb) · 5.5 MB
- [models/cell.scene.json](assets/models/cell.scene.json) · 4.5 KB
- [models/conveyor_belt.glb](assets/models/conveyor_belt.glb) · 1.0 MB
- [models/conveyor_frame.glb](assets/models/conveyor_frame.glb) · 8.3 MB
- [models/drop_belt.wav](assets/models/drop_belt.wav) · 9.4 KB
- [models/drop_bin.wav](assets/models/drop_bin.wav) · 38 KB
- [models/eSeries_UR3e.3mf](assets/models/eSeries_UR3e.3mf) · 601 KB
- [models/floor.glb](assets/models/floor.glb) · 3.0 MB
- [models/game-ready_security_camera.glb](assets/models/game-ready_security_camera.glb) · 5.5 MB
- [models/leaves_brush.wav](assets/models/leaves_brush.wav) · 69 KB
- [models/leaves_rustle.wav](assets/models/leaves_rustle.wav) · 172 KB
- [models/leo_rover.glb](assets/models/leo_rover.glb) · 3.6 MB
- [models/orchard.py](assets/models/orchard.py) · 186 KB
- [models/orchard.scene.json](assets/models/orchard.scene.json) · 244 KB
- [models/orchard_ground.glb](assets/models/orchard_ground.glb) · 6.0 MB
- [models/orchard_soundtrack.mp3](assets/models/orchard_soundtrack.mp3) · 2.2 MB
- [models/plastic_crate.glb](assets/models/plastic_crate.glb) · 2.2 MB
- [models/rover.glb](assets/models/rover.glb) · 2.0 MB
- [models/rover_motor.wav](assets/models/rover_motor.wav) · 129 KB
- [models/rub.wav](assets/models/rub.wav) · 125 KB
- [models/servo.wav](assets/models/servo.wav) · 125 KB
- [models/simple_rubber_conveyor.glb](assets/models/simple_rubber_conveyor.glb) · 2.9 MB
- [models/stem_strain.wav](assets/models/stem_strain.wav) · 54 KB
- [models/ur_intelliman.robot.json.gz](assets/models/ur_intelliman.robot.json.gz) · 1.4 MB
- [policies/grasp.csv](assets/policies/grasp.csv) · 2.0 KB
- [policies/grasp_grasp_20261201_1711_85.pt](assets/policies/grasp_grasp_20261201_1711_85.pt) · 5.0 MB
- [policies/grasp_place_20261201_1900_90.pt](assets/policies/grasp_place_20261201_1900_90.pt) · 5.0 MB
- [policies/grasp_reach_20261201_1535_75.pt](assets/policies/grasp_reach_20261201_1535_75.pt) · 5.0 MB
- [policies/grasp_see_20261201_1250.pt](assets/policies/grasp_see_20261201_1250.pt) · 1.4 MB
- [policies/grasp_see_20261201_1314.pt](assets/policies/grasp_see_20261201_1314.pt) · 1.4 MB
- [policies/place.csv](assets/policies/place.csv) · 1.7 KB
- [textures/esacode-logo.png](assets/textures/esacode-logo.png) · 25 KB
- [textures/preview (56).webp](assets/textures/preview%20(56).webp) · 46 KB
- [ur5e_visual_parts.npz](assets/ur5e_visual_parts.npz) · 763 KB

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
