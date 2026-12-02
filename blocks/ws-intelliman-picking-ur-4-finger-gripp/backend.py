# ── EsaSim block ──────────────────────────────────────────────────────
# IntelliMan picking (UR + 4-finger gripper) (ws-intelliman-picking-ur-4-finger-gripp) · version 49 · worker block, Python: def run(ctx)
# A UR5e with the IntelliMan four-finger gripper (compliant rubber-belt fingers, tactile pads; in the physics, with collisions) learns to see fruit and objects dropped on a moving conveyor, reach, grasp
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-02
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   policy      Files (pt, py, 3mf, npz, gz) Policies · several · optional · Camera networks and policies to carry on from, test or combine (those left on the machine by earlier runs are found by themselves); the arm's look (ur5e_visual_parts.npz: Universal Robots' UR5e visual
#   conveyor    Files (glb)               Conveyor model · optional · Make the 3D models: a conveyor 3D file (.glb), fitted to the simulated belt and drawn in place of the boxes
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   policy      Files (pt)                Network · grasp_see_<date>.pt (Learn to see) or grasp_<stage>_<date>_<success>.pt with the camera network it used; Combine a round: the combined policy
#   curve       Table (csv)               Learning curve · see.csv, reach.csv, grasp.csv, place.csv, test.csv (one row per trial) or apples.csv (one row per apple)
#   models      Files (gz, json, glb, wav) 3D models · Make the 3D models: ur_intelliman.robot.json.gz (the UR5e and the gripper) and belt_objects.robot.json.gz, the scene and its files; Apples: make the 3D models: orchard.scene.json
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   mode        select    What to do = "Learn to reach" of Learn to see | Learn to reach | Learn to grasp | Learn to place | …
#   accelerator select    Run on = "auto" of auto | NVIDIA GPU | CPU
#   round_task  number    Task in a round = 0
#   worlds      number    Cells learning at once = 1024
#   minutes     number    Minutes = 60
#   training    select    Training = "Continue" of Continue | Start over
#   live_cell   select    Live cell while learning = "No" of No | Yes
#   replay_every number    Replay every (s) = 20
#   driver      select    Test: who drives = "The learned policy" of The learned policy | The scripted controller
#   pace        number    Test pace (1 = real time) = 1
#   drop_cm     number    Test: drop height (cm) = 25
#   autoplay    select    Test: pick objects when idle = "Yes" of Yes | No
#   idle        number    Test: idle before it picks (s) = 8
#   objects     select    Test objects = "New objects only" of New objects only | All objects
#   belt_drawing select    Belt drawn = "Flat colours (3D file)" of Its own materials (3D file) | Flat colours (3D file) | Box…
#   belt_texture text      Belt texture = ""
#   seed        number    Seed = 1
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, mujoco>=3.3, mujoco-warp, warp-lang, numpy (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Conveyor grasping: an xArm with a five-fingered hand learns to see the objects coming on a conveyor belt (a camera
next to the robot), to reach them, to grasp them well (every contact force between the fingers, the palm and the
object is simulated by MuJoCo; touch sensors in the fingertips and the palm), and to put them in a bin. Then the test:
objects it never learned on, chosen in the view, in the pose chosen.

Modes: Learn to see (the camera network), Learn to reach, Learn to grasp, Learn to place (PPO, each stage carrying on
from the one before; in parallel rounds over several workers, GPU and CPU, their policies averaged), Test with new
objects, Make the 3D models. On the NVIDIA GPU (MuJoCo Warp, thousands of cells at once, with its batch renderer for
the cameras) or on the CPU (MuJoCo). The xArm 6 and the hand are simulated bodies: every contact is a force."""
import sys as _sys
import types as _types

_SOURCES = {}
_SOURCES['scene'] = r'''# ── the cell: belt, bin, camera, the xArm with the hand on its flange, and the objects ───────────────────────────────
# World frame: the xArm's base at the origin, z up, metres. The belt runs along x in front of the robot (objects come
# from +x and travel towards -x); the bin is next to the belt, downstream; the camera is on a pole beside the robot.
import math

import numpy as np

# the conveyor is the project's 3D file (models/simple_rubber_conveyor.glb) at its own proportions: in the file it is
# 2.00 m long, 0.94 m wide overall, its rubber belt 0.65 m wide with its top 0.714 m above the floor; it is scaled
# alike in every direction (CONV_S) so that the belt's top is level with the top of the xArm's 75 cm pedestal
CONV_S = 0.75 / 0.714
BELT_TOP = 0.0                                   # the belt's top surface (the world's z = 0: the pedestal's top)
BELT_CY = 0.63                                   # the conveyor's centre line (y)
BELT_W = 0.650 * CONV_S                          # the rubber belt's width (0.68 m)
BELT_Y = 0.48                                    # the lane the objects are put in (y): 19 cm in from the belt's edge on the robot's
                                                 # side (nearer the edge they ended up against its rail), where the arm still
                                                 # turns the hand as a grasp needs
RAIL_NEAR = (-0.486 * CONV_S, -0.329 * CONV_S)   # the side frames beside the belt (y, from the centre line), as in the file:
RAIL_FAR = (0.329 * CONV_S, 0.457 * CONV_S)      # their tops 3.7 cm above the belt
RAIL_TOP = 0.035 * CONV_S
SEE_Y0 = 0.42                                    # (the camera network's reference across the belt: where the lane was when it learned)
BELT_X0 = 0.2                                    # belt centre (x): the conveyor runs from BELT_START_X to BELT_END_X
BELT_HALF_LEN = 1.0 * CONV_S
BELT_START_X, BELT_END_X = BELT_X0 + BELT_HALF_LEN, BELT_X0 - BELT_HALF_LEN
SPAWN_X = (0.28, 0.93)                           # (training) where objects are put on the belt, upstream of the robot
TEST_SPAWN_X = BELT_START_X - 0.25               # (the test) dropped near the start of the belt, far enough in that it
                                                 # does not bounce off its end; it travels the whole way to the robot
EXIT_X = BELT_END_X - 0.10                       # past here an object has gone off the end of the belt (and falls)
BELT_V = (0.05, 0.10)                            # the belt's speed (m/s) in training
BASE_POS = np.array([0.0, 0.0, 0.25])           # the UR5e's base on its pedestal, 25 cm above the belt and 10 cm nearer it than
                                                 # the xArm's was: with the gripper's 26 cm the arm reaches the whole middle of
                                                 # the lane (x -0.35 to +0.35 m) low on the belt at any turn of the hand
BIN_C = np.array([-0.42, -0.12, 0.0])            # bin floor centre: beside the robot, downstream, clear of the conveyor
BIN_HALF = (0.12, 0.09)                          # inner half sizes
BIN_WALL, BIN_H = 0.010, 0.10
CAM_POS = np.array([0.24, 1.12, 0.78])           # the camera on its pole across the belt, looking back at it: out of the arm's
                                                 # reach (1.18 m from its shoulder), the arm coming in from the other side
CAM_LOOK = np.array([0.24, 0.42, 0.0])
CAM_FOVY = 58.0
CAM_W, CAM_H = 96, 72
BASE_YAW = math.pi / 2                           # the arm's base turned a quarter (its shoulder's lateral offset towards the belt)
HOME = np.array([0.12, 0.22, 0.30])              # the grasp point's rest pose (the hand level: fingers down)
# ── the robot: a Universal Robots UR5e, and on its flange the IntelliMan four-finger gripper ────────────────────────
# The arm's kinematics (mm and rad: each joint's place and turn in the frame of the one before; every joint turns about
# its own z), as Universal Robots' description of the UR5e has them (its DH parameters: d1 162.5, a2 -425, a3 -392.2,
# d4 133.3, d5 99.7, d6 99.6 mm). The last frame is the tool flange (tool0): its z out of the flange.
UR5E = [((0.0, 0.0, 162.5), (0.0, 0.0, 0.0)), ((0.0, 0.0, 0.0), (1.5707963, 0.0, 0.0)), ((-425.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((-392.2, 0.0, 133.3), (0.0, 0.0, 0.0)), ((0.0, -99.7, 0.0), (1.5707963, 0.0, 0.0)), ((0.0, 99.6, 0.0), (-1.5707963, 0.0, 0.0))]
UR5E_LIM = [(-360.0, 360.0), (-360.0, 360.0), (-180.0, 180.0), (-360.0, 360.0), (-360.0, 360.0), (-360.0, 360.0)]   # degrees
ARM_MASS = (3.761, 8.058, 2.846, 1.37, 1.30, 0.365)              # kg (Universal Robots' figures)
ARM_TORQUE = (150.0, 150.0, 150.0, 28.0, 28.0, 28.0)             # N m: the UR5e's joint sizes (size 3 base to elbow, size 1 wrists)
# each link's contact capsules in its own frame (m: from, to, radius), fitted to the UR5e's meshes: its tubes run beside
# the joint lines (the upper arm 138 mm along the shoulder's axis), its housings round the joints
ARM_CAPS = [[((0.0, -0.005, -0.02), (0.0, -0.005, 0.03), 0.066)],                                           # shoulder
            [((-0.03, 0.0, 0.138), (-0.43, 0.0, 0.138), 0.058), ((0.0, 0.0, 0.07), (0.0, 0.0, 0.15), 0.062)],  # upper arm
            [((-0.03, 0.0, 0.006), (-0.37, 0.0, 0.006), 0.045), ((0.0, 0.0, -0.04), (0.0, 0.0, 0.05), 0.058)], # forearm
            [((0.0, -0.01, -0.02), (0.0, 0.01, -0.02), 0.05)],                                                  # wrist 1
            [((0.0, -0.015, -0.004), (0.0, 0.015, -0.004), 0.045)],                                             # wrist 2
            [((0.0, 0.0, -0.035), (0.0, 0.0, -0.012), 0.038)]]                                                  # wrist 3
# the UR5e's own meshes (Universal Robots' ROS 2 description, BSD-3): for the camera and the 3D view; each link's mesh
# placed in its frame as the description places it (x, y, z, roll, pitch, yaw)
UR_MESH_URL = "https://raw.githubusercontent.com/UniversalRobots/Universal_Robots_ROS2_Description/rolling/meshes/ur5e/collision/%s.stl"
UR_LINKS = ["base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3"]
UR_MESH_OFF = {"base": (0, 0, 0, 0, 0, 3.1415927), "shoulder": (0, 0, 0, 0, 0, 3.1415927), "upperarm": (0, 0, 0.138, 1.5707963, 0, -1.5707963),
               "forearm": (0, 0, 0.007, 1.5707963, 0, -1.5707963), "wrist1": (0, 0, -0.127, 1.5707963, 0, 0), "wrist2": (0, 0, -0.0997, 0, 0, 0),
               "wrist3": (0, -0.0005, -0.0989, 1.5707963, 0, 0)}
# the gripper on the flange: its base frame is the flange's (z out of it, towards the fingers). The "hand" frame the
# task steers is the flange turned half a turn about x: z up and the fingers down when the hand is level, x the line
# along which the finger pairs close against each other. The grasp point: between the four tactile pads.
R_FH = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
P_FH = np.array([0.0, 0.0, 0.0])
TCP_LEN = 0.258                                   # the flange to the pads' centres (m)
GRASP_PT = (0.0, 0.0, -TCP_LEN)                   # in the hand's frame
# the gripper's collision boxes per link (pos 3, quat 4, half sizes 3; m): one oriented box per convex hull of the CAD
GRIP_BOXES = {
    "finger_base": [(-0.00602, -0, 0.00725, 0.70711, 0, 0.70711, -0, 0.00723, 0.01006, 0.01396), (-0.00607, 0.00041, 0.03475, -0.00017, 0.69652, 0.71754, -0.00017, 0.01008, 0.01425, 0.01723), (-0.02579, -0, 0.01409, 0, -0, 1, 0, 0.00581, 0.01363, 0.02705), (-0.00335, -0.00252, 0.03664, 0.7073, 3e-05, -0.0001, -0.70692, 0.00797, 0.01133, 0.01526), (-0.07212, 0.00011, 0.03285, 0.00816, 0.99996, -0.00176, 0.00114, 0.00822, 0.01397, 0.01845), (-0.03619, 0, 0.01714, 0.0001, -1e-05, 0, 1, 0.00752, 0.01448, 0.03011), (-0.0589, 0.00294, 0.02206, 0.09681, 0.9953, 0, 0, 0.00662, 0.01539, 0.03671), (-0.07291, -0, 0.00705, 0.70711, 0.70711, -0, -0, 0.00739, 0.0075, 0.01448), (-0.04337, -1e-05, 0.05561, 0.5, 0.5, 0.5, 0.5, 0.0038, 0.00908, 0.01166), (-0.04938, 0, 0.01677, 0, 0, 1, 0, 0.00566, 0.01448, 0.02975)],
    "finger_phalanx": [(-0.01368, 0.00195, 0.03779, -0.05561, -0.00021, 0.99844, -0.00428, 0.00451, 0.01247, 0.01847), (-1e-05, 0.00586, 0.00124, 0, 0.70711, -0.70711, -0, 0.00861, 0.01294, 0.01418), (-0.00083, 0.00551, 0.06466, 0.70711, 0, 0.70711, -0, 0.00827, 0.00895, 0.00949), (-0.00279, -0.00896, 0.02978, 0.70659, 0.02725, -0.02723, -0.70657, 0.00551, 0.01346, 0.04283), (-3e-05, 0.00724, 0.01694, 0.70711, 0, 0.70711, -0, 0.00218, 0.00723, 0.01184), (0.00018, -0.00447, 0.02176, 0.00284, 0.7071, -0.7071, -0.00284, 0.00447, 0.01293, 0.03469), (-4e-05, 0.00862, 0.03775, 0.70711, -4e-05, 4e-05, 0.70711, 0.00585, 0.01157, 0.01863), (-4e-05, 0.00353, 0.03739, 0, 0.70711, 0.70711, 0, 0.00353, 0.01157, 0.01827)],
    "finger_tip": [(0.02773, 0.00762, -0.00076, 0.49998, 0.50003, -0.49998, -0.50002, 0.0027, 0.00877, 0.02138), (0.02775, -0, 0.00881, -0.00019, 0.08476, 0.00013, 0.9964, 0.00593, 0.01032, 0.01852), (0.0447, 1e-05, -0.00517, -0.15181, -0.15181, 0.69062, -0.69062, 0.00203, 0.00216, 0.0058), (0.04004, -0, 0.01358, 0.5, 0.5, 0.5, -0.5, 0.00558, 0.00897, 0.01032), (0.02764, -0.00761, -0.00075, 0.50017, 0.50046, 0.50004, 0.49933, 0.00272, 0.00877, 0.02136), (0.04004, -0.00645, 0.03399, -3e-05, -0.70711, 0.70711, 3e-05, 0.00386, 0.00897, 0.01483), (0.04005, 0.00671, 0.03399, -0.00021, 0.70711, 0.70711, -0.00021, 0.0036, 0.00897, 0.01483), (0.00739, 0, -0.0005, -0.5, 0.5, 0.5, -0.5, 0.00491, 0.00832, 0.01522), (0.04107, -0.00021, 0.03399, -0.70711, 2e-05, -2e-05, 0.70711, 0.00445, 0.00794, 0.01483), (0.03961, -0.00044, -0.00069, -0.50007, -0.49993, 0.49993, 0.50007, 0.00535, 0.00869, 0.00939)],
    "gripper_body": [(-0.00654, 0.00016, 0.12858, 0.65218, -0.27324, 0.65218, 0.27324, 0.01079, 0.03664, 0.03714), (-0.0001, -4e-05, 0.11414, 0.58472, 0.39762, 0.58472, -0.39762, 0.00732, 0.04299, 0.04321), (-0.00556, -0.01401, 0.01694, 0.4844, 0.51764, 0.48062, -0.51614, 0.01548, 0.03222, 0.04928), (0.00078, 0.03369, 0.04869, -0.5, -0.5, 0.5, 0.5, 0.00956, 0.01728, 0.0365), (-0.02371, -0.00275, 0.08106, 0.50454, 0.49542, 0.50454, -0.49542, 0.01508, 0.01944, 0.04059), (-6e-05, 5e-05, 0.09161, -0.57773, 0.40779, 0.57805, 0.40718, 0.01526, 0.04308, 0.04319), (0.00021, -4e-05, 0.07777, -0.32528, 0.62771, -0.38426, -0.59373, 0.01584, 0.0415, 0.04418), (-0.00906, -0.01031, 0.04291, 0.00729, 0.77512, -0.00594, -0.63174, 0.0146, 0.02703, 0.03377), (-0.02614, -0.01963, 0.05831, -0.5, 0.5, -0.5, -0.5, 0.00767, 0.01745, 0.02271), (0.00174, -0.01305, 0.04864, 0.70822, 0.70539, 0.02061, 0.02053, 0.01212, 0.01729, 0.02997), (0.02659, -0.00971, 0.03376, 0.99984, -0.0014, 4e-05, -0.01756, 0.01192, 0.03159, 0.03219), (-0.00292, 0.0167, 0.04869, 0.49999, 0.50001, 0.50001, 0.49999, 0.01361, 0.01728, 0.04032)],
}
# the gripper (IntelliMan v2, from its CAD): the chassis (an ATI force/torque sensor, two spread motors, their gears),
# and four fingers. Each finger: its base turns about the vertical (spread: finger1 and finger2 on one motor through a
# 1:1 gear pair, finger3 and finger4 on the other; 0 = the pairs parallel, apart up to 90 degrees from each other), its
# phalanx about the knuckle (one XC330 per finger; + closes), and its fingertip, with a tactile pad, on the phalanx's
# end. The fingertip is held by a rubber belt from a pin on the finger's base to a pin on the fingertip: straight, it
# keeps the pad parallel to the finger's base (a parallelogram); pushed by an object it bows, and the fingertip turns in
# round the object. The belt: GRIP_NSEG rigid segments with bending springs, 10 mm of bend at 10 N (calibrated).
GRIP_FINGERS = [("f1", (-0.015, 0.015, 0.116324), 0.0, 1.0, -0.785398), ("f2", (-0.015, -0.015, 0.116324), 0.0, -1.0, -0.785398),
                ("f3", (0.015, -0.015, 0.116324), 3.1415927, 1.0, -1.5), ("f4", (0.015, 0.015, 0.116324), 3.1415927, -1.0, -1.5)]
GRIP_KNUCKLE, GRIP_TIP, GRIP_BELT = (-0.0446927, 0.0, 0.05175), (0.0, 0.0, 0.065), (0.0, 0.0, 0.0465)
GRIP_FLEX = (-0.7, 0.9)                          # knuckle range (rad); the opposite pads meet at about +0.18
GRIP_NSEG, GRIP_BELT_K = 6, 0.51                 # belt segments; bending spring per hinge (N m/rad)
GRIP_SERVO_KP, GRIP_SERVO_TORQUE = 4.0, 0.9      # Dynamixel XC330 (N m/rad, N m)
GRIP_PAD = ((0.0467, 0.0, 0.028), (0.0025, 0.0098, 0.0205))     # the tactile pad (fingertip frame): box centre, half sizes
GRIP_PAD_SITE = ((0.0472, 0.0, 0.028), (0.0035, 0.0100, 0.0210))
GRIP_INERTIA = {  # CAD masses (kg), centres of mass, inertia (ixx iyy izz ixy ixz iyz)
    "body": (0.74144, (-0.000231, -0.001313, 0.063009), (1.6873e-03, 1.5959e-03, 6.5018e-04, -1.0969e-06, 1.1286e-05, -4.4957e-05)),
    "finger_base": (0.1026, (-0.042797, 0.0, 0.019362), (3.2021e-05, 8.2281e-05, 5.8821e-05, -1.3137e-09, -4.5105e-06, -1.0897e-07)),
    "finger_phalanx": (0.048254, (-0.000839, 0.0, 0.029267), (2.8276e-05, 2.6779e-05, 5.5402e-06, 1.7751e-08, 5.2557e-07, -5.1487e-09)),
    "finger_tip": (0.031474, (0.032536, 0.0, 0.012326), (9.0564e-06, 1.3045e-05, 6.0958e-06, -4.8492e-10, -3.0429e-06, -1.4677e-09)),
}
GRIP_BELT_MASS = 0.0088977
# what the policy moves: the hand's pose (the arm's six servos take it there) and six gripper commands: each finger's
# flexion (0 open, 1 closed) and the two spreads (0 the pairs parallel, 1 at 90 degrees: four fingers round a fruit)
FLEX_OPEN, FLEX_CLOSED = GRIP_FLEX
SPREAD_FULL = 0.785398
FINGER_NAMES = ["f1", "f2", "f3", "f4"]
TOUCH_NAMES = ["%s_pad" % f for f in FINGER_NAMES] + ["%s_belt" % f for f in FINGER_NAMES]   # what the robot feels
TOUCH_SITES = ["%s_pad" % f for f in FINGER_NAMES] + ["%s_belt%d" % (f, k) for f in FINGER_NAMES for k in range(GRIP_NSEG)]
HAND = "intelliman"
SIDE = 1
XARM6, XARM6_LIM = UR5E, UR5E_LIM                # (the rest of the block knows the arm's kinematics by these names)
DIGITS = FINGER_NAMES
N_SLOT = {"box": 3, "cylinder": 3, "sphere": 2, "capsule": 3, "ellipsoid": 1}
SLOT_ORDER = [t for t in ("box", "cylinder", "sphere", "capsule", "ellipsoid") for _ in range(N_SLOT[t])]


def _f(v):
    return " ".join("%.6g" % x for x in v)


def _cam_dir(pos, look):
    v = np.asarray(look, float) - np.asarray(pos, float)
    return v / np.linalg.norm(v)


def _cam_back(pos, look):
    """the horizontal way the camera looks (its pole stands the other way, behind it)"""
    v = (np.asarray(look, float) - np.asarray(pos, float))[:2]
    return v / np.linalg.norm(v)


def quat_from_euler(rx, ry, rz):
    """w x y z of the rotation rz(about z) * ry * rx (radians)"""
    cx, sx, cy, sy, cz, sz = math.cos(rx / 2), math.sin(rx / 2), math.cos(ry / 2), math.sin(ry / 2), math.cos(rz / 2), math.sin(rz / 2)
    return (cz * cy * cx + sz * sy * sx, cz * cy * sx - sz * sy * cx, cz * sy * cx + sz * cy * sx, sz * cy * cx - cz * sy * sx)


def part_quat(eul):
    """a part's orientation from (x, y, z) angles in degrees, applied x, then y, then z about the object's axes
    (R = Rz Ry Rx: a lying capsule (0, 90, 0) turned by z degrees about the vertical)"""
    rx, ry, rz = [math.radians(e) for e in eul]
    return quat_from_euler(rx, ry, rz)


def look_xyaxes(pos, look, up=(0, 0, 1)):
    f = np.asarray(look, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up); x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return list(x) + list(y)


# ── the objects ─────────────────────────────────────────────────────────────────────────────────────────────────────
# Each object: parts (type, MuJoCo size, position, euler angles in degrees) in its own frame (resting upright, z up,
# origin inside it) and a colour. Sizes are MuJoCo's: box half-sizes, cylinder/capsule (radius, half-length),
# sphere (radius), ellipsoid (radii). The robot learns on TRAIN; TEST are new to it.
def P(t, size, pos=(0, 0, 0), eul=(0, 0, 0)):
    return (t, tuple(size), tuple(pos), tuple(eul))


TRAIN = {
    "cube": ("Cube", [P("box", (0.024, 0.024, 0.024))], (0.85, 0.25, 0.20)),
    "brick": ("Brick", [P("box", (0.060, 0.024, 0.020))], (0.78, 0.36, 0.22)),
    "tall_box": ("Tall box", [P("box", (0.024, 0.024, 0.050))], (0.25, 0.55, 0.85)),
    "flat_box": ("Flat box", [P("box", (0.050, 0.038, 0.013))], (0.90, 0.75, 0.25)),
    "can": ("Can", [P("cylinder", (0.032, 0.040))], (0.80, 0.80, 0.82)),
    "rod": ("Rod", [P("cylinder", (0.014, 0.075))], (0.35, 0.75, 0.40)),
    "disc": ("Disc", [P("cylinder", (0.040, 0.012))], (0.55, 0.40, 0.75)),
    "ball": ("Ball", [P("sphere", (0.034,))], (0.95, 0.55, 0.15)),
    "small_ball": ("Small ball", [P("sphere", (0.024,))], (0.20, 0.70, 0.75)),
    "capsule": ("Capsule", [P("capsule", (0.020, 0.040))], (0.85, 0.30, 0.55)),
    "egg": ("Egg", [P("ellipsoid", (0.028, 0.028, 0.040))], (0.92, 0.88, 0.75)),
    "l_block": ("L block", [P("box", (0.045, 0.018, 0.018), (0.0, 0, 0)), P("box", (0.018, 0.035, 0.018), (0.027, 0.053, 0))], (0.30, 0.45, 0.80)),
    "t_block": ("T block", [P("box", (0.050, 0.016, 0.018)), P("box", (0.016, 0.040, 0.018), (0, -0.056, 0))], (0.75, 0.25, 0.30)),
    "mug": ("Mug", [P("cylinder", (0.034, 0.042)), P("capsule", (0.008, 0.022), (0.046, 0, 0))], (0.92, 0.92, 0.90)),
    "bottle": ("Bottle", [P("cylinder", (0.030, 0.050)), P("cylinder", (0.012, 0.020), (0, 0, 0.068)), P("cylinder", (0.014, 0.006), (0, 0, 0.092))], (0.30, 0.65, 0.45)),
    "dumbbell": ("Dumbbell", [P("capsule", (0.012, 0.040), (0, 0, 0), (0, 90, 0)), P("sphere", (0.026,), (-0.058, 0, 0)), P("sphere", (0.026,), (0.058, 0, 0))], (0.35, 0.35, 0.40)),
    "hammer": ("Mallet", [P("capsule", (0.011, 0.060), (0, 0, 0), (0, 90, 0)), P("box", (0.018, 0.035, 0.022), (0.075, 0, 0.004))], (0.62, 0.45, 0.30)),
    "cross": ("Cross", [P("box", (0.050, 0.014, 0.016)), P("box", (0.014, 0.050, 0.016))], (0.25, 0.60, 0.60)),
}
TEST = {
    "banana": ("Banana", [P("capsule", (0.016, 0.030), (0, 0, 0), (0, 90, 0)), P("capsule", (0.015, 0.026), (0.050, 0.016, 0), (0, 90, 35)), P("capsule", (0.015, 0.026), (-0.050, 0.016, 0), (0, 90, -35))], (0.98, 0.85, 0.25)),
    "cone": ("Stepped cone", [P("cylinder", (0.036, 0.014), (0, 0, -0.028)), P("cylinder", (0.026, 0.014), (0, 0, 0)), P("cylinder", (0.015, 0.014), (0, 0, 0.028))], (0.95, 0.45, 0.10)),
    "drill": ("Drill", [P("box", (0.048, 0.020, 0.024), (0, 0, 0.026)), P("box", (0.016, 0.018, 0.040), (-0.024, 0, -0.030)), P("cylinder", (0.010, 0.016), (0.062, 0, 0.026), (0, 90, 0))], (0.20, 0.55, 0.30)),
    "pear": ("Pear", [P("sphere", (0.034,), (0, 0, -0.012)), P("sphere", (0.022,), (0, 0, 0.032))], (0.65, 0.80, 0.30)),
    "spray": ("Spray can", [P("cylinder", (0.026, 0.065)), P("cylinder", (0.010, 0.010), (0, 0, 0.073))], (0.85, 0.20, 0.25)),
    "u_block": ("U block", [P("box", (0.050, 0.014, 0.018)), P("box", (0.014, 0.032, 0.018), (-0.036, 0.042, 0)), P("box", (0.014, 0.032, 0.018), (0.036, 0.042, 0))], (0.55, 0.30, 0.70)),
    "plank": ("Plank", [P("box", (0.085, 0.020, 0.010))], (0.70, 0.55, 0.35)),
    "big_egg": ("Flat egg", [P("ellipsoid", (0.042, 0.030, 0.024))], (0.85, 0.75, 0.60)),
    "duck": ("Duck", [P("ellipsoid", (0.040, 0.030, 0.026)), P("sphere", (0.019,), (0.028, 0, 0.034)), P("capsule", (0.007, 0.010), (0.050, 0, 0.032), (0, 90, 0))], (0.98, 0.82, 0.10)),
    "torch": ("Torch", [P("cylinder", (0.016, 0.055)), P("cylinder", (0.026, 0.018), (0, 0, 0.068))], (0.25, 0.25, 0.30)),
    "z_block": ("Z block", [P("box", (0.014, 0.040, 0.016)), P("box", (0.030, 0.014, 0.016), (0.040, 0.026, 0)), P("box", (0.030, 0.014, 0.016), (-0.040, -0.026, 0))], (0.30, 0.70, 0.55)),
    "pill": ("Pill bottle", [P("cylinder", (0.022, 0.035)), P("cylinder", (0.026, 0.010), (0, 0, 0.044))], (0.92, 0.55, 0.20)),
}


def assign_slots(parts):
    """parts -> the geom slots they use: list of (slot index, part)"""
    used = {t: 0 for t in N_SLOT}
    out = []
    for prt in parts:
        t = prt[0]
        k = used[t]
        if k >= N_SLOT[t]:
            raise ValueError("too many %s parts" % t)
        used[t] += 1
        out.append(([i for i, s in enumerate(SLOT_ORDER) if s == t][k], prt))
    return out


# ── the model (MJCF) ────────────────────────────────────────────────────────────────────────────────────────────────
def rpy_quat(r, p, y):
    """w x y z of R = Rz(y) Ry(p) Rx(r)"""
    return quat_from_euler(r, p, y)


def mat_quat(R):
    R = np.asarray(R, float)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return (w, x, y, z)


# ── the model's arm and gripper (MJCF) ──────────────────────────────────────────────────────────────────────────────
# the UR5e's own link meshes for the camera, {name: (vertices (m), faces)}: set by the block (viz.camera_arm_meshes) from
# Universal Robots' files before the cell is built; without them the camera sees the contact capsules instead
ARM_MESHES = None


def arm_meshes_xml():
    """the arm's link meshes, inline"""
    out = []
    for name, (v, f) in (ARM_MESHES or {}).items():
        out.append('<mesh name="xarm_%s" inertia="shell" vertex="%s" face="%s"/>' % (name, " ".join("%.4f" % x for x in v.reshape(-1)), " ".join(str(int(x)) for x in f.reshape(-1))))
    return "\n".join(out)


def arm_open_xml():
    """the UR5e: six links on its six joints (position servos, stiff, with the torques its joints have, gravity
    compensated as its controller does), each with contact capsules fitted to its housings and tubes; then the gripper
    on the flange. The arm and the gripper collide with the belt, its rails, the bin, the pedestal and the object."""
    meshes = bool(ARM_MESHES)
    # (contact bits: 2, the cell and the objects see it; 8, the arm's links and the gripper's chassis collide with one
    # another, so the arm cannot pass through itself. MuJoCo leaves out each link with its own parent)
    ag = 'contype="10" conaffinity="9" condim="3" friction="0.6 0.01 0.001" group="%d"' % (3 if meshes else 0)
    vis = 'contype="0" conaffinity="0" group="1" density="0" rgba="0.93 0.94 0.95 1"'
    s = []
    for i, ((xyz, rpy), lim) in enumerate(zip(XARM6, XARM6_LIM)):
        p = np.array(xyz) / 1000.0
        s.append('<body name="link%d" pos="%s" quat="%s" gravcomp="1">' % (i + 1, _f(p), _f(rpy_quat(*rpy))))
        s.append('<joint name="j%d" type="hinge" axis="0 0 1" range="%g %g" armature="%g" damping="%g"/>' % (i + 1, math.radians(lim[0]), math.radians(lim[1]), 0.4 if i < 3 else 0.1, 4 if i < 3 else 1))
        s.append('<inertial pos="0 0 0" mass="%g" diaginertia="0.02 0.02 0.015"/>' % ARM_MASS[i])
        if meshes:
            s.append('<geom name="arm%d_vis" type="mesh" mesh="xarm_link%d" %s/>' % (i + 1, i + 1, vis))
        for k, (a, b, r) in enumerate(ARM_CAPS[i]):
            s.append('<geom name="arm%d_%d" type="capsule" fromto="%s %s" size="%g" rgba="0.94 0.95 0.96 1" %s/>' % (i + 1, k, _f(a), _f(b), r, ag))
    s.append('<body name="hand" pos="%s" quat="%s">' % (_f(P_FH), _f(mat_quat(R_FH))))
    return "\n".join(s)


def arm_close_xml():
    return "</body>" + "</body>" * len(XARM6)


def _inertial(key):
    m, c, I = GRIP_INERTIA[key]
    return '<inertial mass="%g" pos="%s" fullinertia="%s"/>' % (m, _f(c), _f(I))


def _boxes(link, cls):
    return "".join('<geom type="box" pos="%s" quat="%s" size="%s" %s/>' % (_f(b[0:3]), _f(b[3:7]), _f(b[7:10]), cls) for b in GRIP_BOXES[link])


def hand_xml():
    """the UR5e, and on its flange the IntelliMan gripper: its fingers, its rubber belts and its pads are bodies with
    real contacts. Contact bits: the chassis 2/1 (the object and the cell, not the arm); the fingers 6/5 (also each
    other: the fingertips meet where the real ones do)"""
    cg = 'contype="10" conaffinity="9" condim="3" friction="0.6 0.005 0.0001" solref="%s" solimp="%s" rgba="0.55 0.57 0.6 1"' % (HAND_SOLREF, HAND_SOLIMP)
    fg = 'contype="6" conaffinity="5" condim="3" friction="0.6 0.005 0.0001" solref="%s" solimp="%s" rgba="0.75 0.75 0.78 1"' % (HAND_SOLREF, HAND_SOLIMP)
    pg = 'contype="6" conaffinity="5" condim="%d" friction="1.2 0.02 0.002" priority="1" solref="%s" solimp="%s" rgba="0.1 0.8 0.8 1"' % (HAND_CONDIM, HAND_SOLREF, HAND_SOLIMP)
    bg = 'contype="6" conaffinity="5" condim="4" friction="1.0 0.01 0.001" solref="%s" solimp="%s" rgba="0.08 0.08 0.08 1"' % (HAND_SOLREF, HAND_SOLIMP)
    seg = 0.065 / GRIP_NSEG
    m_seg = GRIP_BELT_MASS / GRIP_NSEG
    s = [arm_open_xml()]
    s.append('<site name="grasp" pos="%s" size="0.006" rgba="1 0 0 0"/>' % _f(GRASP_PT))
    s.append('<body name="gripper_base" quat="0 1 0 0">' + _inertial("body") + _boxes("gripper_body", cg))
    for name, xyz, yaw, ax, lo in GRIP_FINGERS:
        s.append('<body name="%s_base" pos="%s" euler="0 0 %g">' % (name, _f(xyz), yaw) + _inertial("finger_base"))
        s.append('<joint name="%s_spread" type="hinge" axis="0 0 %g" range="%g 0" damping="0.1" armature="0.002" frictionloss="0.005"/>' % (name, ax, lo))
        s.append(_boxes("finger_base", fg))
        # the belt: from the pin on the finger's base, segments with bending springs; its end tied to the fingertip's pin
        s.append('<body name="%s_belt0" pos="%s">' % (name, _f(GRIP_BELT)))
        for k in range(GRIP_NSEG):
            if k:
                s.append('<body name="%s_belt%d" pos="0 0 %g">' % (name, k, seg))
            s.append('<inertial mass="%g" pos="0 0 %g" diaginertia="%g %g %g"/>' % (m_seg, seg / 2, m_seg * seg * seg / 12, m_seg * seg * seg / 12, m_seg * 1e-5))
            if k == 0:
                s.append('<joint name="%s_belt_pin" type="hinge" axis="0 1 0" damping="0.002" armature="1e-5"/>' % name)
            else:
                s.append('<joint name="%s_bend%d" type="hinge" axis="0 1 0" range="-1.2 1.2" stiffness="%g" damping="0.004" armature="2e-5"/>' % (name, k, GRIP_BELT_K))
            s.append('<geom type="box" pos="0 0 %g" size="0.004 0.006 %g" %s/>' % (seg / 2, seg / 2 * 0.999, bg))
            s.append('<site name="%s_belt%d" type="box" pos="0.001 0 %g" size="0.0055 0.0065 %g" rgba="0 0 0 0"/>' % (name, k, seg / 2, seg / 2))
        s.append('<site name="%s_belt_end" pos="0 0 %g" size="0.002" rgba="0 0 0 0"/>' % (name, seg))
        s.append("</body>" * GRIP_NSEG)
        # the phalanx on the knuckle, the fingertip on its end
        s.append('<body name="%s_phalanx" pos="%s">' % (name, _f(GRIP_KNUCKLE)) + _inertial("finger_phalanx"))
        s.append('<joint name="%s_flex" type="hinge" axis="0 1 0" range="%g %g" damping="0.05" armature="0.002" frictionloss="0.005"/>' % (name, GRIP_FLEX[0], GRIP_FLEX[1]))
        s.append(_boxes("finger_phalanx", fg))
        s.append('<body name="%s_tip" pos="%s">' % (name, _f(GRIP_TIP)) + _inertial("finger_tip"))
        s.append('<joint name="%s_tip" type="hinge" axis="0 1 0" range="%g %g" damping="0.01" armature="0.0005"/>' % (name, -GRIP_FLEX[1], -GRIP_FLEX[0]))
        s.append(_boxes("finger_tip", fg))
        s.append('<geom name="%s_pad" type="box" pos="%s" size="%s" %s/>' % (name, _f(GRIP_PAD[0]), _f(GRIP_PAD[1]), pg))
        s.append('<site name="%s_pad" type="box" pos="%s" size="%s" rgba="0 0 0 0"/>' % (name, _f(GRIP_PAD_SITE[0]), _f(GRIP_PAD_SITE[1])))
        s.append('<site name="%s_belt_pin" pos="0.0446927 0 -0.00525" size="0.002" rgba="0 0 0 0"/>' % name)
        s.append("</body></body></body>")
    s.append("</body>")
    s.append(arm_close_xml())
    return "\n".join(s)


def gripper_contact_xml():
    """what the gripper does not collide with in itself (the gears inside the chassis, the parts of one finger)"""
    # (the arm's shoulder housing sits on its base: the base is fixed to the world, so MuJoCo does not leave this
    # parent and child pair out by itself; touching, the base held the shoulder's turn by friction)
    e = ['<exclude body1="arm_mount" body2="link1"/>',
         '<exclude body1="link6" body2="gripper_base"/>', '<exclude body1="link5" body2="gripper_base"/>']   # (the flange, and the wrist round it)
    for name, *_ in GRIP_FINGERS:
        e.append('<exclude body1="gripper_base" body2="%s_base"/>' % name)
        e.append('<exclude body1="%s_base" body2="%s_tip"/>' % (name, name))
        for k in range(GRIP_NSEG):
            for b in ("base", "phalanx", "tip"):
                if not (k == 0 and b == "base"):
                    e.append('<exclude body1="%s_belt%d" body2="%s_%s"/>' % (name, k, name, b))
            for k2 in range(k + 2, GRIP_NSEG):
                e.append('<exclude body1="%s_belt%d" body2="%s_belt%d"/>' % (name, k, name, k2))
    for a, b in (("f1", "f2"), ("f3", "f4")):
        e.append('<exclude body1="%s_base" body2="%s_base"/>' % (a, b))
        e.append('<exclude body1="%s_phalanx" body2="%s_base"/>' % (a, b))
        e.append('<exclude body1="%s_phalanx" body2="%s_base"/>' % (b, a))
    return "\n".join(e)


def gripper_equality_xml():
    """the spread gears (finger2 with finger1, finger4 with finger3) and each belt's end on its fingertip's pin"""
    e = ['<joint joint1="f2_spread" joint2="f1_spread" polycoef="0 1 0 0 0"/>', '<joint joint1="f4_spread" joint2="f3_spread" polycoef="0 1 0 0 0"/>']
    for name, *_ in GRIP_FINGERS:
        e.append('<connect site1="%s_belt_end" site2="%s_belt_pin" solref="0.004 1" solimp="0.95 0.99 0.001"/>' % (name, name))
    return "\n".join(e)


HAND_JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]           # (the arm's joints: they place the hand)
FINGER_JOINTS = ["f1_flex", "f2_flex", "f3_flex", "f4_flex", "f1_spread", "f3_spread"]   # (the gripper's six servos)
GRIP_SENSE_JOINTS = ["%s_flex" % f for f in FINGER_NAMES] + ["f1_spread", "f3_spread"] + ["%s_tip" % f for f in FINGER_NAMES]


# the gripper's servos (Dynamixel XC330) and the feel of its contacts
FINGER_KP, FINGER_KV, FINGER_FORCE = GRIP_SERVO_KP, 0.1, GRIP_SERVO_TORQUE
HAND_CONDIM, HAND_SOLREF, HAND_SOLIMP = 6, "0.004 1", "0.95 0.99 0.001 0.5 2"
OBJ_SOLREF = "0.004 1"
ARM_KP, ARM_KV = (3000, 400), (90, 12)                    # the shoulder and elbow joints, the wrist joints
IMPRATIO = 5
TIMESTEP = 0.002                                         # (s) the physics step: CTRL_DT / TIMESTEP of them per control step


def actuators_xml():
    a = []
    for i, j in enumerate(HAND_JOINTS):
        lo, hi = XARM6_LIM[i]
        a.append('<position name="a_%s" joint="%s" kp="%g" kv="%g" forcerange="-%g %g" ctrlrange="%g %g"/>'
                 % (j, j, ARM_KP[0] if i < 3 else ARM_KP[1], ARM_KV[0] if i < 3 else ARM_KV[1], ARM_TORQUE[i], ARM_TORQUE[i], math.radians(lo), math.radians(hi)))
    for j in FINGER_JOINTS:
        rng = "%g %g" % GRIP_FLEX if j.endswith("flex") else ("-0.785398 0" if j.startswith("f1") else "-1.5 0")
        a.append('<position name="a_%s" joint="%s" kp="%g" kv="%g" forcerange="-%g %g" ctrlrange="%s"/>' % (j, j, FINGER_KP, FINGER_KV, FINGER_FORCE, FINGER_FORCE, rng))
    a.append('<velocity name="a_belt" joint="belt" kv="400" ctrlrange="-1 1"/>')
    return "\n".join(a)


def object_xml():
    """one object body with geom slots of every kind; each world sizes and places them for its own object"""
    og = 'contype="1" conaffinity="3" condim="6" friction="0.9 0.01 0.002" solref="%s"' % OBJ_SOLREF
    s = ['<body name="obj" pos="0.6 %g 0.05"><freejoint name="obj"/>' % BELT_Y]
    for k, t in enumerate(SLOT_ORDER):
        size = {"box": "0.02 0.02 0.02", "cylinder": "0.02 0.02", "sphere": "0.02", "capsule": "0.02 0.02", "ellipsoid": "0.02 0.02 0.02"}[t]
        s.append('<geom name="slot%d" type="%s" size="%s" density="500" rgba="0.8 0.4 0.2 1" %s/>' % (k, t, size, og))
    s.append('</body>')
    return "\n".join(s)


def scene_xml(obj_parts=None, rgba=None):
    """the whole cell; with obj_parts, the object's slots are sized for that object (to compile its masses and bounds)"""
    bx, by = BIN_HALF
    cam_xy = look_xyaxes(CAM_POS, CAM_LOOK)
    x = ['<mujoco model="belt_grasp">',
         '<compiler angle="radian" autolimits="true"/>',
         '<option timestep="%g" integrator="implicitfast" cone="elliptic" impratio="%g"/>' % (TIMESTEP, IMPRATIO),
         '<visual><global offwidth="640" offheight="480"/><quality shadowsize="2048"/></visual>',
         '<default><geom solimp="0.95 0.99 0.001 0.5 2"/></default>',
         '<asset><texture name="belt" type="2d" builtin="checker" rgb1="0.12 0.12 0.13" rgb2="0.16 0.16 0.17" width="64" height="64"/>',
         '<material name="belt" texture="belt" texrepeat="40 2"/>', arm_meshes_xml(), '</asset>',
         '<worldbody>',
         '<light pos="0.2 0.3 1.6" dir="0 0 -1" diffuse="0.9 0.9 0.9" castshadow="false"/>',
         '<light pos="-0.6 -0.4 1.2" dir="0.4 0.4 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>',
         '<geom name="floor" type="plane" size="3 3 0.1" pos="0 0 -0.75" rgba="0.55 0.56 0.58 1" contype="1" conaffinity="1"/>',
         '<geom name="pedestal" type="box" size="0.09 0.09 %g" pos="%s" rgba="0.3 0.3 0.33 1" contype="1" conaffinity="2"/>' % ((0.75 + BASE_POS[2]) / 2, _f((BASE_POS[0], BASE_POS[1], (BASE_POS[2] - 0.75) / 2))),
         # the conveyor's frame under the belt (its legs stand on the floor below it)
         '<geom name="belt_frame" type="box" size="%s" pos="%s" rgba="0.35 0.37 0.40 1" contype="1" conaffinity="2"/>' % (_f((BELT_HALF_LEN, (RAIL_FAR[1] - RAIL_NEAR[0]) / 2, 0.07)), _f((BELT_X0, BELT_CY + (RAIL_FAR[1] + RAIL_NEAR[0]) / 2, -0.024 - 0.07))),
         # the belt: a slab as long as the conveyor, moving at the belt's speed (the task puts it back in its place every
         # step, keeping its speed): what lies on it is carried by friction, and what goes past its end falls to the floor
         '<body name="belt" pos="%s"><joint name="belt" type="slide" axis="1 0 0" damping="5"/>' % _f((BELT_X0, BELT_CY, 0)),
         '<geom name="belt" type="box" size="%s" pos="0 0 -0.012" mass="40" material="belt" contype="1" conaffinity="2" condim="3" friction="1.0 0.01 0.001"/>' % _f((BELT_HALF_LEN, BELT_W / 2, 0.012)),
         '</body>',
         # side rails, so round things stay on the belt
         '<geom name="rail_l" type="box" size="%s" pos="%s" rgba="0.55 0.58 0.62 1" contype="1" conaffinity="2" friction="0.3"/>' % (_f((BELT_HALF_LEN, (RAIL_FAR[1] - RAIL_FAR[0]) / 2, (RAIL_TOP + 0.03) / 2)), _f((BELT_X0, BELT_CY + (RAIL_FAR[0] + RAIL_FAR[1]) / 2, (RAIL_TOP - 0.03) / 2))),
         '<geom name="rail_r" type="box" size="%s" pos="%s" rgba="0.55 0.58 0.62 1" contype="1" conaffinity="2" friction="0.3"/>' % (_f((BELT_HALF_LEN, (RAIL_NEAR[1] - RAIL_NEAR[0]) / 2, (RAIL_TOP + 0.03) / 2)), _f((BELT_X0, BELT_CY + (RAIL_NEAR[0] + RAIL_NEAR[1]) / 2, (RAIL_TOP - 0.03) / 2))),
         # the bin
         '<body name="bin" pos="%s">' % _f(BIN_C),
         '<geom name="bin_floor" type="box" size="%s" pos="0 0 -0.006" rgba="0.20 0.42 0.70 1" contype="1" conaffinity="2"/>' % _f((bx + BIN_WALL, by + BIN_WALL, 0.006)),
         '<geom name="bin_w1" type="box" size="%s" pos="%s" rgba="0.22 0.46 0.76 1" contype="1" conaffinity="2"/>' % (_f((BIN_WALL / 2, by + BIN_WALL, BIN_H / 2)), _f((bx + BIN_WALL / 2, 0, BIN_H / 2))),
         '<geom name="bin_w2" type="box" size="%s" pos="%s" rgba="0.22 0.46 0.76 1" contype="1" conaffinity="2"/>' % (_f((BIN_WALL / 2, by + BIN_WALL, BIN_H / 2)), _f((-bx - BIN_WALL / 2, 0, BIN_H / 2))),
         '<geom name="bin_w3" type="box" size="%s" pos="%s" rgba="0.22 0.46 0.76 1" contype="1" conaffinity="2"/>' % (_f((bx, BIN_WALL / 2, BIN_H / 2)), _f((0, by + BIN_WALL / 2, BIN_H / 2))),
         '<geom name="bin_w4" type="box" size="%s" pos="%s" rgba="0.22 0.46 0.76 1" contype="1" conaffinity="2"/>' % (_f((bx, BIN_WALL / 2, BIN_H / 2)), _f((0, -by - BIN_WALL / 2, BIN_H / 2))),
         '<geom name="bin_stand" type="box" size="%s" pos="0 0 -0.38" rgba="0.3 0.3 0.33 1" contype="1" conaffinity="2"/>' % _f((bx, by, 0.37)),
         '</body>',
         # the camera on its pole across the belt: its dome and its pole are solid (hidden from the camera itself)
         '<geom name="cam_dome" type="sphere" size="0.09" pos="%s" rgba="0.8 0.8 0.75 1" contype="1" conaffinity="2" group="3"/>' % _f(CAM_POS - 0.11 * _cam_dir(CAM_POS, CAM_LOOK)),
         '<geom name="cam_pole" type="box" size="0.02 0.02 %g" pos="%s" rgba="0.25 0.25 0.28 1" contype="1" conaffinity="2" group="3"/>' % ((CAM_POS[2] + 0.95) / 2, _f(np.append(CAM_POS[:2] - 0.22 * _cam_back(CAM_POS, CAM_LOOK), (CAM_POS[2] - 0.55) / 2))),
         '<camera name="cam" pos="%s" xyaxes="%s" fovy="%g"/>' % (_f(CAM_POS), _f(cam_xy), CAM_FOVY),
         '<camera name="overview" pos="%s" xyaxes="%s" fovy="45"/>' % (_f((0.95, -0.75, 0.75)), _f(look_xyaxes((0.95, -0.75, 0.75), (0.05, 0.25, 0.02)))),
         '<camera name="closeup" pos="%s" xyaxes="%s" fovy="40"/>' % (_f((0.45, -0.05, 0.42)), _f(look_xyaxes((0.45, -0.05, 0.42), (0.12, 0.30, 0.12)))),
         '<body name="arm_mount" pos="%s" euler="0 0 %g">' % (_f(BASE_POS), BASE_YAW),
         '<geom name="arm_base" type="cylinder" size="0.076 0.05" pos="0 0 0.05" rgba="0.17 0.18 0.2 1" contype="1" conaffinity="2" group="%d"/>' % (3 if ARM_MESHES else 0),
         '<geom name="arm_base_vis" type="mesh" mesh="xarm_link_base" contype="0" conaffinity="0" group="1" density="0" rgba="0.93 0.94 0.95 1"/>' if ARM_MESHES else '',
         hand_xml(), '</body>',
         object_xml(),
         '</worldbody>',
         '<contact>', gripper_contact_xml(), '</contact>',
         '<equality>', gripper_equality_xml(), '</equality>',
         '<actuator>', actuators_xml(), '</actuator>',
         '<sensor>'] + ['<touch name="t_%s" site="%s"/>' % (n, n) for n in TOUCH_SITES] + ['</sensor>', '</mujoco>']
    xml = "\n".join(x)
    if obj_parts is not None:
        xml = sized_object(xml, obj_parts, rgba)
    return xml


def sized_object(xml, parts, rgba=None):
    """the template's object slots sized and placed for one object (unused slots: a speck inside its first part)"""
    used = dict(assign_slots(parts))
    anchor = parts[0][2]
    for k, t in enumerate(SLOT_ORDER):
        old_size = {"box": "0.02 0.02 0.02", "cylinder": "0.02 0.02", "sphere": "0.02", "capsule": "0.02 0.02", "ellipsoid": "0.02 0.02 0.02"}[t]
        old = '<geom name="slot%d" type="%s" size="%s" density="500" rgba="0.8 0.4 0.2 1"' % (k, t, old_size)
        if k in used:
            tt, size, pos, eul = used[k]
            new = '<geom name="slot%d" type="%s" size="%s" pos="%s" quat="%s" density="500" rgba="%s 1"' % (k, t, _f(size), _f(pos), _f(part_quat(eul)), _f(rgba or (0.8, 0.4, 0.2)))
        else:
            spk = {"box": "0.001 0.001 0.001", "cylinder": "0.001 0.001", "sphere": "0.001", "capsule": "0.001 0.001", "ellipsoid": "0.001 0.001 0.001"}[t]
            new = '<geom name="slot%d" type="%s" size="%s" pos="%s" density="0" rgba="0 0 0 0"' % (k, t, spk, _f(anchor))
        assert old in xml
        xml = xml.replace(old, new)
    return xml
'''
_SOURCES['cell'] = r'''# ── the object library compiled: per object, the slot geoms' sizes, places and colours, and the body's mass ─────────
# Every world has the same model; its object's slots are sized and placed per world (MuJoCo Warp keeps these model
# fields per world). The values come from compiling the cell once per object.
import math

import numpy as np

import scene as S

OBJ_FIELDS_G = ("geom_size", "geom_pos", "geom_quat", "geom_rgba", "geom_aabb", "geom_rbound")
OBJ_FIELDS_B = ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_subtreemass")


def library():
    """[(key, label, parts, rgba, test)] train objects first"""
    out = [(k, v[0], v[1], v[2], False) for k, v in S.TRAIN.items()]
    out += [(k, v[0], v[1], v[2], True) for k, v in S.TEST.items()]
    return out


def surface_points(parts, n=192, rng=None):
    """points on an object's surface (its own frame): for the camera's ground truth (where it is, how big, which way)"""
    rng = rng or np.random.default_rng(0)
    pts = []
    vols = []
    for t, size, pos, eul in parts:
        if t == "box":
            v = 8 * size[0] * size[1] * size[2]
        elif t in ("cylinder", "capsule"):
            v = math.pi * size[0] ** 2 * 2 * size[1] + (4 / 3 * math.pi * size[0] ** 3 if t == "capsule" else 0)
        elif t == "sphere":
            v = 4 / 3 * math.pi * size[0] ** 3
        else:
            v = 4 / 3 * math.pi * size[0] * size[1] * size[2]
        vols.append(v ** (2 / 3))
    w = np.array(vols) / sum(vols)
    for (t, size, pos, eul), wi in zip(parts, w):
        k = max(8, int(round(n * wi)))
        u = rng.normal(size=(k, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        if t == "box":
            p = u / np.abs(u).max(1, keepdims=True) * np.array(size)
        elif t == "sphere":
            p = u * size[0]
        elif t == "ellipsoid":
            p = u * np.array(size)
        elif t == "cylinder":
            a = rng.uniform(0, 2 * math.pi, k)
            z = rng.uniform(-1, 1, k)
            cap = rng.uniform(0, 1, k) < 0.35
            r = np.where(cap, np.sqrt(rng.uniform(0, 1, k)), 1.0) * size[0]
            zz = np.where(cap, np.sign(z) * size[1], z * size[1])
            p = np.stack([r * np.cos(a), r * np.sin(a), zz], 1)
        else:  # capsule
            a = rng.uniform(0, 2 * math.pi, k)
            z = rng.uniform(-1, 1, k) * size[1]
            p = np.stack([size[0] * np.cos(a), size[0] * np.sin(a), z], 1)
            ends = rng.uniform(0, 1, k) < 0.3
            p[ends] = u[ends] * size[0] + np.array([0, 0, 1]) * np.sign(u[ends, 2:3]) * size[1]
        R = euler_mat(*[math.radians(e) for e in eul])     # (R = Rz Ry Rx, as scene.part_quat)
        pts.append(p @ R.T + np.array(pos))
    P = np.concatenate(pts)
    idx = rng.choice(len(P), n, replace=len(P) < n)
    return P[idx].astype(np.float32)


def euler_mat(rx, ry, rz):
    """R = Rz * Ry * Rx: a part turned about x, then y, then z (the object's axes)"""
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def compile_library(mujoco):
    """the template model, and per object: its slot fields, its surface points, its natural resting poses"""
    tmpl = mujoco.MjModel.from_xml_string(S.scene_xml())
    ob = tmpl.body("obj").id
    gs = [tmpl.geom("slot%d" % k).id for k in range(len(S.SLOT_ORDER))]
    lib = library()
    data = {f: [] for f in OBJ_FIELDS_G + OBJ_FIELDS_B}
    pts, info, models = [], [], []
    for key, label, parts, rgba, test in lib:
        mm = mujoco.MjModel.from_xml_string(S.scene_xml(parts, rgba))
        models.append(mm)
        for f in OBJ_FIELDS_G:
            data[f].append(np.array(getattr(mm, f)[gs], dtype=np.float32))
        for f in OBJ_FIELDS_B:
            data[f].append(np.array(getattr(mm, f)[[ob]], dtype=np.float32))
        pts.append(surface_points(parts))
        info.append({"key": key, "label": label, "test": test, "rgba": list(rgba), "mass": float(mm.body_mass[ob]),
                     "parts": [{"type": t, "size": list(sz), "pos": list(p), "euler": list(e)} for t, sz, p, e in parts]})
    arrays = {f: np.stack(v) for f, v in data.items()}
    return tmpl, models, gs, ob, arrays, np.stack(pts), info
'''
_SOURCES['sims'] = r'''# ── the simulators: MuJoCo Warp (thousands of worlds on a GPU) and MuJoCo on the CPU (threads), same interface ───────
import math
import os
import time

import numpy as np

import scene as S

DEPTH_MAX = 4.0           # the camera's range (m)
N_SUB = 20                 # physics steps (2 ms) per control step (40 ms): CTRL_DT / scene.TIMESTEP
CTRL_DT = 0.04


class WarpSim:
    """n worlds on the GPU; each world's object is its own (sizes, places, masses of the slot geoms per world)"""

    def __init__(self, mjm, lib, n, device="cuda:0", log=None, cam=True):
        import warp as wp
        import mujoco_warp as mjw
        import torch
        wp.config.quiet = True
        wp.init()
        self.wp, self.mjw, self.torch, self.dev, self.n = wp, mjw, torch, device, n
        self.mjm = mjm
        self.lib = lib
        self.cuda = str(device).startswith("cuda")
        tmpl, models, gs, ob, arrays, pts, info = lib
        self.gs, self.ob = gs, ob
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(mjm)
            for f in ("warn_overflow",):
                try:
                    setattr(self.m.opt, f, 0)
                except Exception:
                    pass
            self.d = mjw.make_data(mjm, nworld=n, nconmax=128, njmax=900)
            # the object's model fields, one copy per world
            self.batched = {}
            for f in ("geom_size", "geom_pos", "geom_quat", "geom_rgba", "geom_aabb", "geom_rbound", "body_mass", "body_inertia", "body_ipos", "body_iquat", "body_subtreemass"):
                a = getattr(self.m, f)
                host = a.numpy()
                if host.shape[0] != n:
                    host = np.repeat(host[:1], n, axis=0)
                arr = wp.array(host, dtype=a.dtype, device=device)
                setattr(self.m, f, arr)
                self.batched[f] = wp.to_torch(arr)
        self.tdev = wp.device_to_torch(device) if hasattr(wp, "device_to_torch") else (torch.device("cuda:0") if self.cuda else torch.device("cpu"))
        self.lib_t = {f: torch.as_tensor(v, device=self.tdev) for f, v in arrays.items()}
        self.gs_t = torch.as_tensor(gs, device=self.tdev, dtype=torch.long)
        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.sens = wp.to_torch(self.d.sensordata)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)
        self.xpos = wp.to_torch(self.d.xpos)
        self.xquat = wp.to_torch(self.d.xquat)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.site_xmat = wp.to_torch(self.d.site_xmat)
        self._qacc = wp.to_torch(self.d.qacc_warmstart) if hasattr(self.d, "qacc_warmstart") else None
        self.graph = None
        t = time.time()
        with wp.ScopedDevice(device):
            mjw.forward(self.m, self.d)
            for _ in range(2):
                mjw.step(self.m, self.d)
            wp.synchronize()
            if self.cuda:
                with wp.ScopedCapture() as cap:
                    for _ in range(N_SUB):
                        mjw.step(self.m, self.d)
                self.graph = cap.graph
        self.rc = None
        if cam:
            self._make_camera()
        if log:
            log("MuJoCo Warp ready on %s: %d worlds (kernels built in %.0f s)." % (device, n, time.time() - t))

    def _make_camera(self):
        wp, mjw = self.wp, self.mjw
        cid = self.mjm.camera("cam").id
        with wp.ScopedDevice(self.dev):
            self.rc = mjw.create_render_context(self.mjm, nworld=self.n, cam_res=[(S.CAM_W, S.CAM_H)], render_rgb=False, render_depth=True,
                                                render_seg=True, use_textures=False, cam_active=[i == cid for i in range(self.mjm.ncam)])
            self._depth = wp.zeros((self.n, S.CAM_H, S.CAM_W), dtype=float)
            self._seg = wp.zeros((self.n, S.CAM_H, S.CAM_W), dtype=wp.vec2i)
        self.depth_t = wp.to_torch(self._depth)
        self.seg_t = wp.to_torch(self._seg)

    def set_objects(self, idx, obj):
        """worlds idx get objects obj (library indices)"""
        g, b = self.gs_t, self.ob
        for f in ("geom_size", "geom_pos", "geom_quat", "geom_rgba", "geom_aabb", "geom_rbound"):
            dst = self.batched[f]
            v = self.lib_t[f][obj]
            dst[idx[:, None], g[None, :]] = v.reshape(v.shape[0], v.shape[1], *dst.shape[2:]).to(dst.dtype)
        for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_subtreemass"):
            dst = self.batched[f]
            dst[idx, b] = self.lib_t[f][obj][:, 0].to(dst.dtype)

    def step(self):
        wp = self.wp
        if self.cuda:
            self.torch.cuda.synchronize()
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            with wp.ScopedDevice(self.dev):
                for _ in range(N_SUB):
                    self.mjw.step(self.m, self.d)
        if self.cuda:
            wp.synchronize_device(self.dev)

    def hold_belt(self, qa, da, v):
        """the belt slab back at its place, moving at speed v (per world)"""
        self.qpos[:, qa] = 0
        self.qvel[:, da] = v.to(self.qvel.dtype)

    def set_rows(self, idx, qpos, qvel, ctrl):
        self.qpos[idx] = qpos.to(self.qpos.dtype)
        self.qvel[idx] = qvel.to(self.qvel.dtype)
        self.ctrl[idx] = ctrl.to(self.ctrl.dtype)
        if self._qacc is not None:
            self._qacc[idx] = 0.0

    def refresh(self):
        if self.cuda:
            self.torch.cuda.synchronize()
        with self.wp.ScopedDevice(self.dev):
            self.mjw.forward(self.m, self.d)
        if self.cuda:
            self.wp.synchronize_device(self.dev)

    def render(self):
        """the camera of every world: depth (m, along the ray) and the geom seen at each pixel (-1: nothing)"""
        wp, mjw = self.wp, self.mjw
        if self.cuda:
            self.torch.cuda.synchronize()
        with wp.ScopedDevice(self.dev):
            mjw.refit_bvh(self.m, self.d, self.rc)
            mjw.render(self.m, self.d, self.rc)
            mjw.get_depth(self.rc, 0, DEPTH_MAX, self._depth)
            mjw.get_segmentation(self.rc, 0, self._seg)
        if self.cuda:
            wp.synchronize_device(self.dev)
        return self.depth_t * DEPTH_MAX, self.seg_t[..., 0]

    def sync(self):
        if self.cuda:
            self.wp.synchronize()


class CpuSim:
    """MuJoCo on the CPU: one simulation per world over threads (MuJoCo releases the GIL); each world uses the
    compiled model of its own object; the camera through MuJoCo's ray casting"""

    def __init__(self, mjm, lib, n, threads=None, log=None, cam=True):
        import mujoco
        import torch
        from concurrent.futures import ThreadPoolExecutor
        self.mj, self.torch = mujoco, torch
        self.mjm = mjm
        tmpl, models, gs, ob, arrays, pts, info = lib
        self.models = models
        self.gs, self.ob = gs, ob
        self.n = n
        self.obj = np.zeros(n, dtype=np.int64)
        self.datas = [mujoco.MjData(models[0]) for _ in range(n)]
        nt = max(1, min(n, threads or cpu_threads()))
        self.ex = ThreadPoolExecutor(nt)
        self.parts = [list(range(i * n // nt, (i + 1) * n // nt)) for i in range(nt)]
        z = lambda *s: np.zeros(s)   # noqa: E731
        self.qpos_np, self.qvel_np, self.ctrl_np = z(n, mjm.nq), z(n, mjm.nv), z(n, mjm.nu)
        self.sens_np, self.xfrc_np = z(n, mjm.nsensordata), z(n, mjm.nbody, 6)
        self.xpos_np, self.xquat_np = z(n, mjm.nbody, 3), z(n, mjm.nbody, 4)
        self.site_xpos_np, self.site_xmat_np = z(n, mjm.nsite, 3), z(n, mjm.nsite, 9)
        T = lambda a: torch.zeros(*a.shape)    # noqa: E731
        self.qpos, self.qvel, self.ctrl, self.sens = T(self.qpos_np), T(self.qvel_np), T(self.ctrl_np), T(self.sens_np)
        self.xfrc = T(self.xfrc_np)
        self.xpos, self.xquat, self.site_xpos, self.site_xmat = T(self.xpos_np), T(self.xquat_np), T(self.site_xpos_np), T(self.site_xmat_np)
        self.tdev = torch.device("cpu")
        self.cam = None
        if cam:
            c = mjm.camera("cam").id
            self.cam_id = c
            self.depth_np = np.zeros((n, S.CAM_H, S.CAM_W), np.float32)
            self.seg_np = -np.ones((n, S.CAM_H, S.CAM_W), np.int32)
            self.depth_t = torch.from_numpy(self.depth_np)
            self.seg_t = torch.from_numpy(self.seg_np)
        if log:
            log("MuJoCo on the CPU: %d worlds over %d threads." % (n, nt))

    def set_objects(self, idx, obj):
        # (a world's data is made for its object's own model: MuJoCo keeps per-model values in it)
        for i, o in zip(idx.tolist(), obj.tolist()):
            if self.obj[i] != int(o) or self.datas[i] is None:
                self.obj[i] = int(o)
                self.datas[i] = self.mj.MjData(self.models[int(o)])

    def hold_belt(self, qa, da, v):
        self._hold = (int(qa), int(da), v.double().cpu().numpy().copy())

    def _work(self, part):
        mj = self.mj
        hold = getattr(self, "_hold", None)
        for i in part:
            m, d = self.models[self.obj[i]], self.datas[i]
            if hold is not None:
                d.qpos[hold[0]] = 0.0
                d.qvel[hold[1]] = hold[2][i]
            d.ctrl[:] = self.ctrl_np[i]
            d.xfrc_applied[:] = self.xfrc_np[i]
            for _ in range(N_SUB):
                mj.mj_step(m, d)
            self._pull_one(i)

    def _pull_one(self, i):
        d = self.datas[i]
        self.qpos_np[i] = d.qpos
        self.qvel_np[i] = d.qvel
        self.sens_np[i] = d.sensordata
        self.xpos_np[i] = d.xpos
        self.xquat_np[i] = d.xquat
        self.site_xpos_np[i] = d.site_xpos
        self.site_xmat_np[i] = d.site_xmat

    def step(self):
        self.ctrl_np[:] = self.ctrl.numpy()
        self.xfrc_np[:] = self.xfrc.numpy()
        list(self.ex.map(self._work, self.parts))
        self._pull()

    def _pull(self):
        for a, b in ((self.qpos, self.qpos_np), (self.qvel, self.qvel_np), (self.sens, self.sens_np), (self.xpos, self.xpos_np),
                     (self.xquat, self.xquat_np), (self.site_xpos, self.site_xpos_np), (self.site_xmat, self.site_xmat_np)):
            a.copy_(self.torch.from_numpy(b))

    def set_rows(self, idx, qpos, qvel, ctrl):
        qp, qv, cu = qpos.double().numpy(), qvel.double().numpy(), ctrl.double().numpy()
        for k, i in enumerate(idx.tolist()):
            m, d = self.models[self.obj[i]], self.datas[i]
            self.mj.mj_resetData(m, d)
            d.qpos[:] = qp[k]
            d.qvel[:] = qv[k]
            d.ctrl[:] = cu[k]
            self.mj.mj_forward(m, d)
            self.ctrl_np[i] = cu[k]
            self._pull_one(i)
        self.ctrl[idx] = ctrl.float()
        self._pull()

    def refresh(self):
        pass

    def _ray_one(self, part):
        mj = self.mj
        for i in part:
            m, d = self.models[self.obj[i]], self.datas[i]
            pnt = d.cam_xpos[self.cam_id].copy()
            R = d.cam_xmat[self.cam_id].reshape(3, 3)
            vec = (self._dirs @ R.T).reshape(-1).copy()
            dist = np.zeros(self._nr)
            gid = np.zeros(self._nr, np.int32)
            mj.mj_multiRay(m, d, pnt, vec, CAM_GROUPS, 1, -1, gid, dist, None, self._nr, 10.0)
            self.depth_np[i] = np.where(gid >= 0, np.minimum(dist * self._pl, DEPTH_MAX), DEPTH_MAX).reshape(S.CAM_H, S.CAM_W)   # planar, as the GPU's
            self.seg_np[i] = gid.reshape(S.CAM_H, S.CAM_W)

    def render(self):
        if not hasattr(self, "_dirs"):
            self._dirs = camera_dirs()
            self._nr = len(self._dirs)
            self._pl = -self._dirs[:, 2]
        list(self.ex.map(self._ray_one, self.parts))
        return self.depth_t, self.seg_t

    def sync(self):
        pass


CAM_GROUPS = np.array([1, 1, 1, 0, 0, 0], np.uint8)     # (the geom groups the camera sees, as the GPU's renderer: 0-2)


def camera_dirs():
    """each pixel's ray in the camera's frame (x right, y up, looking along -z), as MuJoCo's cameras"""
    fy = 0.5 * S.CAM_H / math.tan(math.radians(S.CAM_FOVY) / 2)
    xs = (np.arange(S.CAM_W) + 0.5 - S.CAM_W / 2) / fy
    ys = -(np.arange(S.CAM_H) + 0.5 - S.CAM_H / 2) / fy
    X, Y = np.meshgrid(xs, ys)
    d = np.stack([X, Y, -np.ones_like(X)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return d.reshape(-1, 3)


def cpu_threads():
    """the threads the simulation may use on the CPU: all but two, so that the machine (and its EsaSim worker, which
    must keep reporting) is never starved"""
    c = os.cpu_count() or 2
    return max(1, c - 2 if c > 4 else c - 1)


_NEIGHBOUR = {"done": False}


def be_a_good_neighbour(log=None):
    """(learning on the CPU) the run's process below normal priority, and PyTorch's own threads few: the simulation's
    threads take the machine's cores, and PyTorch's would only fight them for the same cores"""
    if _NEIGHBOUR["done"]:
        return
    _NEIGHBOUR["done"] = True
    import torch
    torch.set_num_threads(max(1, min(4, cpu_threads() // 8)))
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)      # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
    except Exception:      # noqa: BLE001
        pass
    if log:
        log("On the CPU: %d threads for the simulation, %d for the networks, below normal priority (the machine stays responsive)." % (cpu_threads(), torch.get_num_threads()))


def make_sim(mjm, lib, n, want, log=None, cam=True):
    """(sim, label): the GPU through MuJoCo Warp when it can, else the CPU"""
    import torch
    w = str(want or "auto").lower()
    if w.startswith("nvidia") or w == "auto":
        err = None
        if torch.cuda.is_available():
            try:
                sim = WarpSim(mjm, lib, n, "cuda:0", log, cam)
                return sim, "%s (MuJoCo Warp)" % torch.cuda.get_device_name(0)
            except ImportError as e:
                err = "MuJoCo Warp is not installed on this worker (pip install mujoco-warp): %s" % e
            except Exception as e:      # noqa: BLE001
                err = "MuJoCo Warp could not start on the GPU: %s" % e
        else:
            err = "this PyTorch cannot use an NVIDIA GPU (install the CUDA build of PyTorch)"
        if w.startswith("nvidia"):
            raise RuntimeError("NVIDIA GPU asked, but " + err)
        if log:
            log("On the CPU instead: " + err)
    # (on the CPU each thread steps its share of the cells: about 32 cells a thread keep every thread busy and spread
    # Python's own time per step over enough of them; more only make each update slower)
    if n > 1:              # (not the one live cell a GPU run plays beside its learning)
        be_a_good_neighbour(log)
    n = min(n, max(64, min(768, 32 * cpu_threads())))
    return CpuSim(mjm, lib, n, log=log, cam=cam), "CPU (MuJoCo, %d worlds)" % n
'''
_SOURCES['grasp_env'] = r'''# ── the task: see the object coming on the belt, reach it, grasp it well, put it in the bin ─────────────────────────
# What the policy senses (as the robot itself could): its hand's pose and speed, the gripper's joint angles and commands,
# what its four tactile pads and four rubber belts feel, the conveyor's speed (it is known), where the bin is, and what
# the camera network says of the object (where it is, how big, which way it lies), carried along at the belt speed
# between camera frames. What it does: says where its hand should go (x, y, z, yaw, pitch, roll), which the UR5e's six
# servos do through inverse kinematics, and moves the gripper (each finger's flexion, and the two spreads: the finger
# pairs parallel, or at 90 degrees round a fruit). The arm, the gripper, its belts and the object are all simulated
# bodies: every contact between them, the belt, its rails, the bin and the pedestal is a force MuJoCo computes.
import math

import numpy as np

import scene as S
from sims import CTRL_DT

ACT_DIM = 12
OBS_DIM = 83
PRIV_DIM = 115                     # (the last 10 of both: the task's phase, see GraspEnv.phase_obs)
CAM_EVERY = 4                      # a camera frame every 4 control steps (6 per second)
STAGES = ("reach", "grasp", "place")
EP_SECONDS = {"reach": 12.0, "grasp": 18.0, "place": 25.0}
# the grasp, as measured on the hand alone (every training and test object, upright and on either side, 97% held; 91% with
# the camera's errors): the line along which the thumb closes against the fingers is not the hand's x but turned from it,
# so the hand is turned GRASP_YAW further than square across the object's long axis; the palm level; the grasp point
# GRASP_DZ lower and GRASP_DY towards the thumb's side (the hand's -y)
# (the gripper: its finger pairs close along the hand's x, square across the object's long axis; the grasp point is
# between the pads, the hand level. No turn or offset as a hand's thumb needs)
GRASP_YAW, GRASP_DZ, GRASP_DY = 0.0, 0.0, 0.0
GRASP_DY_W = 0.0
Z_MIN = 0.028                      # the grasp point's lowest: the pads' lower edges 3 mm over the belt as the fingers close
GRASP_WAIT_X = 0.32                # (the hand waits for an object until it is this near: the arm turns the hand freely there)
LIFT_OK, HOLD_STEPS = 0.08, 25     # a grasp: lifted 8 cm and held for 1 s (pushed about in the last half)
WORK_LO = np.array([-0.62, -0.18, Z_MIN - 0.002])   # where the grasp point may go (the arm's reach around the cell; its
                                                     # near side behind the bin, which stands beside the arm's base)
WORK_HI = np.array([0.62, 0.62, 0.45])
DROP = np.array([S.BIN_C[0], S.BIN_C[1], 0.20])
TRAIN_DROP = 0.15                  # in training, half the objects fall onto the belt from up to 15 cm
YAW_MAX = 3.0                      # the hand's yaw (rad) either way: nearly every way round, so the arm can choose the pose it reaches
CURL_RATE = 0.05          # finger closing per control step (fraction of full curl): full closing in 0.8 s; faster, the
                          # converging fingers pinch the object and squeeze it out at a metre a second
SETTLE = 22                        # steps (0.9 s) for an object to land and settle before it counts as resting


def quat_mat(q):
    """(n, 4) w x y z -> (n, 3, 3)"""
    import torch
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def random_quat(torch, n, gen, dev):
    u = torch.rand(n, 3, generator=gen, device=dev)
    a, b, c = u.unbind(-1)
    return torch.stack([torch.sqrt(1 - a) * torch.sin(2 * math.pi * b), torch.sqrt(1 - a) * torch.cos(2 * math.pi * b),
                        torch.sqrt(a) * torch.sin(2 * math.pi * c), torch.sqrt(a) * torch.cos(2 * math.pi * c)], -1)


def quat_mul(a, b):
    import torch
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def obb_of(torch, pts_world):
    """an object's box as the camera can see it: the long axis on the belt (yaw, mod pi), half-extents along it,
    across it and up, and the box's centre. pts_world (n, k, 3)"""
    xy = pts_world[..., :2]
    m = xy.mean(1, keepdim=True)
    d = xy - m
    cxx, cyy, cxy = (d[..., 0] ** 2).mean(1), (d[..., 1] ** 2).mean(1), (d[..., 0] * d[..., 1]).mean(1)
    psi = 0.5 * torch.atan2(2 * cxy, cxx - cyy)
    c, s = torch.cos(psi), torch.sin(psi)
    u = d[..., 0] * c[:, None] + d[..., 1] * s[:, None]
    v = -d[..., 0] * s[:, None] + d[..., 1] * c[:, None]
    u0, u1, v0, v1 = u.min(1).values, u.max(1).values, v.min(1).values, v.max(1).values
    z0, z1 = pts_world[..., 2].min(1).values, pts_world[..., 2].max(1).values
    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
    cx = m[:, 0, 0] + uc * c - vc * s
    cy = m[:, 0, 1] + uc * s + vc * c
    centre = torch.stack([cx, cy, (z0 + z1) / 2], -1)
    ext = torch.stack([(u1 - u0) / 2, (v1 - v0) / 2, (z1 - z0) / 2], -1)
    return centre, ext, torch.stack([torch.cos(2 * psi), torch.sin(2 * psi)], -1)


class ArmKin:
    """the xArm 6's kinematics in torch, for thousands of cells at once: where the hand is for given joint angles, and
    the joint angles that put the hand where the policy wants it (damped least squares, warm-started from the angles
    of the step before, within the joints' limits)"""

    def __init__(self, torch, dev):
        self.t = torch
        J = []
        for xyz, rpy in S.XARM6:
            T = np.eye(4)
            T[:3, :3] = _rpy(*rpy)
            T[:3, 3] = np.array(xyz) / 1000.0
            J.append(T)
        self.J = torch.as_tensor(np.stack(J), dtype=torch.float32, device=dev)          # (6, 4, 4)
        B = np.eye(4)                                                                    # (the base, turned on its pedestal)
        B[:3, :3] = _rpy(0.0, 0.0, S.BASE_YAW)
        B[:3, 3] = S.BASE_POS
        self.base = torch.as_tensor(S.BASE_POS, dtype=torch.float32, device=dev)
        self.B = torch.as_tensor(B, dtype=torch.float32, device=dev)
        FH = np.eye(4)
        FH[:3, :3] = S.R_FH
        FH[:3, 3] = S.P_FH
        self.FH = torch.as_tensor(FH, dtype=torch.float32, device=dev)
        # the range the controller keeps each joint in: inside the arm's own limits, and for the shoulder and the
        # elbow the part where the arm works over the belt (not folded down under itself)
        # (the UR5e: one branch of its solutions, the elbow up and the wrist's lateral offset on the side of the work;
        # its joints turn two whole turns, so without these bounds the arm could wind its cables round)
        self.lo = torch.as_tensor([-2.5, -3.1, -2.95, -1.5, -2.9, -6.2], dtype=torch.float32, device=dev)
        self.hi = torch.as_tensor([3.0, -0.1, -0.2, 4.2, -0.3, 6.2], dtype=torch.float32, device=dev)
        # the posture it prefers when the hand's pose leaves it a choice (elbow up, wrist over the work), and how much
        self.q_pref = torch.as_tensor([0.0, -1.4, -1.55, 1.37, -1.57, 0.0], dtype=torch.float32, device=dev)
        self.w_pref = torch.as_tensor([0.0, 1.0, 1.0, 0.6, 0.6, 0.0], dtype=torch.float32, device=dev)

    def fk(self, q):
        """q (n, 6) -> the hand's frame (n, 4, 4), and each joint's axis and origin (n, 6, 3) in the world"""
        torch = self.t
        n = q.shape[0]
        T = self.B.expand(n, 4, 4)
        zs, ps = [], []
        c, s = torch.cos(q), torch.sin(q)
        for i in range(6):
            T = T @ self.J[i]
            zs.append(T[:, :3, 2])
            ps.append(T[:, :3, 3])
            Rz = torch.zeros(n, 4, 4, device=q.device)
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = c[:, i], -s[:, i], s[:, i], c[:, i]
            Rz[:, 2, 2] = 1
            Rz[:, 3, 3] = 1
            T = T @ Rz
        return T @ self.FH, torch.stack(zs, 1), torch.stack(ps, 1)

    def residual(self, q, p_t, R_t, clearance=False):
        H, z, o = self.fk(q)
        r = (p_t - H[:, :3, 3]).norm(dim=1) + 0.1 * rot_log(self.t, R_t @ H[:, :3, :3].transpose(1, 2)).norm(dim=1)
        if clearance:      # an arm pose through its own base, the pedestal or the belt is no pose at all
            pts = self.t.cat([o[:, 2:], 0.5 * (o[:, 2:3] + o[:, 3:4]), H[:, None, :3, 3]], 1)      # elbow, forearm, wrist, hand
            near_base = (pts[..., :2] - self.base[:2]).norm(dim=-1) < 0.22
            low = (float(S.BASE_POS[2]) + 0.15 - pts[..., 2]).clamp(min=0) * near_base.float() + (0.03 - pts[..., 2]).clamp(min=0)
            r = r + 10.0 * low.sum(1)
        return r

    def solve_seeds(self, p_t, R_t, iters=60):
        """(at a reset) the best of several starting poses of the arm"""
        torch = self.t
        n = p_t.shape[0]
        best_q, best_r = None, None
        for sd in ARM_SEEDS:
            sd = list(sd)
            sd[0] = (sd[0] - S.BASE_YAW + math.pi) % (2 * math.pi) - math.pi          # (the seeds are in the world's turn)
            q = self.solve(torch.tensor(sd, device=p_t.device, dtype=torch.float32).expand(n, 6).clone(), p_t, R_t, iters=iters)
            r = self.residual(q, p_t, R_t, clearance=True)
            if best_q is None:
                best_q, best_r = q, r
            else:
                better = r < best_r
                best_q = torch.where(better[:, None], q, best_q)
                best_r = torch.where(better, r, best_r)
        return best_q

    def solve(self, q, p_t, R_t, iters=3, lam=4e-3, wr=0.4):
        """joint angles from q towards the hand at p_t (n, 3) turned R_t (n, 3, 3); what the hand's pose leaves free
        goes towards the preferred posture"""
        torch = self.t
        eye6 = torch.eye(6, device=q.device)
        for _ in range(iters):
            H, z, o = self.fk(q)
            ep = p_t - H[:, :3, 3]
            er = rot_log(torch, R_t @ H[:, :3, :3].transpose(1, 2))
            e = torch.cat([ep, wr * er], -1)                                         # (n, 6)
            Jv = torch.cross(z, H[:, None, :3, 3] - o, dim=-1)                       # (n, 6, 3)
            Jm = torch.cat([Jv, wr * z], -1).transpose(1, 2)                         # (n, 6 rows, 6 joints)
            A = Jm @ Jm.transpose(1, 2) + lam * eye6
            Jp = Jm.transpose(1, 2) @ torch.linalg.inv(A)                            # (damped) pseudo-inverse
            dq = (Jp @ e[..., None])[..., 0]
            pref = self.q_pref.clone().expand_as(q).clone()
            # (towards the hand: its direction, and the turn the UR's 133 mm lateral wrist offset adds at that distance)
            r_ = (p_t[:, :2] - self.base[:2]).norm(dim=1).clamp(min=0.2)
            pref[:, 0] = torch.remainder(torch.atan2(p_t[:, 1] - self.base[1], p_t[:, 0] - self.base[0]) - S.BASE_YAW + torch.asin((0.1333 / r_).clamp(max=1.0)) + math.pi, 2 * math.pi) - math.pi
            dn = self.w_pref * 0.3 * (pref - q)
            dq = dq + ((eye6 - Jp @ Jm) @ dn[..., None])[..., 0]
            q = torch.max(torch.min(q + dq.clamp(-0.2, 0.2), self.hi), self.lo)
        return q


# (the UR5e's starting poses, the first angle in the world's turn: over the belt, over the bin, the hand turned many ways)
ARM_SEEDS = ([1.63, -1.4, -1.55, 1.37, -1.57, -3.08], [1.63, -1.4, -1.55, 1.37, -1.57, -1.5], [1.63, -1.4, -1.55, 1.37, -1.57, -4.6],
             [1.85, -2.1, -1.2, 1.7, -1.57, -3.0], [1.30, -2.1, -1.2, 1.7, -1.57, -0.2], [2.30, -1.8, -1.4, 1.6, -1.57, -2.0],
             [3.40, -1.6, -1.6, 1.6, -1.57, -3.0], [1.00, -1.9, -1.3, 1.6, -1.57, -5.0])


def rot_log(torch, Re):
    """the rotation vector (axis times angle) of rotation matrices (n, 3, 3), right up to half a turn"""
    v = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], -1)
    c = ((Re[:, 0, 0] + Re[:, 1, 1] + Re[:, 2, 2] - 1) / 2).clamp(-1, 1)
    ang = torch.acos(c)
    s = v.norm(dim=1)
    w = v / s.clamp(min=1e-9)[:, None] * ang[:, None]
    # near half a turn: about the axis the rotation leaves alone (its largest diagonal column)
    k = torch.argmax(torch.diagonal(Re, dim1=1, dim2=2), dim=1)
    ax = Re[torch.arange(Re.shape[0], device=Re.device), :, k] + torch.nn.functional.one_hot(k, 3).float()
    ax = ax / ax.norm(dim=1, keepdim=True).clamp(min=1e-9) * math.pi
    return torch.where(((s < 1e-4) & (c < 0))[:, None], ax, torch.where((s < 1e-9)[:, None], v, w))


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class Camera:
    """turns the camera's depth and segmentation into what the network sees: per pixel its point in the cell
    (x, y, height) and its colour (shaded by its slope)"""

    def __init__(self, torch, dev, mjm):
        from sims import camera_dirs
        self.t = torch
        d = camera_dirs()                                       # (H*W, 3) unit rays in the camera's frame
        w = d / (-d[:, 2:3])                                    # per unit of planar depth
        cam = mjm.camera("cam")
        import mujoco
        dd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, dd)
        R = dd.cam_xmat[cam.id].reshape(3, 3)
        self.pos = torch.as_tensor(dd.cam_xpos[cam.id], dtype=torch.float32, device=dev)
        self.w = torch.as_tensor(w @ R.T, dtype=torch.float32, device=dev).reshape(S.CAM_H, S.CAM_W, 3)

    def image(self, depth, seg, rgba):
        """depth (n, H, W) planar, seg (n, H, W) geom ids (-1: none), rgba (n, ngeom, 4) -> (n, 6, H, W)"""
        torch = self.t
        depth = torch.nan_to_num(depth, nan=9.0, posinf=9.0, neginf=9.0)    # (a ray that hit nothing: far away)
        P = self.pos + depth[..., None] * self.w                # (n, H, W, 3)
        far = depth > 3.0
        P = torch.where(far[..., None], torch.zeros_like(P), P)
        ids = seg.clamp(min=0).long()
        col = torch.gather(rgba[..., :3], 1, ids.reshape(ids.shape[0], -1, 1).expand(-1, -1, 3)).reshape(*ids.shape, 3)
        col = torch.where((seg < 0)[..., None], torch.zeros_like(col), col)
        # shading: the surface's slope from neighbouring points (lit from above)
        gx = torch.zeros_like(P); gy = torch.zeros_like(P)
        gx[:, :, 1:-1] = P[:, :, 2:] - P[:, :, :-2]
        gy[:, 1:-1] = P[:, 2:] - P[:, :-2]
        nrm = torch.cross(gx, gy, dim=-1)
        nrm = nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-9)
        shade = 0.45 + 0.55 * nrm[..., 2].abs()
        col = col * shade[..., None]
        x = (P[..., 0] - 0.25) / 0.4
        y = (P[..., 1] - S.SEE_Y0) / 0.4
        h = P[..., 2].clamp(-0.05, 0.3) / 0.1
        img = torch.stack([x, y, h, col[..., 0], col[..., 1], col[..., 2]], 1)
        return torch.where(far[:, None], torch.zeros_like(img), img)


def make_seenet(torch):
    import torch.nn as nn
    F = nn.functional

    class SeeNet(nn.Module):
        """camera image (point map and colour) -> which pixels are the object (a mask), and from them and what the
        network makes of the whole picture, the object's box: centre (3), half-extents (3), yaw (cos 2, sin 2), seen"""

        def __init__(self):
            super().__init__()
            self.d1 = nn.Sequential(nn.Conv2d(6, 32, 3, 2, 1), nn.ELU(), nn.Conv2d(32, 32, 3, 1, 1), nn.ELU())      # 36x48
            self.d2 = nn.Sequential(nn.Conv2d(32, 64, 3, 1, 1), nn.ELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ELU())     # 18x24
            self.d3 = nn.Sequential(nn.Conv2d(64, 96, 3, 1, 1), nn.ELU(), nn.Conv2d(96, 96, 3, 2, 1), nn.ELU())     # 9x12
            self.u2 = nn.Sequential(nn.Conv2d(96 + 64, 64, 3, 1, 1), nn.ELU())
            self.u1 = nn.Sequential(nn.Conv2d(64 + 32, 32, 3, 1, 1), nn.ELU())
            self.m = nn.Conv2d(32 + 6, 1, 3, 1, 1)
            self.h = nn.Sequential(nn.Linear(96 + 12, 256), nn.ELU(), nn.Linear(256, 9))
            with torch.no_grad():
                self.m.bias.fill_(-2.0)          # (most of the picture is not the object)

        def forward(self, x, mask_out=False):
            f1 = self.d1(x); f2 = self.d2(f1); f3 = self.d3(f2)
            g2 = self.u2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], 1))
            g1 = self.u1(torch.cat([F.interpolate(g2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], 1))
            x = x[:, :, ::2, ::2]                                   # (the mask at half the camera's resolution: 36x48)
            logit = self.m(torch.cat([g1, x], 1))[:, 0]
            # the object's points, weighted by the mask: where they are, how they spread, how high they reach
            w = torch.sigmoid(logit) * (x[:, 3:6].abs().sum(1) > 0).float()
            ws = w.sum((1, 2)).clamp(min=1e-3)
            X = 0.25 + 0.4 * x[:, 0]; Y = S.SEE_Y0 + 0.4 * x[:, 1]; H = 0.1 * x[:, 2]
            mx = (w * X).sum((1, 2)) / ws; my = (w * Y).sum((1, 2)) / ws; mh = (w * H).sum((1, 2)) / ws
            dx, dy = X - mx[:, None, None], Y - my[:, None, None]
            cxx = (w * dx * dx).sum((1, 2)) / ws; cyy = (w * dy * dy).sum((1, 2)) / ws; cxy = (w * dx * dy).sum((1, 2)) / ws
            hmax = (torch.softmax((H * 200).masked_fill(w < 0.5, -1e4).flatten(1), 1) * H.flatten(1)).sum(1)
            area = ws / 100.0
            stats = torch.stack([(mx - 0.25) / 0.4, (my - S.SEE_Y0) / 0.4, mh * 10, cxx * 400, cyy * 400, cxy * 400, hmax * 10, area,
                                 torch.sqrt(cxx + cyy + 1e-8) * 20, (cxx - cyy) * 400, 2 * cxy * 400, (ws > 1).float()], 1)
            o = self.h(torch.cat([f3.mean((2, 3)), stats], 1))
            c = torch.stack([mx + 0.05 * torch.tanh(o[:, 0]), my + 0.05 * torch.tanh(o[:, 1]), 0.5 * hmax + 0.03 * torch.tanh(o[:, 2])], 1)
            e = 0.008 + F.softplus(o[:, 3:6]) * 0.04
            yw = torch.stack([cxx - cyy, 2 * cxy], 1) * 400 + o[:, 6:8] * 0.3
            yw = yw / (yw.norm(dim=1, keepdim=True) + 1e-6)
            out = (c, e, yw, o[:, 8])
            return out + (logit,) if mask_out else out
    return SeeNet()


def see_loss(torch, out, centre, ext, yaw2, seen, mask=None):
    c, e, yw, logit = out[:4]
    el = ((ext[:, 0] - ext[:, 1]) / ext[:, 0].clamp(min=1e-3)).clamp(0, 1)      # yaw matters for long things only
    m = seen.float()
    lc = (torch.nn.functional.smooth_l1_loss(c * 50, centre * 50, reduction="none").sum(1) * m).sum() / m.sum().clamp(min=1)
    le = (torch.nn.functional.smooth_l1_loss(e * 50, ext * 50, reduction="none").sum(1) * m).sum() / m.sum().clamp(min=1)
    ly = (((yw - yaw2) ** 2).sum(1) * el * m).sum() / m.sum().clamp(min=1)
    lv = torch.nn.functional.binary_cross_entropy_with_logits(logit, m)
    loss = lc + le + 2 * ly + 0.2 * lv
    if mask is not None and len(out) > 4:
        g = mask[:, ::2, ::2].float()
        pw = torch.tensor(20.0, device=mask.device)       # (the object is a small part of the picture)
        p = torch.sigmoid(out[4])
        dice = 1 - (2 * (p * g).sum((1, 2)) + 1) / (p.sum((1, 2)) + g.sum((1, 2)) + 1)
        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(out[4], g, pos_weight=pw) + 2.0 * dice.mean()
    return loss, {"centre_cm": float((((c.detach() - centre).norm(dim=1)) * m).sum() / m.sum().clamp(min=1) * 100),
                  "size_cm": float((((e.detach() - ext).abs().mean(1)) * m).sum() / m.sum().clamp(min=1) * 100)}


class GraspEnv:
    def __init__(self, torch, sim, lib, stage="reach", seed=1, test_objects=False, see=None, log=print):
        self.t = torch
        self.sim = sim
        self.n = n = sim.n
        self.dev = dev = sim.tdev
        self.stage = stage
        self.log = log
        tmpl, models, gs, ob, arrays, pts, info = lib
        self.info = info
        self.mjm = mjm = tmpl
        self.models = models                                           # (each object's own model: the finer picture for the view)
        self.gs, self.ob = gs, ob
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(seed)
        self.pts = torch.as_tensor(pts, device=dev)                     # (nobj, k, 3) surface points
        self.train_ids = torch.tensor([i for i, x in enumerate(info) if not x["test"]], device=dev)
        self.test_ids = torch.tensor([i for i, x in enumerate(info) if x["test"]], device=dev)
        self.pool = self.test_ids if test_objects else self.train_ids
        self.rgba_lib = torch.as_tensor(arrays["geom_rgba"], device=dev)    # (nobj, nslot, 4)
        self.belt_travel = torch.zeros(n, device=dev)     # how far the belt has run (for its slats in the 3D view)
        self.rgba = torch.as_tensor(np.array(tmpl.geom_rgba), dtype=torch.float32, device=dev)[None].repeat(n, 1, 1)
        J = lambda nm: mjm.joint(nm).qposadr[0]      # noqa: E731
        Dv = lambda nm: mjm.joint(nm).dofadr[0]      # noqa: E731
        self.qh = torch.tensor([J(j) for j in S.HAND_JOINTS], device=dev)         # the arm's six joints
        self.dh = torch.tensor([Dv(j) for j in S.HAND_JOINTS], device=dev)
        self.kin = ArmKin(torch, dev)
        self.hbody = mjm.body("hand").id
        self.qf = torch.tensor([J(j) for j in S.FINGER_JOINTS], device=dev)
        self.qs = torch.tensor([J(j) for j in S.GRIP_SENSE_JOINTS], device=dev)    # (flexions, spreads, fingertips' turns)
        self.q_tip = torch.tensor([J("%s_tip" % f) for f in S.FINGER_NAMES], device=dev)
        self.q_bpin = torch.tensor([J("%s_belt_pin" % f) for f in S.FINGER_NAMES], device=dev)
        self.qo, self.do_ = J("obj"), Dv("obj")
        self.qb, self.db = J("belt"), Dv("belt")
        self.a_belt = mjm.actuator("a_belt").id
        self.gsite = mjm.site("grasp").id
        self.tadr = torch.tensor([mjm.sensor("t_" + nm).adr[0] for nm in S.TOUCH_SITES], device=dev)
        # (the sensors summed as the robot feels them: each pad, and each belt's six segments together)
        M = np.zeros((len(S.TOUCH_SITES), len(S.TOUCH_NAMES)), np.float32)
        for i, nm in enumerate(S.TOUCH_SITES):
            f_, part = nm.split("_", 1)
            M[i, S.TOUCH_NAMES.index(f_ + ("_pad" if part == "pad" else "_belt"))] = 1.0
        self.tsum = torch.as_tensor(M, device=dev)
        self.qpos0 = torch.as_tensor(np.array(mjm.qpos0), dtype=torch.float32, device=dev)
        self.cam = Camera(torch, dev, mjm)
        self.see = see                       # the camera network (None: the true box, blurred, while it is learned)
        z = lambda *s: torch.zeros(*s, device=dev)   # noqa: E731
        self.obj = torch.zeros(n, dtype=torch.long, device=dev)
        self.tgt_p, self.tgt_e = z(n, 3), z(n, 3)
        self.curl, self.opp = z(n, 5), z(n)
        self.belt_v = z(n)
        self.z_rest = z(n)
        self.est_c, self.est_e, self.est_y, self.est_v, self.est_age = z(n, 3), z(n, 3), z(n, 2), z(n), z(n)
        self.prev_a = z(n, ACT_DIM)
        self.steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.ok_cnt, self.hold_cnt, self.bin_cnt = z(n), z(n), z(n)
        self.assisted = torch.zeros(n, dtype=torch.bool, device=dev)    # (episodes that started with the hand over the object)
        self.hv_avg = z(n, 2)                # the hand's speed over the belt, smoothed (exploration jitters it step to step)
        self.hv = z(n, 6)                    # the hand's speed (linear, angular), measured from its pose step to step
        self.g_prev, self.R_prev = z(n, 3), torch.eye(3, device=dev).repeat(n, 1, 1)
        self.q_cmd = z(n, 6)                 # the arm's joint targets
        # the arm's angles with the hand at rest over the belt (from a seed the arm likes: elbow up, wrist down)
        R0 = self._euler_R(torch.zeros(1, 3, device=dev))
        p0 = torch.as_tensor(S.HOME, dtype=torch.float32, device=dev)[None] - R0[:, :, 0] * 0 - torch.einsum("kij,j->ki", R0, torch.as_tensor(S.GRASP_PT, dtype=torch.float32, device=dev))
        qs = torch.tensor([[0.06, -1.4, -1.55, 1.37, -1.57, -3.08]], device=dev)
        self.q_home = self.kin.solve(qs, p0, R0, iters=200)
        self.prev_d = z(n) - 1               # the grasp point's distance a step ago (-1: just reset)
        self.prev_dd = z(n) - 1              # (place) the object's distance from over the bin a step ago
        self.lifted_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ep_ret = z(n)
        self.max_steps = int(EP_SECONDS[stage] / CTRL_DT)
        self.k = 0
        self.n_bad = 0
        self.assist = {"reach": 0.0, "grasp": 0.5, "place": 0.3}[stage]   # a share of episodes start with the hand over the object
        # the task's phase (over the object, down, closing, lifting, carrying, letting go), followed from what the robot
        # senses as the scripted controller follows it, whoever drives: the policy's memory of where it is in the task.
        # demo_a: what the controller would do now (what the policy imitates)
        self.phaser = Demo(self)
        self.demo_a = z(n, ACT_DIM)
        self.restart_phase(torch.arange(n, device=dev))
        if stage in ("grasp", "place") and n > 1:
            install_imitation(self)

    # ── resets ────────────────────────────────────────────────────────────────────────────────────────────────────
    def reset_all(self):
        self.reset(self.t.arange(self.n, device=self.dev))
        self.sim.refresh()

    def reset(self, idx, obj=None, mode=None, yaw=None, speed=None, x0=None, assist=None, drop=None):
        torch = self.t
        k = len(idx)
        if k == 0:
            return
        dev, g = self.dev, self.gen
        if obj is None:
            obj = self.pool[torch.randint(len(self.pool), (k,), generator=g, device=dev)]
        self.obj[idx] = obj
        self.sim.set_objects(idx, obj)
        self.rgba[idx[:, None], torch.as_tensor(self.gs, device=dev)[None]] = self.rgba_lib[obj]
        # the object's pose: upright, on a side, or anyhow (it settles on the belt in the first half second)
        r = torch.rand(k, generator=g, device=dev)
        if mode is None:
            mode = torch.where(r < 0.5, 0, torch.where(r < 0.85, 1, 2))
        else:
            mode = torch.full((k,), int(mode), device=dev)
        yw = (torch.rand(k, generator=g, device=dev) * 2 * math.pi) if yaw is None else torch.full((k,), float(yaw), device=dev)
        qz = torch.stack([torch.cos(yw / 2), torch.zeros_like(yw), torch.zeros_like(yw), torch.sin(yw / 2)], -1)
        side = torch.rand(k, generator=g, device=dev) < 0.5
        h = math.sqrt(0.5)
        q_side = torch.where(side[:, None], torch.tensor([h, h, 0, 0], device=dev), torch.tensor([h, 0, h, 0], device=dev))
        q_up = torch.tensor([1.0, 0, 0, 0], device=dev).expand(k, 4)
        q_any = random_quat(torch, k, g, dev)
        q = torch.where((mode == 0)[:, None], q_up, torch.where((mode == 1)[:, None], q_side, q_any))
        q = quat_mul(qz, q)
        R = quat_mat(q)
        p = torch.einsum("kij,kmj->kmi", R, self.pts[obj])
        zlow = p[..., 2].min(1).values
        if x0 is None:
            x0 = S.SPAWN_X[0] + (S.SPAWN_X[1] - S.SPAWN_X[0]) * torch.rand(k, generator=g, device=dev)
        else:
            x0 = torch.full((k,), float(x0), device=dev)
        y0 = S.BELT_Y + 0.03 * (torch.rand(k, generator=g, device=dev) * 2 - 1)
        qpos = self.qpos0[None].repeat(k, 1)
        z0 = -zlow + 0.006
        # dropped from above the belt, turning a little: where and how it lands is up to the physics (the test drops
        # every object; in training half of them fall from up to TRAIN_DROP)
        if drop:
            dh = float(drop) * (0.6 + 0.4 * torch.rand(k, generator=g, device=dev))
        else:
            dh = torch.where(torch.rand(k, generator=g, device=dev) < 0.5, TRAIN_DROP * torch.rand(k, generator=g, device=dev), torch.zeros(k, device=dev))
        falls = dh > 0.01
        z_rest0, q_rest0 = z0.clone(), q.clone()
        z0 = z0 + dh
        tilt = random_quat(torch, k, g, dev)
        q = torch.where(falls[:, None], torch.nn.functional.normalize(q + 0.25 * tilt * torch.sign((q * tilt).sum(-1, keepdim=True) + 1e-9), dim=-1), q)
        qpos[:, self.qo:self.qo + 3] = torch.stack([x0, y0, z0], -1)
        qpos[:, self.qo + 3:self.qo + 7] = q
        # the belt's speed
        v = (S.BELT_V[0] + (S.BELT_V[1] - S.BELT_V[0]) * torch.rand(k, generator=g, device=dev)) if speed is None else torch.full((k,), float(speed), device=dev)
        self.belt_v[idx] = v
        qvel = torch.zeros(k, self.mjm.nv, device=dev)
        qvel[:, self.db] = -v
        spin = 4.0 * (torch.rand(k, 3, generator=g, device=dev) * 2 - 1)            # spinning as it falls
        slide = torch.tensor([0.15, 0.05], device=dev) * (torch.rand(k, 2, generator=g, device=dev) * 2 - 1)   # (along the belt, and a little across it)
        qvel[:, self.do_ + 3:self.do_ + 6] = torch.where(falls[:, None], spin, torch.zeros_like(spin))
        qvel[:, self.do_:self.do_ + 2] = torch.where(falls[:, None], slide, torch.zeros_like(slide))
        # the hand: at rest, palm down, open (a little off each time)
        hp = torch.as_tensor(S.HOME, dtype=torch.float32, device=dev)[None] + 0.04 * (torch.rand(k, 3, generator=g, device=dev) * 2 - 1)
        hy = 0.3 * (torch.rand(k, generator=g, device=dev) * 2 - 1)
        # (the gripper open: each phalanx back, its fingertip and belt with it as the belt's parallelogram has them)
        qpos[:, self.qf[:4]] = S.FLEX_OPEN
        qpos[:, self.q_tip] = -S.FLEX_OPEN
        qpos[:, self.q_bpin] = S.FLEX_OPEN
        # a share of the grasp and place episodes start with the hand already over the object, turned across it
        # (the reach it learned before), so that it finds out early what closing the hand on things does
        pa = self.assist if assist is None else float(assist)
        self.assisted[idx] = False
        if pa > 0:
            cw, ew, yw2 = obb_of(torch, p + torch.stack([x0, y0, -zlow + 0.006], -1)[:, None])
            over = torch.rand(k, generator=g, device=dev) < pa
            hp_a = torch.stack([cw[:, 0] - 0.04 * v, cw[:, 1], cw[:, 2] + ew[:, 2] + 0.03 + 0.03 * torch.rand(k, generator=g, device=dev)], -1)
            hy_a = 0.5 * torch.atan2(yw2[:, 1], yw2[:, 0]) + math.pi / 2 + GRASP_YAW
            hy_a = torch.remainder(hy_a + math.pi / 2, math.pi) - math.pi / 2       # (a turn of pi is the same grasp)
            hp = torch.where(over[:, None], hp_a, hp)
            hy = torch.where(over, hy_a, hy)
            self.assisted[idx] = over
            # (with the hand already over it, the object rests on the belt: it is not dropped into the hand)
            qpos[:, self.qo + 2] = torch.where(over, z_rest0, qpos[:, self.qo + 2])
            qpos[:, self.qo + 3:self.qo + 7] = torch.where(over[:, None], q_rest0, qpos[:, self.qo + 3:self.qo + 7])
            qvel[:, self.do_:self.do_ + 6] = torch.where(over[:, None], torch.zeros_like(qvel[:, self.do_:self.do_ + 6]), qvel[:, self.do_:self.do_ + 6])
        e0 = torch.stack([hy, torch.zeros_like(hy), torch.zeros_like(hy)], -1)
        R0 = self._euler_R(e0)
        root = hp - torch.einsum("kij,j->ki", R0, torch.as_tensor(S.GRASP_PT, dtype=torch.float32, device=dev))
        q0 = self.kin.solve_seeds(root, R0)
        qpos[:, self.qh] = q0
        self.q_cmd[idx] = q0
        self.tgt_p[idx] = hp
        self.tgt_e[idx] = e0
        self.curl[idx] = 0.0
        self.opp[idx] = 0.0
        ctrl = torch.zeros(k, self.mjm.nu, device=dev)
        self._fill_ctrl(ctrl, self.tgt_p[idx], self.tgt_e[idx], self.curl[idx], self.opp[idx], idx=idx)
        H, _, _ = self.kin.fk(q0)
        self.R_prev[idx] = H[:, :3, :3]
        self.g_prev[idx] = H[:, :3, 3] + torch.einsum("kij,j->ki", H[:, :3, :3], torch.as_tensor(S.GRASP_PT, dtype=torch.float32, device=dev))
        self.hv[idx] = 0
        ctrl[:, self.a_belt] = -v
        self.sim.set_rows(idx, qpos, qvel, ctrl)
        self.steps[idx] = 0
        self.ok_cnt[idx] = 0
        self.hv_avg[idx] = 0
        self.prev_d[idx] = -1
        self.prev_dd[idx] = -1
        self.hold_cnt[idx] = 0
        self.bin_cnt[idx] = 0
        self.lifted_ever[idx] = False
        self.ep_ret[idx] = 0
        self.prev_a[idx] = 0
        self.z_rest[idx] = -zlow
        self.est_age[idx] = 9.0
        self.est_v[idx] = 0.0
        self.est_c[idx] = torch.stack([x0, y0, -zlow / 2], -1)
        self.est_e[idx] = 0.03
        self.est_y[idx] = torch.tensor([1.0, 0.0], device=dev)
        self.restart_phase(idx)

    def restart_phase(self, idx):
        """the task from its start: over the object first, the hand open"""
        self.phaser.reset(idx)
        self.demo_a[idx] = 0.0
        self.demo_a[idx, 6:] = -1.0

    def phase_obs(self):
        torch = self.t
        ph = self.phaser
        oh = torch.nn.functional.one_hot(ph.phase.clamp(0, 5), 6).float()
        return torch.cat([oh, (ph.timer / 40.0).clamp(max=1.5)[:, None], torch.cos(ph.plan_yaw)[:, None], torch.sin(ph.plan_yaw)[:, None],
                          (ph.plan_z * 10)[:, None]], 1)

    def restart_clock(self, idx):
        """(after a dropped object has landed) the episode starts now: its clock and counters from zero"""
        self.steps[idx] = 0
        for a in (self.ok_cnt, self.hold_cnt, self.bin_cnt, self.ep_ret):
            a[idx] = 0
        self.prev_d[idx] = -1
        self.prev_dd[idx] = -1
        self.lifted_ever[idx] = False

    def _fill_ctrl(self, ctrl, p, e, curl, opp, idx=None):
        """the arm's servos from where the grasp point should be (palm down, turned by yaw, pitch and roll): the joint
        angles that put the hand there (or as near as the arm can); the fingers' joints from their curls; the thumb's
        base from its swing"""
        torch = self.t
        R = self._euler_R(e)
        gp = torch.as_tensor(S.GRASP_PT, dtype=torch.float32, device=self.dev)
        root = p - torch.einsum("kij,j->ki", R, gp)
        if idx is None:
            q = self.kin.solve(self.q_cmd, root, R, iters=6)
            self.q_cmd = q
            ctrl[:, 0:6] = self.q_cmd
        else:
            ctrl[:, 0:6] = self.q_cmd[idx]
        # the gripper: curl[:, :4] each finger's flexion (0 open, 1 closed: the servo then presses with its torque),
        # curl[:, 4] and opp the spreads of the two finger pairs (0 parallel, 1 at 90 degrees from each other)
        ctrl[:, 6:10] = S.FLEX_OPEN + curl[:, :4] * (S.FLEX_CLOSED - S.FLEX_OPEN)
        ctrl[:, 10] = -curl[:, 4] * S.SPREAD_FULL
        ctrl[:, 11] = -opp * S.SPREAD_FULL
        return ctrl

    def _euler_R(self, e):
        torch = self.t
        yw, pt, rl = e.unbind(-1)
        cz, sz, cy, sy, cx, sx = torch.cos(yw), torch.sin(yw), torch.cos(pt), torch.sin(pt), torch.cos(rl), torch.sin(rl)
        one, zero = torch.ones_like(yw), torch.zeros_like(yw)
        Rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(-1, 3, 3)
        Ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(-1, 3, 3)
        Rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(-1, 3, 3)
        return Rz @ Ry @ Rx

    # ── what is true (for the critic and the rewards) ─────────────────────────────────────────────────────────────
    def truth(self):
        torch = self.t
        sim = self.sim
        op = sim.xpos[:, self.ob].float()
        oq = sim.xquat[:, self.ob].float()
        R = quat_mat(oq)
        pw = torch.einsum("kij,kmj->kmi", R, self.pts[self.obj]) + op[:, None]
        c, e, y = obb_of(torch, pw)
        return op, oq, c, e, y

    def perceive(self):
        """a camera frame: the network's box of what it sees (or, without a network, the true box with errors like
        a camera's while the network is still to be learned)"""
        torch = self.t
        depth, seg = self.sim.render()
        depth = depth.float()
        img = self.cam.image(depth, seg, self.rgba)
        objpix = torch.isin(seg, torch.as_tensor(self.gs, device=self.dev)).sum((1, 2))
        if self.see is not None:
            with torch.no_grad():            # (in pieces: thousands of pictures at once would fill the GPU's memory)
                outs = [self.see(img[k:k + 512]) for k in range(0, img.shape[0], 512)]
                c, e, yw, logit = [torch.cat([o[i] for o in outs]) for i in range(4)]
            seen = torch.sigmoid(logit) > 0.5
        else:
            _, _, c, e, yw = self.truth()
            c = c + 0.006 * torch.randn(c.shape, generator=self.gen, device=self.dev)
            e = e * (1 + 0.08 * torch.randn(e.shape, generator=self.gen, device=self.dev))
            seen = objpix >= 6
        ok_ = torch.isfinite(c).all(1) & torch.isfinite(e).all(1) & torch.isfinite(yw).all(1)
        seen = seen & ok_
        # the fingers down round the object hide part of it from the camera and are taken for part of it (its top seen
        # up to 2 cm too high, its axis turned): then where it is is still followed (touched, it slows down on the
        # belt), but its height, size and axis are kept as last seen clearly
        g = self.sim.site_xpos[:, self.gsite].float()
        hidden = ((g[:, :2] - self.est_c[:, :2]).norm(dim=1) < 0.08) & (g[:, 2] < self.est_c[:, 2] + self.est_e[:, 2] + 0.01)
        kept_e, kept_y = self.est_e.clone(), self.est_y.clone()
        c, e, yw = torch.nan_to_num(c), torch.nan_to_num(e), torch.nan_to_num(yw)
        old = self.est_c.clone()
        dt = self.est_age.clamp(min=CTRL_DT)
        vx = (c[:, 0] - old[:, 0]) / dt
        upd = seen
        self.est_v = torch.where(upd & (self.est_age < 1.0), 0.6 * self.est_v + 0.4 * vx.clamp(-0.3, 0.3), self.est_v)
        self.est_c = torch.where(upd[:, None], c, self.est_c)
        self.est_e = torch.where(upd[:, None], e, self.est_e)
        self.est_y = torch.where(upd[:, None], yw, self.est_y)
        self.est_c[:, 2] = torch.where(hidden, old[:, 2], self.est_c[:, 2])
        self.est_e = torch.where(hidden[:, None], kept_e, self.est_e)
        self.est_y = torch.where(hidden[:, None], kept_y, self.est_y)
        self.est_age = torch.where(upd, torch.zeros_like(self.est_age), self.est_age)
        self.last_img = img
        self.last_seg = seg
        return img, objpix

    # ── a control step ────────────────────────────────────────────────────────────────────────────────────────────
    def step(self, a):
        torch = self.t
        sim = self.sim
        a = a.clamp(-1, 1)
        self.tgt_p = self.tgt_p + a[:, 0:3] * 0.018
        lo = torch.as_tensor(WORK_LO, dtype=torch.float32, device=self.dev)
        hi = torch.as_tensor(WORK_HI, dtype=torch.float32, device=self.dev)
        self.tgt_p = torch.max(torch.min(self.tgt_p, hi), lo)
        de = torch.stack([a[:, 3] * 0.10, a[:, 4] * 0.06, a[:, 5] * 0.06], -1)
        self.tgt_e = self.tgt_e + de
        self.tgt_e[:, 0] = self.tgt_e[:, 0].clamp(-YAW_MAX, YAW_MAX)
        self.tgt_e[:, 1:] = self.tgt_e[:, 1:].clamp(-0.7, 0.7)
        # the fingers and the thumb as a servo hand moves them: the action is where each one is to be (0 open, 1 closed;
        # below 0 open too) and it goes there no faster than CURL_RATE a step. (As a speed added up step by step, the
        # spread of the actions while it learns cancels out and the fingers almost never close on the object at the
        # right moment: at a realistic speed it never found out what closing the hand does.)
        self.curl = self.curl + (a[:, 6:11].clamp(0, 1) - self.curl).clamp(-CURL_RATE, CURL_RATE)
        self.opp = self.opp + (a[:, 11].clamp(0, 1) - self.opp).clamp(-CURL_RATE, CURL_RATE)
        ctrl = sim.ctrl.clone().float()
        self._fill_ctrl(ctrl, self.tgt_p, self.tgt_e, self.curl, self.opp)
        ctrl[:, self.a_belt] = -self.belt_v
        sim.ctrl[:] = ctrl.to(sim.ctrl.dtype)
        # the grasp test: once it holds the object up, it is pushed about (1.2 N, a new way every 0.2 s)
        sim.xfrc[:, self.ob] = 0
        sim.hold_belt(self.qb, self.db, -self.belt_v)          # (the belt slab back in its place, at the belt's speed)
        self.belt_travel = self.belt_travel + self.belt_v * CTRL_DT
        if self.stage in ("grasp", "place"):
            push = (self.hold_cnt >= HOLD_STEPS // 2) & (self.hold_cnt < HOLD_STEPS)
            if bool(push.any()):
                if self.k % 5 == 0 or not hasattr(self, "_push_dir"):
                    d_ = torch.randn(self.n, 3, generator=self.gen, device=self.dev)
                    self._push_dir = d_ / d_.norm(dim=1, keepdim=True)
                sim.xfrc[:, self.ob, :3] = (1.2 * self._push_dir * push[:, None].float()).to(sim.xfrc.dtype)
        sim.step()
        g_, R_ = self.hand_state()
        Rd = R_ @ self.R_prev.transpose(1, 2)
        w_ = 0.5 * torch.stack([Rd[:, 2, 1] - Rd[:, 1, 2], Rd[:, 0, 2] - Rd[:, 2, 0], Rd[:, 1, 0] - Rd[:, 0, 1]], -1)
        self.hv = torch.cat([(g_ - self.g_prev) / CTRL_DT, w_ / CTRL_DT], -1)
        self.g_prev, self.R_prev = g_.clone(), R_.clone()
        self.k += 1
        self.steps += 1
        self.est_age += CTRL_DT
        self.est_c[:, 0] -= self.belt_v * CTRL_DT                 # carried by the belt between camera frames
        if self.k % CAM_EVERY == 0:
            self.perceive()
        rew, done, info = self.reward(a)
        # a cell whose physics blew up (rare, among thousands): it ends here and starts again, and teaches nothing
        bad = ~torch.isfinite(rew) | ~torch.isfinite(sim.qpos).all(1) | ~torch.isfinite(sim.qvel).all(1)
        if bool(bad.any()):
            self.n_bad += int(bad.sum())
            rew = torch.where(bad, torch.zeros_like(rew), rew)
            done = done | bad
            info["timeout"] = info["timeout"] | bad
            info["success"] = info["success"] & ~bad
            info["fail"] = info["fail"] & ~bad
            info["d"] = torch.nan_to_num(info["d"], nan=0.0, posinf=0.0, neginf=0.0)
        self.prev_a = a
        self.ep_ret += rew
        self.demo_a = self.phaser.act()
        return rew, done, info

    # ── rewards, success and failure ──────────────────────────────────────────────────────────────────────────────
    def hand_state(self):
        sim = self.sim
        g = sim.site_xpos[:, self.gsite].float()
        R = sim.site_xmat[:, self.gsite].float().reshape(-1, 3, 3)
        return g, R

    def touches(self):
        """(n, 8): what the four pads and the four belts feel (N)"""
        f = self.sim.sens[:, self.tadr].float()
        return f @ self.tsum

    def reward(self, a):
        torch = self.t
        st = self.stage
        sim = self.sim
        g, R = self.hand_state()
        op, oq, c, e, y = self.truth()
        ov = sim.qvel[:, self.do_:self.do_ + 3].float()
        top = c[:, 2] + e[:, 2]
        T = torch.stack([c[:, 0], c[:, 1], torch.max(c[:, 2], top - 0.05)], -1)       # where the grasp point should go
        d = (g - T).norm(dim=1)
        dxy = (g[:, :2] - T[:, :2]).norm(dim=1)
        dz = (g[:, 2] - T[:, 2]).abs()
        # near (within ~15 cm) and far (from across the cell) terms: tanh(8 d) alone is flat a hand's length away,
        # and the policy then never finds the object
        r_reach = 0.5 * (1 - torch.tanh(8 * d)) + 0.5 * (1 - torch.tanh(2.5 * d))
        # and the distance gained this step (a potential: it adds up to the start's distance minus the end's)
        gain = torch.where(self.prev_d >= 0, (self.prev_d - d).clamp(-0.05, 0.05), torch.zeros_like(d))
        self.prev_d = d.detach().clone()
        # palm down; fingers across the object's long side (the thumb and the fingers close along the hand's x)
        level = R[:, 2, 2]
        hx = R[:, :2, 0]
        yaw_h = torch.atan2(hx[:, 1], hx[:, 0])
        psi = 0.5 * torch.atan2(y[:, 1], y[:, 0])
        align = torch.cos(2 * (yaw_h - psi - math.pi / 2 - GRASP_YAW))     # 1: turned as the grasp needs (see GRASP_YAW)
        elong = ((e[:, 0] - e[:, 1]) / e[:, 0].clamp(min=1e-3)).clamp(0, 1)
        r_align = elong * (align + 1) / 2
        f = self.touches()
        fing = f[:, 0:4] + f[:, 4:8]                                       # (each finger: its pad and its belt)
        fn = torch.log1p(fing) / math.log1p(10.0)
        # the two sides that close against each other: finger1 and finger2 (one spread motor) against finger3 and finger4
        pinch = torch.min(fn[:, 0:2].max(1).values, fn[:, 2:4].max(1).values).clamp(0, 1)
        wrap = fn.clamp(0, 1).mean(1) * pinch                              # (more fingers round it, pads and belts)
        held = (fing[:, 0:2].max(1).values > 0.3) & (fing[:, 2:4].max(1).values > 0.3)
        lift = op[:, 2] - self.z_rest
        lifted = (lift > LIFT_OK) & held
        rel_v = (ov[:, 0] + self.belt_v).abs() + ov[:, 1].abs()
        on_belt = (op[:, 2] < self.z_rest + 0.015)
        knock = torch.where(on_belt & ~held, (rel_v - 0.03).clamp(min=0), torch.zeros_like(rel_v))
        rate = ((a - self.prev_a) ** 2).mean(1)
        crush = (f.max(1).values - 25.0).clamp(min=0) / 25.0
        low = (Z_MIN - 0.004 - g[:, 2]).clamp(min=0) * 50
        hv = self.hv[:, :2]
        self.hv_avg = 0.85 * self.hv_avg + 0.15 * hv
        match = (self.hv_avg[:, 0] + self.belt_v).abs() + self.hv_avg[:, 1].abs()
        early = self.steps < SETTLE                                        # (the object falling and settling on the belt)
        self.z_rest = torch.where(self.steps == SETTLE, op[:, 2], self.z_rest)
        r = 0.6 * r_reach + 20.0 * gain + 0.25 * r_align + 0.1 * level.clamp(min=0) - 0.05 * rate - 1.0 * knock - 0.5 * crush - low
        success = torch.zeros_like(held)
        fail = (op[:, 0] < S.EXIT_X) | (op[:, 2] < -0.08)
        in_bin = ((op[:, 0] - S.BIN_C[0]).abs() < S.BIN_HALF[0]) & ((op[:, 1] - S.BIN_C[1]).abs() < S.BIN_HALF[1]) & (op[:, 2] < S.BIN_H) & (op[:, 2] > -0.02)
        if st == "reach":
            # (within 4 cm of the grasp point, palm about level, turned roughly across a long object, keeping roughly
            # with the belt, for two steps: what a grasp can start from. The earlier test, 2.5 cm and 12 cm/s for three
            # steps under the exploration's jitter, was never met in any run, so the success bonus never paid)
            ok = (dxy < 0.04) & (dz < 0.04) & (level > 0.8) & ((elong < 0.3) | (align > 0.5)) & (match < 0.2) & ~early
            self.ok_cnt = torch.where(ok, self.ok_cnt + 1, torch.zeros_like(self.ok_cnt))
            success = self.ok_cnt >= 2
            r = r + 1.0 * r_reach * (dxy < 0.04).float() * (1 - torch.tanh(15 * dz)) + 10.0 * success.float()
        else:
            near = (d < 0.05).float()
            self.hold_cnt = torch.where(lifted, self.hold_cnt + 1, torch.zeros_like(self.hold_cnt))
            grasped = self.hold_cnt >= HOLD_STEPS
            if st == "grasp":
                r = r + 0.6 * pinch + 0.6 * wrap + 0.3 * near * self.curl[:, :4].mean(1)
                r = r + torch.where(held, 10.0 * lift.clamp(0, 0.14), torch.zeros_like(lift))
                r = r + 0.3 * lifted.float()
                success = grasped
                r = r + 20.0 * success.float()
            else:
                # placing: no reward for holding as such (a policy would hold forever); what pays is the object's
                # distance gained towards over the bin while it is in the hand (a potential: lifting it counts, holding
                # it still does not), letting it go over the bin, and it resting there
                self.lifted_ever = self.lifted_ever | grasped
                r = r + (0.3 * pinch + 0.3 * near * self.curl[:, :4].mean(1)) * (~self.lifted_ever).float()
                dd = (op - torch.as_tensor(DROP, dtype=torch.float32, device=self.dev)).norm(dim=1)
                up = (op[:, 2] > self.z_rest + 0.03) & ~in_bin & ~early     # carried (the touch sites need not feel it)
                gain_b = torch.where((self.prev_dd >= 0) & up, (self.prev_dd - dd).clamp(-0.05, 0.05), torch.zeros_like(dd))
                self.prev_dd = torch.where(up, dd, -torch.ones_like(dd))
                r = r + 40.0 * gain_b
                over = ((op[:, 0] - S.BIN_C[0]).abs() < S.BIN_HALF[0] - 0.02) & ((op[:, 1] - S.BIN_C[1]).abs() < S.BIN_HALF[1] - 0.02)
                lifted_some = op[:, 2] > self.z_rest + 0.03
                r = r + torch.where(over & lifted_some & (op[:, 2] < 0.25), 1.5 * (1 - self.curl[:, :4].mean(1)), torch.zeros_like(dd))
                resting = in_bin & (f.max(1).values < 0.2) & (ov.norm(dim=1) < 0.05)
                self.bin_cnt = torch.where(resting, self.bin_cnt + 1, torch.zeros_like(self.bin_cnt))
                success = self.bin_cnt >= 8
                r = r + 30.0 * success.float()
                fail = fail | (self.lifted_ever & ~in_bin & (op[:, 2] < self.z_rest - 0.03))
        r = torch.where(fail, r - 5.0, r)
        # success ends the episode: it is worth at least what the rest of the episode could have paid step by step
        # (else the policy learns to hover just short of it, collecting the shaping instead)
        left = (self.max_steps - self.steps).clamp(min=0).float()
        r = r + torch.where(success, (2.5 if st == "reach" else 5.0) * left, torch.zeros_like(r))
        timeout = self.steps >= self.max_steps
        done = success | fail | timeout
        info = {"success": success, "fail": fail, "timeout": timeout & ~success & ~fail, "d": d, "lift": lift, "held": held,
                "lifted": lifted, "in_bin": in_bin, "touch": f, "T": T, "g": g}
        self._last = (g, R, op, oq, c, e, y, f, held, lift)
        return r, done, info

    # ── what the policy and the critic get ────────────────────────────────────────────────────────────────────────
    def obs(self):
        torch = self.t
        sim = self.sim
        g, R = self.hand_state()
        hv = self.hv
        fq = sim.qpos[:, self.qs].float()
        f = self.touches()
        tn = torch.log1p(f) / math.log1p(20.0)
        ec, ee, ey = self.est_c, self.est_e, self.est_y
        top = ec[:, 2] + ee[:, 2]
        T = torch.stack([ec[:, 0], ec[:, 1], torch.max(ec[:, 2], top - 0.05)], -1)
        hx = R[:, :2, 0]
        yaw_h = torch.atan2(hx[:, 1], hx[:, 0])
        psi = 0.5 * torch.atan2(ey[:, 1], ey[:, 0])
        dy = 2 * (yaw_h - psi - math.pi / 2 - GRASP_YAW)
        drop = torch.as_tensor(DROP, dtype=torch.float32, device=self.dev)
        obs = torch.cat([
            g, R[:, :, 0], R[:, :, 2],                               # 3 + 3 + 3
            (self.tgt_p - g) * 10, hv[:, :3], hv[:, 3:] * 0.2,       # 3 + 3 + 3
            fq / 1.5, self.curl, self.opp[:, None],                  # 10 + 5 + 1 (flexions, spreads, fingertips' turns)
            tn,                                                      # 8: the pads and the belts (see S.TOUCH_NAMES)
            (T - g) * 5, ec, ee * 10, ey, torch.stack([torch.cos(dy), torch.sin(dy)], -1),    # 3 + 3 + 3 + 2 + 2
            (self.est_age.clamp(max=3) / 3)[:, None], (self.belt_v * 10)[:, None], (self.est_v * 10)[:, None],   # 3
            (drop - g) * 3,                                           # 3
            self.prev_a,                                              # 12
        ], 1)
        ph = self.phase_obs()                                         # 10: the task's phase (last, in both)
        op, oq, c, e, y = self.truth()
        ov = sim.qvel[:, self.do_:self.do_ + 6].float()
        st = torch.zeros(self.n, 3, device=self.dev)
        st[:, STAGES.index(self.stage)] = 1
        priv = torch.cat([obs, (c - g) * 5, oq, ov[:, :3], ov[:, 3:] * 0.1, e * 10, y, ((op[:, 2] - self.z_rest) * 10)[:, None],
                          (f > 0.3).float(), st, (self.steps.float() / self.max_steps)[:, None], self.lifted_ever.float()[:, None], ph], 1)
        obs = torch.cat([obs, ph], 1)
        return torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100), torch.nan_to_num(priv, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100)


# ── learning from demonstrations (the place stage) ──────────────────────────────────────────────────────────────────
# Carrying an object a metre to the bin and letting go there is too long a chain for PPO to stumble on. A scripted
# controller that uses only what the robot senses (its hand, and the camera network's box of the object) shows how:
# the policy first imitates it (behaviour cloning), then PPO carries on with the same rewards and improves on it.
class Demo:
    """the scripted controller: over the object, down, close, lift, carry over the bin, open. It feels the object: if
    its touch sensors say the hand holds nothing while it lifts or carries, it opens and goes back to try again"""

    def __init__(self, env):
        t = env.t
        self.env = env
        self.phase = t.zeros(env.n, dtype=t.long, device=env.dev)
        self.timer = t.zeros(env.n, device=env.dev)
        self.empty = t.zeros(env.n, device=env.dev)      # (control steps in a row the hand has felt nothing in it)
        self.plan_yaw = t.zeros(env.n, device=env.dev)   # (the grasp chosen from above: the hand's turn and height)
        self.plan_z = t.zeros(env.n, device=env.dev)
        self.plan_dy = t.zeros(env.n, device=env.dev)
        self.plan_cross = t.zeros(env.n, dtype=t.bool, device=env.dev)   # (the fingers' layout chosen from above)
        self.top = t.zeros(env.n, dtype=t.long, device=env.dev)      # (this episode: the furthest phase reached,
        self.n_lost = t.zeros(env.n, dtype=t.long, device=env.dev)   # how often the object slipped from the hand,
        self.n_stuck = t.zeros(env.n, dtype=t.long, device=env.dev)  # how often the descent got stuck,
        self.n_false = t.zeros(env.n, dtype=t.long, device=env.dev)  # how often it let go of what it still held)

    def reset(self, idx):
        self.phase[idx] = 0
        self.timer[idx] = 0
        self.empty[idx] = 0
        self.top[idx] = 0
        self.n_lost[idx] = 0
        self.n_stuck[idx] = 0
        self.n_false[idx] = 0

    def act(self):
        env, torch = self.env, self.env.t
        n, dev, phase, timer = env.n, env.dev, self.phase, self.timer
        g, R = env.hand_state()
        ec, ee, ey = env.est_c, env.est_e, env.est_y
        # (where the camera sees the object now, not ahead of it: an object the fingers touch slows down on the belt)
        T = torch.stack([ec[:, 0], ec[:, 1], (torch.max(ec[:, 2], ec[:, 2] + ee[:, 2] - 0.05) + GRASP_DZ).clamp(min=Z_MIN)], -1)
        psi = 0.5 * torch.atan2(ey[:, 1], ey[:, 0])
        want = torch.remainder(psi + math.pi + GRASP_YAW, math.pi) - math.pi / 2
        # of the two ways round (a grasp turned half a turn is the same grasp), the one the arm reaches better
        if self.timer.sum() == 0 or int(self.timer.max()) % 10 == 0:
            alt = torch.where(want > 0, want - math.pi, want + math.pi)
            gp = torch.as_tensor(S.GRASP_PT, dtype=torch.float32, device=dev)
            res = []
            for yv in (want, alt):
                Rw = env._euler_R(torch.stack([yv, torch.zeros_like(yv), torch.zeros_like(yv)], -1))
                root = T - torch.einsum("kij,j->ki", Rw, gp)
                res.append(env.kin.residual(env.kin.solve(env.q_cmd.clone(), root, Rw, iters=12), root, Rw))
            self.flip = res[1] + 0.01 < res[0]
        if getattr(self, "flip", None) is not None:
            want = torch.where(self.flip, torch.where(want > 0, want - math.pi, want + math.pi), want)
        # going down and closing: the grasp chosen from above is kept. The fingers round the object hide part of it
        # from the camera and are taken for part of it (its top seen up to 2 cm too high, its axis turned); where it
        # is is still followed (touched, it slows down on the belt)
        down = (phase == 1) | (phase == 2)
        want = torch.where(down, self.plan_yaw, want)
        T = torch.stack([T[:, 0], T[:, 1], torch.where(down, self.plan_z, T[:, 2])], -1)
        want_g, z_g = want.clone(), T[:, 2].clone()
        # (the grasp point a little towards the thumb's side: along the hand's -y, as the hand will be turned)
        dy = torch.where(down, self.plan_dy, GRASP_DY + GRASP_DY_W * (ee[:, 1] - 0.015).clamp(min=0))
        dy_g = dy.clone()
        T = T - (dy * S.SIDE)[:, None] * torch.stack([-torch.sin(want), torch.cos(want), torch.zeros_like(want)], -1)
        # carrying and over the bin: the fingers pointing away from the arm's base (a pose the arm reaches well there)
        out = torch.atan2(env.tgt_p[:, 1] - S.BASE_POS[1], env.tgt_p[:, 0] - S.BASE_POS[0])
        out = torch.where(out > YAW_MAX, out - 2 * math.pi, torch.where(out < -YAW_MAX, out + 2 * math.pi, out)).clamp(-YAW_MAX, YAW_MAX)
        want = torch.where(phase >= 4, out, want)
        a = torch.zeros(n, ACT_DIM, device=dev)
        tgt = T.clone()
        tgt[:, 0] = torch.where(phase == 0, tgt[:, 0].clamp(max=GRASP_WAIT_X), tgt[:, 0])   # (an object still out of reach: waited for)
        tgt[:, 2] = torch.where(phase == 0, T[:, 2] + 0.07, T[:, 2])
        lift = torch.stack([env.tgt_p[:, 0], env.tgt_p[:, 1], torch.full((n,), 0.20, device=dev)], -1)
        drop = torch.as_tensor(DROP, dtype=torch.float32, device=dev).expand(n, 3)
        # (closing: the hand keeps going with the object as the belt carries it)
        tgt = torch.where((phase == 3)[:, None], lift, tgt)
        # carrying: round the arm's base at a steady distance from it (an arc, as a robot programmer would), not in
        # a straight line that cuts close past the base where the arm would have to fold up
        b0 = torch.as_tensor(S.BASE_POS[:2], dtype=torch.float32, device=dev)
        rel_now, rel_d = env.tgt_p[:, :2] - b0, drop[:, :2] - b0
        r_now = rel_now.norm(dim=1).clamp(min=1e-3)
        th_now = torch.atan2(rel_now[:, 1], rel_now[:, 0])
        r_d = rel_d.norm(dim=1)
        th_d = torch.atan2(rel_d[:, 1], rel_d[:, 0])
        dth = torch.remainder(th_d - th_now + math.pi, 2 * math.pi) - math.pi
        th_n = th_now + dth.clamp(-0.03 / r_now, 0.03 / r_now)
        r_n = r_now + (r_d - r_now).clamp(-0.012, 0.012)
        arc = torch.stack([b0[0] + r_n * torch.cos(th_n), b0[1] + r_n * torch.sin(th_n), drop[:, 2]], -1)
        arc = torch.where(((env.tgt_p[:, :2] - drop[:, :2]).norm(dim=1) < 0.03)[:, None], drop, arc)
        tgt = torch.where((phase >= 4)[:, None], arc, tgt)
        sp = torch.where(phase >= 3, 0.6, 1.0)
        sp = torch.where((phase == 3) & (timer < 30), 0.2, sp)               # (the first centimetres of the lift slowly: the grip settles)
        a[:, :3] = ((tgt - env.tgt_p) / 0.018).clamp(-1, 1) * sp[:, None]   # (carrying: steadier)
        # (the first moments of the lift: the hand keeps going with the belt, while the object's underside still touches
        # it; standing still, it let the belt drag the object out of the fingers)
        a[:, 0] = torch.where((phase == 3) & (timer < 20), a[:, 0] - env.belt_v * CTRL_DT / 0.018, a[:, 0])
        a[:, 3] = ((want - env.tgt_e[:, 0]) / 0.10).clamp(-1, 1) * torch.where(phase >= 4, 0.35, 1.0)     # (turning gently with it in hand)
        # fingers tilted down to grasp (the arm reaches low on the belt far better so), level to carry
        want_e = torch.zeros(n, 2, device=dev)          # (the palm level: on the hand alone, tilting it lost a third of the grasps)
        a[:, 4:6] = ((want_e - env.tgt_e[:, 1:]) / 0.06).clamp(-1, 1)
        close = (phase >= 2) & (phase < 5)
        a[:, 6:10] = torch.where(close[:, None], torch.ones(n, 4, device=dev), -torch.ones(n, 4, device=dev))
        # the fingers' layout, set from above: round things (a fruit) between all four fingers at 90 degrees; long things
        # between the two parallel pairs, square across their long side
        cross = (ee[:, 0] - ee[:, 1]) < 0.3 * ee[:, 0].clamp(min=1e-3)
        cross = torch.where(phase >= 1, self.plan_cross, cross)
        a[:, 10] = torch.where(cross, torch.ones(n, device=dev), -torch.ones(n, device=dev))
        a[:, 11] = a[:, 10]
        d = g - T
        timer += 1
        nxt = (phase == 0) & (d[:, :2].norm(dim=1) < 0.012) & (timer > 8)
        nxt |= (phase == 0) & (d[:, :2].norm(dim=1) < 0.025) & (timer > 20)   # (the camera's box jumps by a centimetre or two)
        nxt |= (phase == 1) & (d.norm(dim=1) < 0.012) & (timer > 6)
        nxt |= (phase == 1) & (d[:, :2].norm(dim=1) < 0.02) & (timer > 15)     # (held up short by the belt or the object)
        nxt |= (phase == 2) & (timer > 12) & (((env.curl[:, :4].mean(1) > 0.95) & (timer > 24)) | (timer > 40))   # (lifted only once the hand has closed)
        nxt |= (phase == 3) & (env.tgt_p[:, 2] > 0.19) & (timer > 30)
        nxt |= (phase == 4) & ((env.tgt_p - drop).norm(dim=1) < 0.01)
        # (a descent that does not get there, the arm unable to follow that grasp: planned again from above)
        stuck = (phase == 1) & ~nxt & (timer > 30)
        go = nxt & (phase == 0)
        self.plan_yaw = torch.where(go, want_g, self.plan_yaw)
        self.plan_z = torch.where(go, (z_g - 0.008 * (self.n_lost - self.n_false).clamp(0, 2)).clamp(min=Z_MIN), self.plan_z)   # (after a slip: deeper)
        self.plan_dy = torch.where(go, dy_g, self.plan_dy)
        self.plan_cross = torch.where(go, (ee[:, 0] - ee[:, 1]) < 0.3 * ee[:, 0].clamp(min=1e-3), self.plan_cross)
        # what the gripper feels (the same test as the reward's): a finger on each side pressing, by its pad or its belt
        f = env.touches()
        fing = f[:, 0:4] + f[:, 4:8]
        held = (fing[:, 0:2].max(1).values > 0.2) & (fing[:, 2:4].max(1).values > 0.2)
        self.empty = torch.where(held | (phase < 3) | (phase > 4), torch.zeros_like(self.empty), self.empty + 1)
        lost = (((phase == 3) & (timer > 8)) | (phase == 4)) & (self.empty >= 8)
        self.n_lost += lost.long()
        up = env.sim.xpos[:, env.ob, 2].float() > env.z_rest + 0.02     # (for the log only: was it still up, held?)
        self.n_false += (lost & up).long()
        self.n_stuck += stuck.long()
        lost = lost | stuck
        self.phase = torch.where(lost, torch.zeros_like(phase), torch.where(nxt, phase + 1, phase))
        self.top = torch.max(self.top, self.phase)
        self.timer = torch.where(nxt | lost, torch.zeros_like(timer), timer)
        self.empty = torch.where(lost, torch.zeros_like(self.empty), self.empty)
        return a


def end_kinds(env, info, idx):
    """how the episodes idx ended: in the bin; dropped once lifted; never lifted (it went off the belt); timed out
    holding it, or empty-handed"""
    out = []
    for i in idx.tolist():
        if bool(info["success"][i]):
            out.append("in the bin")
        elif bool(env.lifted_ever[i]):
            out.append("dropped once lifted" if bool(info["fail"][i]) else "timed out lifted")
        else:
            ph = getattr(env, "phaser", None)
            why = ""
            if ph is not None:      # (how far the controller got: over it, down to it, closed on it, lifting it)
                top, nl, ns, nf = int(ph.top[i]), int(ph.n_lost[i]), int(ph.n_stuck[i]), int(ph.n_false[i])
                why = (" (never over it)" if top == 0 else " (stuck going down)" if ns and top <= 1 else
                       " (closed, let go of it still held)" if nl and nf else " (closed, slipped out lifting)" if nl else
                       " (never closed on it)" if top <= 1 else " (closed, never lifted)")
            out.append(("never lifted, off the belt" if bool(info["fail"][i]) else "timed out, never lifted") + why)
    return out


def imitate(env, algo, log, steps=700, epochs=3000, rounds=3):
    """the policy learns to act as the scripted controller does. First the controller drives the cells (with a little
    noise) while (what the policy senses, what the controller does) pairs are kept, and the policy's network is fitted
    to them; then, for a few rounds (DAgger), the policy itself drives and the controller says what it would do in the
    places the policy gets to, so that it learns to get back on track from its own mistakes"""
    import collections
    import time
    torch = env.t
    t0 = time.time()
    prog = getattr(env, "progress", None) or (lambda *a: None)
    watch = getattr(env, "watch", None) or (lambda *a: None)     # (the block's telemetry: the 3D view and the curve go on)
    actor = algo.ac.actor
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    O, A = [], []

    def collect(r_, drive_policy):
        env.reset_all()
        env.perceive()
        ok = tot = 0
        why = collections.Counter()
        per = collections.defaultdict(lambda: [0, 0])          # (object: in the bin, episodes)
        for k in range(steps):
            a = env.demo_a                # (the controller, following the task's phase, says what it would do here)
            o, _ = env.obs()
            if k % 2 == 0:            # (kept in the computer's memory, not the GPU's)
                O.append(o.half().cpu())
                A.append(a.half().cpu())
            if drive_policy:
                with torch.no_grad():
                    u = actor(algo.on(o))
                u = u + 0.1 * torch.randn_like(u)
            else:
                u = a + 0.15 * torch.randn_like(a)
            r, done, info = env.step(u.clamp(-1, 1))
            watch(done, info, "the scripted controller drives" if not drive_policy else "round %d of %d: the policy drives, the controller corrects" % (r_, rounds))
            if bool(done.any()):
                idx = done.nonzero().flatten()
                ok += int(info["success"][idx].sum())
                tot += len(idx)
                why.update(end_kinds(env, info, idx))
                for o_, s_ in zip(env.obj[idx].tolist(), info["success"][idx].tolist()):
                    per[env.info[o_]["label"]][0] += int(s_)
                    per[env.info[o_]["label"]][1] += 1
                env.reset(idx)
                env.sim.refresh()
            if k % 20 == 0:
                prog(0, "Learning from demonstrations: round %d of %d, step %d of %d" % (r_ + 1, rounds + 1, k, steps))
        log("  how they ended: " + ", ".join("%s %.0f%%" % (w, 100.0 * c / max(1, tot)) for w, c in why.most_common()))
        if not drive_policy:
            log("  in the bin by object: " + ", ".join("%s %.0f%%" % (k_, 100.0 * v[0] / v[1]) for k_, v in sorted(per.items(), key=lambda x: x[1][0] / x[1][1])))
        return ok, tot

    def fit(n_epochs):
        Oc, Ac = torch.cat(O), torch.cat(A)
        N = len(Oc)
        loss = torch.zeros(())
        for ep in range(n_epochs):
            j = torch.randint(N, (4096,))
            loss = ((actor(algo.on(Oc[j].to(env.dev).float())) - Ac[j].to(env.dev).float()) ** 2).mean()
            if ep % 200 == 0:
                prog(0, "Learning from demonstrations: fitting the policy (%d of %d)" % (ep, n_epochs))
                watch(None, None, "fitting the policy to the demonstrations")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return float(loss.item()), N

    ok, tot = collect(0, False)
    log("Demonstrations: %d episodes, %.0f%% succeeded with the scripted controller." % (tot, 100.0 * ok / max(1, tot)))
    Oc = torch.cat(O)
    for k in range(0, len(Oc), 65536):
        algo.on.update(Oc[k:k + 65536].to(env.dev).float())
    del Oc
    err, N = fit(epochs)
    log("The policy imitates it: error %.3f on %d examples (%.0f s)." % (err, N, time.time() - t0))
    for r_ in range(rounds):
        ok, tot = collect(r_ + 1, True)
        err, N = fit(epochs // 2 + 500)
        log("Round %d (the policy drives, the controller corrects): %.0f%% of %d episodes succeeded; error %.3f on %d examples (%.0f s)." % (
            r_ + 1, 100.0 * ok / max(1, tot), tot, err, N, time.time() - t0))
    with torch.no_grad():
        algo.ac.log_std.fill_(math.log(0.08))
    # the demonstrations stay with PPO: a term that keeps the policy near them, fading to half (PPO improves on them
    # where the rewards say so, it does not wander off them)
    keep = min(len(O), 600)
    algo.bc = (torch.cat(O[-keep:]), torch.cat(A[-keep:]))
    algo.bc_coef = 1.0
    # (small, capped steps from here, and a smaller move per batch: at 1e-4 to 3e-4 PPO undid in an hour most of
    # what the policy had imitated, 60% down to 15%)
    gentle(algo)
    env.reset_all()
    env.perceive()


def gentle(algo):
    """PPO on a policy that already does the task: small, capped steps, a smaller move per batch, little exploration,
    and the input scaling it learned with kept (at 1e-4 to 3e-4, its input scaling following PPO's own episodes, PPO
    undid what the policy had imitated within a few updates: 72% down to 0%)"""
    with algo.t.no_grad():
        algo.ac.log_std.clamp_(max=math.log(0.08))
    algo.lr, algo.lr_max = 1e-5, 3e-5
    algo.kl_want = 0.005
    algo.on_frozen = True
    for g in algo.opt.param_groups:
        g["lr"] = algo.lr


def policy_rate(env, algo, steps):
    """the share of episodes the policy, as it acts (with its small exploration), ends with the object in the bin"""
    torch = env.t
    watch = getattr(env, "watch", None) or (lambda *a: None)     # (the block's telemetry goes on meanwhile)
    env.reset_all()
    env.perceive()
    ok = tot = 0
    for k in range(steps):
        o, p = env.obs()
        a = algo.act(o, p)
        r, done, info = env.step(a)
        watch(done, info, "checking the policy")
        if bool(done.any()):
            idx = done.nonzero().flatten()
            ok += int(info["success"][idx].sum())
            tot += len(idx)
            env.reset(idx)
            env.sim.refresh()
    return 100.0 * ok / max(1, tot), tot


def install_imitation(env):
    """(the place stage) before PPO's first update: if the policy rarely puts things in the bin, it learns from the
    scripted controller first; its critic then learns for a while before the policy moves again"""
    import sys
    pp = sys.modules.get("ppo_part")
    if pp is None or getattr(pp.PPO, "_imitation", False):
        return
    orig = pp.PPO.update
    state = {"done": False, "critic": 0}

    def update(self, priv_last, critic_only=False):
        if not state["done"]:
            state["done"] = True
            rate = 0.0
            if getattr(env, "policy_stage", None) == env.stage:      # (only a policy of this stage can already do it)
                rate, tot = policy_rate(env, self, env.max_steps + 10)
                env.log("The policy as it is succeeds in %.0f%% of %d episodes." % (rate, tot))
            if rate < 50:
                imitate(env, self, env.log, steps=500, rounds=4)
                cb = getattr(env, "after_imitation", None)
                if cb is not None:
                    cb(self)
                env.log("Now PPO, from what it imitated (its critic first learns what the states are worth).")
                state["critic"] = 20
            elif rate >= 50:
                gentle(self)
                cb = getattr(env, "after_imitation", None)
                if cb is not None:
                    cb(self)
                env.log("Now PPO from it, in small steps (its critic first learns what the states are worth).")
                state["critic"] = 20
        if state["critic"] > 0:
            state["critic"] -= 1
            critic_only = True
        return orig(self, priv_last, critic_only)
    pp.PPO.update = update
    pp.PPO._imitation = True
'''
_SOURCES['viz'] = r'''# ── what the project's 3D view draws: the xArm carrying the hand, the objects on the belt, the cell around them ─────────
# The 3D view poses robots (esasim.robot/1 files in the project's assets) from live joint angles. Two robots:
#   xarm_hand: the UFACTORY xArm 6 (its own meshes) with the five-fingered hand screwed onto its flange, so the hand
#              is always where the arm puts it; the arm's six angles and the fingers' are the simulated ones
#   belt_objects: every object of the library, each on a free mount (x, y, z, then turns about z, y, x); the one on the
#              belt is posed from the simulation, the others wait out of sight under the floor
# and the cell (belt, rails, bin, pedestal, camera on its pole) as objects of the scene channel.
import gzip
import json
import math
import os
import time

import numpy as np

import scene as S

ARM = "ur_intelliman"
OBJS = "belt_objects"
PARK_MM = -3000.0                 # where the objects not in play wait (under the floor)
XARM6, XARM6_LIM = S.XARM6, S.XARM6_LIM     # (the arm's kinematics, as the simulation has them)
MESH_URL = S.UR_MESH_URL
R_FH, P_FH = S.R_FH, S.P_FH       # the hand in the flange's frame (as the simulation has it)


# ── small maths ───────────────────────────────────────────────────────────────────────────────────────────────────
def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rpy_of(R):
    """roll, pitch, yaw with R = Rz(yaw) Ry(pitch) Rx(roll)"""
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-6:
        return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])
    return math.atan2(-R[1, 2], R[1, 1]), p, 0.0


def _near(a, ref):
    """angle a moved by whole turns to be as close as can be to ref"""
    return a + 2 * math.pi * round((ref - a) / (2 * math.pi))


def rpy_near(R, prev):
    """roll, pitch, yaw of R (R = Rz(yaw) Ry(pitch) Rx(roll)) chosen to follow on from prev, the angles sent before: the
    3D view eases between the angles it is sent, so a yaw that wraps from +180 to -180 degrees, or one of the two ways of
    writing the same turn swapped for the other, would make the object whirl round in the view though it lies still"""
    if prev is None:
        return rpy_of(R)
    pr, pp, py = prev
    s = max(-1.0, min(1.0, -R[2, 0]))
    p = math.asin(s)
    if math.cos(p) > 2e-3:
        r, y = math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])
        cands = [(r, p, y), (r + math.pi, math.pi - p, y + math.pi)]
    else:                       # (standing on end: only yaw minus roll is fixed, so the yaw is kept where it was)
        p = math.copysign(math.pi / 2, s)
        y = py
        c, sn = math.cos(y), math.sin(y)
        Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        cp, sp = math.cos(p), math.sin(p)
        Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        M = Ry.T @ Rz.T @ R
        cands = [(math.atan2(M[2, 1], M[2, 2]), p, y)]
    best, bd = None, 1e9
    for r, p, y in cands:
        c = (_near(r, pr), _near(p, pp), _near(y, py))
        d = abs(c[0] - pr) + abs(c[1] - pp) + abs(c[2] - py)
        if d < bd:
            best, bd = c, d
    return best


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ── meshes ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _sphere(n=10, m=16):
    v, f = [], []
    for i in range(n + 1):
        th = math.pi * i / n
        for j in range(m):
            ph = 2 * math.pi * j / m
            v.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
    for i in range(n):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            c, d = a + m, b + m
            f += [(a, c, b), (b, c, d)]
    return np.array(v), np.array(f)


def _capsule(r, h, n=8, m=18):
    v, f = [], []
    rings = []                                  # top cap, then bottom cap: a sphere split at its equator, pulled apart
    for i in range(n + 1):
        th = (math.pi / 2) * i / n
        rings.append((r * math.sin(th), h + r * math.cos(th)))
    for i in range(n, -1, -1):
        th = (math.pi / 2) * i / n
        rings.append((r * math.sin(th), -h - r * math.cos(th)))
    for rr, z in rings:
        for j in range(m):
            ph = 2 * math.pi * j / m
            v.append((rr * math.cos(ph), rr * math.sin(ph), z))
    for i in range(len(rings) - 1):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            c, d = a + m, b + m
            f += [(a, c, b), (b, c, d)]
    return np.array(v), np.array(f)


def _cylinder(r, h, m=20):
    v = [(0.0, 0.0, h), (0.0, 0.0, -h)]
    for j in range(m):
        ph = 2 * math.pi * j / m
        v += [(r * math.cos(ph), r * math.sin(ph), h), (r * math.cos(ph), r * math.sin(ph), -h)]
    f = []
    for j in range(m):
        a, b = 2 + 2 * j, 2 + 2 * ((j + 1) % m)
        f += [(0, a, b), (1, b + 1, a + 1), (a, a + 1, b), (b, a + 1, b + 1)]
    return np.array(v), np.array(f)


def _box(sx, sy, sz):
    v = np.array([(x, y, z) for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v, np.array(f)


def prim(t, size):
    """vertices (m) and faces of a MuJoCo primitive in its own frame"""
    if t == "box":
        return _box(*size[:3])
    if t == "sphere":
        v, f = _sphere()
        return v * size[0], f
    if t == "ellipsoid":
        v, f = _sphere()
        return v * np.array(size[:3]), f
    if t == "cylinder":
        return _cylinder(size[0], size[1])
    if t == "capsule":
        return _capsule(size[0], size[1])
    return np.zeros((0, 3)), np.zeros((0, 3), int)


class Mesh:
    def __init__(self):
        self.v, self.f, self.n = [], [], 0

    def add(self, v, f, R=None, p=None):
        v = np.asarray(v, float)
        if R is not None:
            v = v @ np.asarray(R).T
        if p is not None:
            v = v + np.asarray(p)
        self.v.append(v)
        self.f.append(np.asarray(f, int) + self.n)
        self.n += len(v)

    def link(self, color, scale_to=10000.0):
        """the link in the file's units (0.1 mm as integers, the file's scale 0.1 making them mm)"""
        if not self.v:
            return {}
        v = np.concatenate(self.v) * scale_to
        f = np.concatenate(self.f)
        return {"v": [int(round(x)) for x in v.reshape(-1)], "f": [int(x) for x in f.reshape(-1)], "color": color}


def hexcol(rgba):
    r, g, b = [max(0, min(255, int(round(255 * float(c))))) for c in rgba[:3]]
    return (r << 16) | (g << 8) | b


# ── the xArm and the hand ─────────────────────────────────────────────────────────────────────────────────────────
def read_stl(data):
    if data[:5].lower() == b"solid" and b"facet" in data[:400]:
        nums = [float(x) for line in data.decode("ascii", "replace").splitlines() if line.strip().startswith("vertex") for x in line.split()[1:4]]
        return np.array(nums, np.float32).reshape(-1, 3, 3)
    n = int(np.frombuffer(data[80:84], "<u4")[0])
    rec = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].copy()


def decimate(tris, cell):
    v = tris.reshape(-1, 3).astype(np.float64)
    keys = np.floor(v / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(uniq), 3)); np.add.at(sums, inv, v)
    verts = sums / np.bincount(inv, minlength=len(uniq))[:, None]
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if len(f):
        _, idx = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
        f = f[np.sort(idx)]
    used = np.unique(f)
    remap = -np.ones(len(verts), np.int64); remap[used] = np.arange(len(used))
    return verts[used], remap[f]


# ── the arm's look: the e-Series UR shapes of the project's eSeries_UR3e.3mf (as the depalletizing project draws its UR),
# stretched to a UR5e: its joints exactly where the simulated UR5e's are ─────────────────────────────────────────────
# The file's arm stands straight up (its "up" is its y): the upright pose is the UR5e's (0, -90, 0, -90, 0, 0) degrees
# turned half round about the vertical. Heights: the housings round the joints keep their shape (girth x1.04), the tubes
# are stretched (UR3e 151.85 / 395.4 / 608.6 / 693.95 mm to the UR5e's 162.5 / 587.5 / 979.7 / 1079.4); sideways the
# wrist's offsets go from the UR3e's 131.05 and 223.15 mm to the UR5e's 133.3 and 232.9
UR_GIRTH = 1.04
UR_Z_IN = [0.0, 103.85, 199.85, 347.4, 443.4, 560.6, 608.6, 693.95, 2000.0]
UR_Z_OUT = [0.0, 112.58, 212.42, 537.58, 637.42, 929.78, 979.7, 1079.4, 1079.4 + 1306.05 * 1.04]
UR_Y_IN = [-2000.0, 0.0, 131.05, 223.15, 2000.0]
UR_Y_OUT = [-2000.0 * 1.04, 0.0, 133.3, 232.9, 232.9 + 1776.85 * 1.04]
UR_3MF_LINKS = ["Base", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6"]
UR_UPRIGHT = (0.0, -1.5707963, 0.0, -1.5707963, 0.0, 0.0)
UR_3MF = None                    # (the file's path, set by the block from its inputs)
GRIP_PARTS = None                # (intelliman_gripper_parts.npz: the gripper's CAD meshes, set by the block from its inputs)
UR_PARTS = None                  # (ur5e_visual_parts.npz: Universal Robots' UR5e visual meshes, set by the block from its inputs)
# the UR5e's own materials (its ROS 2 description's): the blue joint caps, the tubes' light grey, the joints' housings
# (lighter than the description's dark grey, as the real e-Series' are), the black seals (colour, metalness, roughness)
UR_VIS_FINISH = {"URBlue": ((0.49, 0.678, 0.80), 0.0, 0.42), "LinkGrey": ((0.76, 0.775, 0.79), 0.9, 0.2),
                 "JointGrey": ((0.70, 0.71, 0.73), 0.35, 0.42), "Black": ((0.04, 0.04, 0.045), 0.0, 0.55)}


# ── the tool cable: a black M8 cable from the UR's tool connector (wrist 3) to the gripper's socket, drawn with the
# flange (the gripper is fixed on it, so the cable keeps its shape); not in the physics ─────────────────────────────
def _cable_tube(path, radius, sides=16, cap=True):
    """a tube along path (N x 3), radius per point (N) or a number: (vertices, faces), frames carried along the path"""
    P = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(radius, float), (len(P),))
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    a = np.array([1.0, 0, 0]) if abs(T[0, 0]) < 0.9 else np.array([0, 1.0, 0])
    N = np.cross(T[0], a); N /= np.linalg.norm(N)
    ring = []
    for i in range(len(P)):
        if i:
            N = N - T[i] * (N @ T[i]); N /= np.linalg.norm(N)
        B = np.cross(T[i], N)
        t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        ring.append(P[i] + r[i] * (np.cos(t)[:, None] * N + np.sin(t)[:, None] * B))
    V = np.concatenate(ring)
    F = []
    for i in range(len(P) - 1):
        for j in range(sides):
            a0, a1 = i * sides + j, i * sides + (j + 1) % sides
            b0, b1 = a0 + sides, a1 + sides
            F += [(a0, a1, b1), (a0, b1, b0)]
    F = np.array(F, np.int64)
    t0 = V[F[0]]
    if np.cross(t0[1] - t0[0], t0[2] - t0[0]) @ (t0.mean(0) - P[0]) < 0:     # (the sides facing out)
        F = F[:, [0, 2, 1]]
    if cap:
        C = []
        for end, sgn in ((0, -1.0), (len(P) - 1, 1.0)):
            c = len(V); V = np.vstack([V, P[end]])
            for j in range(sides):
                p, q = end * sides + j, end * sides + (j + 1) % sides
                tri = (c, p, q)
                n = np.cross(V[p] - V[c], V[q] - V[c])
                C.append(tri if n @ (sgn * T[end]) > 0 else (c, q, p))   # (the ends facing out along the path)
        F = np.vstack([F, np.array(C, np.int64)])
    return V, F


def _cable_bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _cable_seg(a, b, r0, r1=None, n=2):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return _cable_tube(a + np.linspace(0, 1, n)[:, None] * (b - a), np.linspace(r0, r0 if r1 is None else r1, n), sides=20)


# the tool cable (in the flange's frame, m): UR's 8-pin M8 tool connector (on wrist 3, pointing out along -y, its
# centre 31.6 mm behind the flange's face) to the gripper's M8 socket (its plug's back end at x = -9.5 mm, pointing -x)
CABLE_UR = np.array([0.0, -0.0400, -0.0316])     # the UR connector's base
CABLE_GRIP = np.array([0.0256, -0.0520, 0.0154])   # the end of the gripper's M8 socket (its round boss, pointing +x)
CABLE_R = 0.0026                                   # a 5.2 mm PUR cable


def tool_cable_parts():
    """[(vertices, faces, part)] of the tool cable: 'nut' (the M8 plug's coupling nut), 'plug' (its body and strain
    reliefs, black), 'cable' (black PUR)"""
    out = []
    o = CABLE_UR.copy()
    out.append(_cable_seg(o, o + (0, -0.013, 0), 0.0058) + ("nut",))          # (the knurled coupling nut, on the UR's pins)
    out.append(_cable_seg(o + (0, -0.013, 0), o + (0, -0.031, 0), 0.0050) + ("plug",))
    out.append(_cable_seg(o + (0, -0.031, 0), o + (0, -0.039, 0), 0.0045, 0.0031) + ("plug",))   # (its strain relief)
    s = o + (0, -0.039, 0)
    # the gripper's end: an M8 plug screwed onto the socket's round boss (its nut over the boss's thread), its body and
    # strain relief on along +x, the cable out of it
    g = CABLE_GRIP
    out.append(_cable_seg(g + (-0.004, 0, 0), g + (0.008, 0, 0), 0.0058) + ("nut",))
    out.append(_cable_seg(g + (0.008, 0, 0), g + (0.026, 0, 0), 0.0050) + ("plug",))
    out.append(_cable_seg(g + (0.026, 0, 0), g + (0.034, 0, 0), 0.0045, 0.0031) + ("plug",))
    e = g + (0.034, 0, 0)
    # the cable: out of the UR plug (along -y), down and round the gripper's side, into the gripper plug's tail (along -x)
    path = _cable_bezier(s, s + (0, -0.03, 0.0), e + (0.035, -0.01, -0.01), e, 56)
    out.append(_cable_tube(path, CABLE_R, sides=14) + ("cable",))
    return out


def ur_visual_parts():
    """Universal Robots' UR5e visual meshes (their ROS 2 description, BSD-3), already in the arm's link frames: [the
    base's parts, link1's ... link6's], each part (vertices (m), faces, material), or None without them"""
    global UR_PARTS
    if not UR_PARTS:
        return None
    if isinstance(UR_PARTS, str):
        try:
            z = np.load(UR_PARTS)
            out = [[] for _ in range(7)]
            for k in sorted(z.files):
                if k.endswith("_v"):
                    li, mat = k[:-2].split("_", 1)
                    out[int(li)].append((z[k].astype(np.float64) / 10000.0, z[k[:-2] + "_f"].astype(np.int64), mat))
            if not all(out):
                raise ValueError("a link has no parts")
            UR_PARTS = out
        except Exception:      # noqa: BLE001
            UR_PARTS = None
            return None
    return UR_PARTS


def ur_visual_links(cell_mm=0.0):
    """the UR5e's seven link meshes (m) from its visual meshes (each link's parts joined; simplified to cell_mm)"""
    parts = ur_visual_parts()
    if parts is None:
        return None
    out = []
    for plist in parts:
        vs, fs, n0 = [], [], 0
        for v, f, _ in plist:
            vs.append(v); fs.append(f + n0); n0 += len(v)
        v, f = np.concatenate(vs), np.concatenate(fs)
        if cell_mm:
            v, f = decimate(v[f] * 1000.0, cell_mm)
            v = v / 1000.0
        out.append((v, f))
    return out


def _3mf_mat(s):
    v = [float(x) for x in s.split()]
    M = np.eye(4)
    M[:3, :3] = np.array(v[:9]).reshape(3, 3).T          # (3MF: row vectors, p' = p M)
    M[:3, 3] = v[9:12]
    return M


def ur_link_frames(q):
    """the arm's link frames (4x4, in its base's frame, m) at joint angles q: [base, link1 ... link6]"""
    T, out = np.eye(4), [np.eye(4)]
    for (xyz, rpy), a in zip(S.XARM6, q):
        A = np.eye(4); A[:3, :3] = rot_rpy(*rpy); A[:3, 3] = np.array(xyz) / 1000.0
        Z = np.eye(4); Z[:3, :3] = rz(a)
        T = T @ A @ Z
        out.append(T.copy())
    return out


def ur_upright_to_base(P):
    """points of the file's upright arm (mm, its up the z here: x, -z, y of the file) -> the UR5e's base frame (m),
    at the upright pose"""
    X, Y, Z = P[:, 0] * UR_GIRTH, np.interp(P[:, 1], UR_Y_IN, UR_Y_OUT), np.interp(P[:, 2], UR_Z_IN, UR_Z_OUT)
    return np.stack([-X, -Y, Z], -1) / 1000.0                # (half a turn about the vertical)


# the finishes of the depalletizing project's UR (colour, metalness, roughness): its blue joint caps, its brushed tubes
UR_FINISH = {"ur_blue": ((0.42, 0.62, 0.86), 0.0, 0.38), "ur_alu": ((0.78, 0.79, 0.81), 0.9, 0.3), "ur_dark": ((0.20, 0.21, 0.23), 0.3, 0.45)}
# the gripper's finishes, as the Ad4pto 1.0 prototype (CurlRobotics / IntelliMan): body, palm and phalanges printed in
# white SLS nylon (matte), the finger bases carry the black Dynamixel XC330-T288-T servos, the fingertips the black
# multi-modal sensor housings, the compliant links dark grey knurled rubber belts
GRIP_FINISH = {"gripper_body": ((0.82, 0.815, 0.795), 0.0, 0.55), "finger_base": ((0.10, 0.10, 0.11), 0.0, 0.5),
               "finger_phalanx": ((0.84, 0.835, 0.815), 0.0, 0.52), "belt": ((0.13, 0.13, 0.14), 0.0, 0.85)}
GRIP_TIP_COL = {"f1": (0.09, 0.09, 0.10), "f2": (0.09, 0.09, 0.10), "f3": (0.09, 0.09, 0.10), "f4": (0.09, 0.09, 0.10)}


def ur_links_from_3mf(path, cell_mm=2.2, min_tris=400, parts=False):
    """the arm's seven link meshes (m), each in its own link's frame: [(vertices, faces)] for the base, link1 ... link6;
    with parts, each link as its parts with their finishes (the 3D view's {v, f, color, roughness, metalness})"""
    import re
    import zipfile
    z = zipfile.ZipFile(path)
    s = z.read([n for n in z.namelist() if n.lower().endswith(".model")][0]).decode("utf-8", "replace")
    objs = {}
    for oid, attrs, body in re.findall(r'<object id="(\d+)"([^>]*)>(.*?)</object>', s, re.S):
        nm = re.search(r'name="([^"]*)"', attrs)
        nm = nm.group(1) if nm else ""
        if "<mesh>" in body:
            V = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', body), float)
            Tr = np.array(re.findall(r'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"', body), np.int64)
            objs[oid] = ("mesh", nm, V, Tr)
        else:
            comps = [(c, _3mf_mat(t) if t else np.eye(4)) for c, t in re.findall(r'<component objectid="(\d+)"(?: transform="([^"]*)")?', body)]
            objs[oid] = ("comp", nm, comps)
    frames = ur_link_frames(UR_UPRIGHT)
    out = [None] * 7
    for oid, o in objs.items():
        if o[0] != "comp":
            continue
        k = next((i for i, L in enumerate(UR_3MF_LINKS) if o[1].startswith("Copy of %s_" % L)), None)
        if k is None:
            continue
        M = np.eye(4)
        for o2 in objs.values():
            if o2[0] == "comp":
                for c, Mc in o2[2]:
                    if c == oid:
                        M = Mc
        Ps, Is, n0 = [], [], 0
        for c, Mc in o[2]:
            if objs.get(c, ("",))[0] != "mesh":
                continue
            V, Tr = objs[c][2], objs[c][3]
            if len(Tr) < min_tris:
                continue
            A = M @ Mc
            P = V @ A[:3, :3].T + A[:3, 3]
            if k == 0 and np.abs(P[:, 2]).max() > 130:       # (the base's cable and its plug)
                continue
            Ps.append(np.stack([P[:, 0], -P[:, 2], P[:, 1]], -1))
            Is.append(Tr + n0)
            n0 += len(P)
        if not Ps:
            continue
        Pu = ur_upright_to_base(np.concatenate(Ps))
        I = np.concatenate(Is)
        Fi = np.linalg.inv(frames[k])
        P = Pu @ Fi[:3, :3].T + Fi[:3, 3]
        if parts:
            # (as the depalletizing project paints its UR: the tubes' housings round the joints blue, the tubes brushed
            # aluminium; the shoulder and the wrists blue; the base and the flange dark)
            zj = {2: [0.1625, 0.5875], 3: [0.5875, 0.9797]}.get(k)
            if zj:
                near = np.min(np.abs(Pu[:, 2:3] - np.array(zj)[None]), 1) < 0.055
                blue = near[I].all(1)
                groups = [("ur_blue", I[blue]), ("ur_alu", I[~blue])]
            else:
                groups = [("ur_dark" if k in (0, 6) else "ur_blue", I)]
            plist = []
            for fin, Ig in groups:
                if len(Ig) == 0:
                    continue
                v, f = decimate(P[Ig] * 1000.0, cell_mm)
                col, metal, rough = UR_FINISH[fin]
                plist.append({"v": v / 1000.0, "f": f, "color": hexcol(col), "roughness": rough, "metalness": metal, "clearcoat": 0.0})
            out[k] = plist
        else:
            v, f = decimate(P[I] * 1000.0, cell_mm)
            out[k] = (v / 1000.0, f)
    if any(x is None for x in out):
        raise ValueError("the file has no link %s" % UR_3MF_LINKS[[x is None for x in out].index(True)])
    return out


def ur_gripper_rig(mjm, log):
    """the robot's look for the 3D view, as arm_model takes a rig: {0..6: the arm's links (the e-Series UR's shapes,
    with the depalletizing UR's finishes), body name: the gripper's parts (its CAD meshes, with finishes)}"""
    import mujoco
    rig = {}
    vis = ur_visual_parts()
    if vis is not None:
        for k, plist in enumerate(vis):
            rig[k] = []
            for v, f, mat in plist:
                col, metal, rough = UR_VIS_FINISH.get(mat, UR_VIS_FINISH["Black"])
                rig[k].append({"v": v, "f": f, "color": hexcol(col), "roughness": rough, "metalness": metal, "clearcoat": {"URBlue": 0.25, "LinkGrey": 0.35}.get(mat, 0.0)})
        log("The arm: Universal Robots' own UR5e visual meshes (%s), with its materials." % os.path.basename(str(UR_PARTS and "ur5e_visual_parts.npz")))
        cable_fin = {"cable": ((0.03, 0.03, 0.035), 0.0, 0.62), "plug": ((0.06, 0.06, 0.065), 0.0, 0.5), "nut": ((0.55, 0.56, 0.58), 0.85, 0.35)}
        for v, f, part in tool_cable_parts():
            col, metal, rough = cable_fin[part]
            rig[6].append({"v": v, "f": f, "color": hexcol(col), "roughness": rough, "metalness": metal, "clearcoat": 0.0})
        log("The tool cable: a black M8 cable from the UR's tool connector to the gripper's socket.")
    elif UR_3MF:
        try:
            for k, plist in enumerate(ur_links_from_3mf(UR_3MF, cell_mm=0.4, parts=True)):
                rig[k] = plist
            log("The arm: the e-Series UR's shapes (%s), stretched to the UR5e, with the depalletizing UR's finishes." % os.path.basename(UR_3MF))
        except Exception as e:      # noqa: BLE001
            log("The arm's 3MF could not be read (%s): it is drawn from Universal Robots' UR5e meshes." % e)
            rig = {}
    n_grip = 0
    for b in range(mjm.nbody):
        bn = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if not (bn == "gripper_base" or bn[:2] in GRIP_TIP_COL and "_" in bn):
            continue
        gp = _grip_part(bn)
        if gp is None:
            continue
        kind = bn.split("_", 1)[1] if bn != "gripper_base" else "body"
        if kind == "tip":
            col, metal, rough = GRIP_TIP_COL[bn[:2]], 0.0, 0.5
        else:
            col, metal, rough = GRIP_FINISH[{"body": "gripper_body", "base": "finger_base", "phalanx": "finger_phalanx"}.get(kind, "belt")]
        rig[bn] = [{"v": gp[0], "f": gp[1], "color": hexcol(col), "roughness": rough, "metalness": metal,
                    "clearcoat": 0.15 if kind in ("body", "phalanx") else 0.0}]
        n_grip += 1
    if n_grip:
        log("The gripper: its CAD meshes (%d bodies) with their finishes." % n_grip)
    else:
        log("The gripper's CAD meshes (intelliman_gripper_parts.npz) are not wired in: it is drawn from its simulation's shapes.")
    return rig


def _grip_part(body_name):
    """(vertices (m), faces, colour) of a gripper body from its CAD meshes, or None without them"""
    global GRIP_PARTS
    if not GRIP_PARTS:
        return None
    if isinstance(GRIP_PARTS, str):
        try:
            z = np.load(GRIP_PARTS)
            GRIP_PARTS = {k[:-2]: (z[k].astype(np.float64) / 10000.0, z[k[:-2] + "_f"].astype(np.int64)) for k in z.files if k.endswith("_v")}
        except Exception:      # noqa: BLE001
            GRIP_PARTS = None
            return None
    b = body_name
    key = "gripper_body" if b == "gripper_base" else ("finger_" + b.split("_", 1)[1] if b.split("_", 1)[1] in ("base", "phalanx", "tip") else b.split("_", 1)[1])
    if key not in GRIP_PARTS:
        return None
    tips = {"f1": 0xe8e8e8, "f2": 0x2f5fd0, "f3": 0xd8402f, "f4": 0x3fae4a}
    col = {"gripper_body": 0x9aa0a8, "finger_base": 0x3a3d43, "finger_phalanx": 0xc4c7cc, "finger_tip": tips.get(b[:2], 0xd0d0d0)}.get(key, 0x141414)
    v, f = GRIP_PARTS[key]
    return v, f, col


def ur_link_tris(cache, name):
    """one UR5e link's triangles (m) in its own frame: Universal Robots' mesh (ROS 2 description, BSD-3), downloaded
    once into cache, placed as their description places it"""
    import urllib.request
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, "ur5e_" + name + ".stl")
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        with urllib.request.urlopen(MESH_URL % name, timeout=60) as r:
            data = r.read()
        with open(path + ".part", "wb") as fh:
            fh.write(data)
        os.replace(path + ".part", path)
    t = read_stl(open(path, "rb").read()).astype(np.float64)
    o = S.UR_MESH_OFF[name]
    return t @ rot_rpy(*o[3:]).T + np.array(o[:3])


def xarm_links(cache, log):
    """the arm's seven link meshes (m): its base, then the links its six joints move. From the project's
    eSeries_UR3e.3mf when it is wired in (the depalletizing project's UR, stretched to the UR5e), else Universal
    Robots' UR5e meshes; None when they cannot be had"""
    vis = ur_visual_links(2.0)
    if vis is not None:
        return vis
    if UR_3MF:
        try:
            return ur_links_from_3mf(UR_3MF)
        except Exception as e:      # noqa: BLE001
            log("The arm's 3MF could not be read (%s): Universal Robots' UR5e meshes are used." % e)
    out = []
    try:
        for name in S.UR_LINKS:
            v, f = decimate(ur_link_tris(cache, name) * 1000.0, 3.0)
            out.append((v / 1000.0, f))
        return out
    except Exception as e:      # noqa: BLE001
        log("The UR5e's meshes could not be downloaded (%s): it is drawn with simple shapes." % e)
        return None


def camera_arm_meshes(cache, log, rig_file=None):
    """the arm's link meshes for the simulation's camera (simplified to 1 cm: its pictures are 96 x 72), or None: from
    the project's rigged model when it is wired in (rig_file), else the xArm's own"""
    # (the arm's own shapes, as the 3D view draws it; rig_file, a rigged model of another arm, is not used)
    vis = ur_visual_links(10.0)
    if vis is not None:
        return {("link_base" if k == 0 else "link%d" % k): (np.round(v * 1000) / 1000.0, f) for k, (v, f) in enumerate(vis)}
    if UR_3MF:
        try:
            return {("link_base" if k == 0 else "link%d" % k): (np.round(v * 1000) / 1000.0, f) for k, (v, f) in enumerate(ur_links_from_3mf(UR_3MF, cell_mm=10.0))}
        except Exception as e:      # noqa: BLE001
            log("The arm's 3MF could not be read for the camera (%s): it sees the UR5e's meshes." % e)
    out = {}
    try:
        for k, name in enumerate(S.UR_LINKS):
            v, f = decimate(ur_link_tris(cache, name) * 1000.0, 10.0)
            out["link_base" if k == 0 else "link%d" % k] = (np.round(v) / 1000.0, f)
        return out
    except Exception as e:      # noqa: BLE001
        log("The UR5e's meshes could not be had (%s): the camera sees the arm as its contact capsules." % e)
        return None


def simple_xarm_links():
    """the xArm 6 drawn from its kinematics: a rounded link from each joint to the next"""
    out = []
    R = [0.075, 0.06, 0.055, 0.05, 0.045, 0.04, 0.035]
    for i in range(7):
        m = Mesh()
        if i == 0:
            v, f = _cylinder(0.08, 0.1)
            m.add(v, f, p=(0, 0, 0.1))
        else:
            v, f = _cylinder(R[i] * 1.1, R[i] * 1.2)
            m.add(v, f)
            if i < 6:
                nx = np.array(XARM6[i][0]) / 1000.0
                pts = [np.zeros(3), np.array([nx[0], 0, 0]), nx] if nx[0] and nx[1] else [np.zeros(3), nx]
                for a, b in zip(pts[:-1], pts[1:]):
                    d = b - a
                    L = np.linalg.norm(d)
                    if L < 1e-4:
                        continue
                    v, f = _capsule(R[i], L / 2)
                    z = d / L
                    x = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
                    x = x / np.linalg.norm(x)
                    m.add(v, f, R=np.stack([x, np.cross(z, x), z], 1), p=(a + b) / 2)
        out.append((np.concatenate(m.v), np.concatenate(m.f)))
    return out


# ── the project's rigged robot (a glTF file: the xArm and the left hand), for the 3D view ─────────────────────────
# Its parts hang on the rig's joints: the arm's six (ctrl_1 ... nurbsCircle2) and the hand's fifteen (L_<finger>_MCP,
# PIP, DIP; L_thumb_CMC, MCP, IP). Each part is put in the frame of the simulated link or finger it hangs on, at the
# xArm 6's own size (the file is 1.097 times too large), so the 3D view moves it with the simulated joints. Its look:
# each material's colour and finish; a textured material's triangles take their colour from the texture (in a few
# tones, so its panels and screws show), as the 3D view draws robots in plain finishes. The rig's zero is the xArm 6's
# zero turned half round about the vertical; its arm joints turn about local y, z, z, y, z, y
RIG_SCALE = 0.9113
RIG_ARM = {"ctrl_1": 1, "ctrl_2": 2, "ctrl_3": 3, "ctrl_4": 4, "nurbsCircle1": 5, "nurbsCircle2": 6}
RIG_FINGERS = {"index": "index", "middle": "middle", "ring": "ring", "pinky": "little"}
RIG_THUMB = {"CMC": "thumb_0", "MCP": "thumb_1", "IP": "thumb_2"}
# the hand's frame (the simulation's: palm centre, fingers +x, palm facing -z) in the frame of the rig's L_wrist node
# (rotation, and position in the file's metres), as the file has the hand
RIG_HAND_IN_WRIST = (((0.11256, -0.99345, 0.01974), (0.99364, 0.11254, -0.00224), (0.0, 0.01987, 0.9998)), (0.00053, 0.06842, -0.00032))


def _rg_qm(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def xarm_links_at_zero():
    """the xArm 6's link frames (4x4, in its base's frame, m) with every joint at 0"""
    T, out = np.eye(4), [np.eye(4)]
    for xyz, rpy in XARM6:
        A = np.eye(4); A[:3, :3] = rot_rpy(*rpy); A[:3, 3] = np.array(xyz) / 1000.0
        T = T @ A
        out.append(T.copy())
    return out


class RigGlb:
    def __init__(self, path):
        import struct
        d = open(path, "rb").read()
        n = struct.unpack("<I", d[12:16])[0]
        self.js = json.loads(d[20:20 + n])
        off = 20 + n
        bl = struct.unpack("<I", d[off:off + 4])[0]
        self.bin = d[off + 8:off + 8 + bl]

    def view(self, k):
        bv = self.js["bufferViews"][k]
        o = bv.get("byteOffset", 0)
        return self.bin[o:o + bv["byteLength"]]

    def acc(self, i, ncomp):
        a = self.js["accessors"][i]
        bv = self.js["bufferViews"][a["bufferView"]]
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        if a["componentType"] != 5126:
            dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
            return np.frombuffer(self.bin, dt, a["count"] * ncomp, o).astype(np.int64).reshape(-1, ncomp)
        st = bv.get("byteStride") or 4 * ncomp
        raw = np.frombuffer(self.bin, np.uint8, (a["count"] - 1) * st + 4 * ncomp, o)
        return np.lib.stride_tricks.as_strided(raw, shape=(a["count"], 4 * ncomp), strides=(st, 1)).copy().view(np.float32).reshape(-1, ncomp).astype(float)

    def world(self, zero=()):
        """each node's world transform (the file's frame, y up); the nodes named in zero without their own turn"""
        W, nodes = {}, self.js["nodes"]

        def loc(nd):
            Sc = np.diag(list(nd.get("scale", [1, 1, 1])) + [1])
            R = np.eye(4)
            if nd.get("name") not in zero:
                R[:3, :3] = _rg_qm(nd.get("rotation", [0, 0, 0, 1]))
            T = np.eye(4); T[:3, 3] = nd.get("translation", [0, 0, 0])
            return T @ R @ Sc

        def walk(i, P):
            W[i] = P @ loc(nodes[i])
            for c in nodes[i].get("children", []):
                walk(c, W[i])
        for r in self.js["scenes"][self.js.get("scene", 0)]["nodes"]:
            walk(r, np.eye(4))
        return W


def _rg_textures(g):
    """each texture's picture (h, w, 3, floats 0-1), decoded by MuJoCo (no other package needed)"""
    import mujoco
    import tempfile
    out = {}
    for ti, t in enumerate(g.js.get("textures", [])):
        im = g.js["images"][t["source"]]
        if "bufferView" not in im:
            continue
        data = g.view(im["bufferView"])
        ext = ".png" if "png" in im.get("mimeType", "png") else ".jpg"
        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "t" + ext)
            open(fn, "wb").write(data)
            try:
                m = mujoco.MjModel.from_xml_string('<mujoco><asset><texture name="t" type="2d" file="%s"/></asset></mujoco>' % fn.replace("\\", "/"))
            except Exception:      # noqa: BLE001
                continue
            h, w, nc = int(m.tex_height[0]), int(m.tex_width[0]), int(m.tex_nchannel[0])
            out[ti] = np.asarray(m.tex_data[:h * w * nc], float).reshape(h, w, nc)[..., :3] / 255.0
    return out


def _rg_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def _rg_hex(c):
    r, g, b = [int(round(255 * float(x))) for x in np.clip(c, 0, 1)[:3]]
    return (r << 16) | (g << 8) | b


def _rg_finishes(g, mi, faces, uv, tex, tones=4):
    """a primitive's triangles as finishes: [(face indices, colour, roughness, metalness, clearcoat)]"""
    mat = g.js["materials"][mi] if mi is not None else {}
    pbr = mat.get("pbrMetallicRoughness", {})
    rough = float(pbr.get("roughnessFactor", 1.0))
    metal = float(pbr.get("metallicFactor", 1.0))
    base = pbr.get("baseColorTexture")
    if base is not None and uv is not None and base["index"] in tex:
        img = tex[base["index"]]
        h, w = img.shape[:2]
        c = uv[faces].mean(1)
        col = img[np.clip((c[:, 1] % 1.0) * h, 0, h - 1).astype(int), np.clip((c[:, 0] % 1.0) * w, 0, w - 1).astype(int)]
        lum = col @ np.array([0.3, 0.59, 0.11])
        cuts = np.quantile(lum, np.linspace(0, 1, tones + 1)[1:-1]) if len(lum) > tones else []
        band = np.searchsorted(cuts, lum)
        out = []
        for b in range(tones):
            sel = np.nonzero(band == b)[0]
            if len(sel):
                out.append((sel, _rg_hex(col[sel].mean(0)), min(1.0, rough), 0.25, 0.0))
        return out
    colr = _rg_srgb(pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1])[:3])
    glossy = rough < 0.15 and metal < 0.5
    return [(np.arange(len(faces)), _rg_hex(colr), max(0.18, rough), metal, 0.6 if glossy else 0.0)]


def rig_parts(path, hand_bodies):
    """{owner: [part]} for the 3D view: owner 0 the arm's base, 1-6 its links, "hand" the palm, or a finger body's name;
    a part {"v": (n, 3) m in the owner's frame, "f", "color", "roughness", "metalness", "clearcoat"}. hand_bodies: each
    finger body's place in the hand's frame (m), as the simulation has it"""
    g = RigGlb(path)
    nodes = g.js["nodes"]
    name = {i: nd.get("name") for i, nd in enumerate(nodes)}
    W0 = g.world(zero=set(RIG_ARM))                 # the arm at the rig's zero (the xArm 6's zero, turned half round)
    Wf = g.world()                                  # the hand as the file has it (its fingers at their rest)
    G2Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    RZ = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], float)
    links = xarm_links_at_zero()
    # (the arm's base at the origin: its first joint's axis, as XARM6 was measured)
    c1 = [i for i in name if name[i] == "ctrl_1"][0]
    base_at = (RZ @ G2Z @ W0[c1][:3, 3]) * RIG_SCALE
    base_at[2] = 0.0
    # the hand's frame in the file (from the L_wrist node)
    wi = [i for i in name if name[i] == "L_wrist"][0]
    Rw = Wf[wi][:3, :3] / np.linalg.norm(Wf[wi][:3, 0]); pw = Wf[wi][:3, 3]
    R_hw, p_hw = np.asarray(RIG_HAND_IN_WRIST[0]), np.asarray(RIG_HAND_IN_WRIST[1])
    Rh, Oh = Rw @ R_hw, pw + Rw @ p_hw
    owner = {}

    def walk(i, own):
        nm = name[i] or ""
        if nm == "arm":
            own = 0
        elif nm in RIG_ARM:
            own = RIG_ARM[nm]
        elif nm in ("left_hand", "L_wrist"):
            own = "hand"
        elif nm.startswith("L_"):
            parts = nm.split("_")
            if len(parts) == 3 and parts[1] in RIG_FINGERS:
                own = "%s_%d" % (RIG_FINGERS[parts[1]], {"MCP": 1, "PIP": 2, "DIP": 3}[parts[2]])
            elif len(parts) == 3 and parts[1] == "thumb":
                own = RIG_THUMB[parts[2]]
        owner[i] = own
        for c in nodes[i].get("children", []):
            walk(c, own)
    for r in g.js["scenes"][g.js.get("scene", 0)]["nodes"]:
        walk(r, None)
    tex = _rg_textures(g)
    out = {}
    for i, nd in enumerate(nodes):
        if "mesh" not in nd or owner.get(i) is None:
            continue
        own = owner[i]
        for pr in g.js["meshes"][nd["mesh"]]["primitives"]:
            v = g.acc(pr["attributes"]["POSITION"], 3)
            f = g.acc(pr["indices"], 1).reshape(-1, 3) if "indices" in pr else np.arange(len(v)).reshape(-1, 3)
            uv = g.acc(pr["attributes"]["TEXCOORD_0"], 2) if "TEXCOORD_0" in pr["attributes"] else None
            if isinstance(own, int):                 # an arm link: the rig at its zero, z up, turned half round, to size
                T = W0[i]
                vw = (T[:3, :3] @ v.T).T + T[:3, 3]
                vw = (RZ @ G2Z @ vw.T).T * RIG_SCALE - base_at
                L = links[own]
                vl = (vw - L[:3, 3]) @ L[:3, :3]
            else:                                    # the hand: in its own frame, then in its body's
                T = Wf[i]
                vw = (T[:3, :3] @ v.T).T + T[:3, 3]
                vl = ((vw - Oh) @ Rh) * RIG_SCALE
                if own != "hand":
                    vl = vl - np.asarray(hand_bodies[own])
            for sel, col, rough, metal, coat in _rg_finishes(g, pr.get("material"), f, uv, tex):
                ff = f[sel]
                used = np.unique(ff)
                remap = -np.ones(len(v), np.int64); remap[used] = np.arange(len(used))
                out.setdefault(own, []).append({"v": vl[used], "f": remap[ff], "color": col, "roughness": rough, "metalness": metal, "clearcoat": coat})
    return out


def _weld_smooth(v, f, crease=40.0, tol=2e-5):
    """a part's corners joined where its surface runs on smoothly (the 3D view shades it smooth across them: it takes
    a vertex's normal from the faces that share it) and kept apart along its edges (faces meeting at more than crease
    degrees): corners at one place (within tol, m) share a vertex when their faces turn less than crease from the first
    face of their group"""
    v, f = np.asarray(v, float), np.asarray(f, np.int64).reshape(-1, 3)
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    _, key = np.unique(np.round(tri.reshape(-1, 3) / tol).astype(np.int64), axis=0, return_inverse=True)
    key = key.reshape(-1)
    cn = np.repeat(fn, 3, axis=0)
    cos = math.cos(math.radians(crease))
    out = np.empty(len(key), np.int64)
    order = np.argsort(key, kind="stable")
    nxt = 0
    for grp in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        reps = []
        for c in grp:
            for rn, idx in reps:
                if cn[c] @ rn > cos:
                    out[c] = idx
                    break
            else:
                reps.append((cn[c], nxt))
                out[c] = nxt
                nxt += 1
    pos = np.zeros((nxt, 3))
    pos[out] = tri.reshape(-1, 3)
    return pos, out.reshape(-1, 3)


def _rig_link(parts):
    """a link drawn from the rigged model's parts, each with its own finish (in the file's units: 0.1 mm), shaded
    smooth (see _weld_smooth)"""
    out = []
    for p in parts:
        v, f = _weld_smooth(p["v"], p["f"])
        out.append({"v": [int(round(x)) for x in (v * 10000.0).reshape(-1)], "f": [int(x) for x in f.reshape(-1)],
                    "color": int(p["color"]), "roughness": round(float(p["roughness"]), 3), "metalness": round(float(p["metalness"]), 3),
                    "clearcoat": round(float(p["clearcoat"]), 3)})
    return {"parts": out}


def arm_model(mjm, links, rig=None):
    """xarm_hand.robot.json: the xArm's 6 joints, then the hand fixed on the flange, then the hand's 15 finger joints
    (taken from the simulated model: every finger body with its hinge). Drawn from the rigged model's parts (rig, from
    rig_parts) when there is one, else from the xArm's meshes and the hand's capsules"""
    import mujoco
    rig = rig or {}
    joints, out_links = [], []
    lk = [Mesh() for _ in range(7)]
    for i, (v, f) in enumerate(links):
        lk[i].add(v, f)
    white, dark = 0xf0f1f3, 0x2a2d33
    out_links.append(_rig_link(rig[0]) if rig.get(0) else lk[0].link(dark))
    for i, ((xyz, rpy), lim) in enumerate(zip(XARM6, XARM6_LIM)):
        joints.append({"name": "j%d" % (i + 1), "type": "revolute", "xyz": list(xyz), "rpy": list(rpy), "axis": [0, 0, 1],
                       "limits": list(lim)})
        out_links.append(_rig_link(rig[i + 1]) if rig.get(i + 1) else lk[i + 1].link(white if i < 5 else dark))
    # the hand: fixed on the flange
    hb = mjm.body("hand").id
    hand = Mesh()
    for g in range(mjm.ngeom):
        if mjm.geom_bodyid[g] == hb and mjm.geom_rgba[g][3] > 0.02:
            v, f = prim({6: "box", 5: "cylinder", 3: "capsule", 2: "sphere", 4: "ellipsoid"}.get(int(mjm.geom_type[g]), ""), list(mjm.geom_size[g]))
            hand.add(v, f, quat_R(mjm.geom_quat[g]), mjm.geom_pos[g])
    r, p, y = rpy_of(R_FH)
    joints.append({"name": "hand", "type": "fixed", "parent": "j6", "xyz": [float(x) * 1000 for x in P_FH], "rpy": [r, p, y], "axis": [0, 0, 1]})
    out_links.append(_rig_link(rig["hand"]) if rig.get("hand") else hand.link(0xd1d5db))
    finger_joints = []
    names = {}
    for b in range(mjm.nbody):
        par = mjm.body_parentid[b]
        if b == hb or not _under(mjm, b, hb):
            continue
        bn = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b)
        pname = "hand" if par == hb else names[par]
        r, p, y = rpy_of(quat_R(mjm.body_quat[b]))
        if mjm.body_jntnum[b] == 0:          # (a body fixed on its parent: the gripper's chassis)
            jn, jt, ax = bn, "fixed", [0.0, 0.0, 1.0]
        else:
            j = mjm.body_jntadr[b]
            jn, jt, ax = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, j), "revolute", [float(x) for x in mjm.jnt_axis[j]]
            finger_joints.append(int(mjm.jnt_qposadr[j]))
        joints.append({"name": jn, "type": jt, "parent": pname, "xyz": [float(x) * 1000 for x in mjm.body_pos[b]],
                       "rpy": [r, p, y], "axis": ax})
        names[b] = jn
        if rig.get(bn):
            out_links.append(_rig_link(rig[bn]))
            continue
        gp = _grip_part(bn)
        if gp is not None:            # (the gripper's CAD meshes)
            m = Mesh()
            m.add(gp[0], gp[1])
            out_links.append(m.link(gp[2]))
            continue
        m = Mesh()
        col = 0xb8bec8
        for g in range(mjm.ngeom):
            if mjm.geom_bodyid[g] == b:
                v, f = prim({6: "box", 5: "cylinder", 3: "capsule", 2: "sphere", 4: "ellipsoid"}.get(int(mjm.geom_type[g]), ""), list(mjm.geom_size[g]))
                m.add(v, f, quat_R(mjm.geom_quat[g]), mjm.geom_pos[g])
                col = hexcol(mjm.geom_rgba[g])
        out_links.append(m.link(col))
    lic = ("The arm: the e-Series UR of the project's eSeries_UR3e.3mf, stretched to the UR5e's kinematics (Universal Robots' "
           "DH parameters). IntelliMan gripper v2: from its CAD (intelliman_gripper_parts.npz), else its simulation's shapes.")
    model = {"kind": "esasim.robot/1", "robot": ARM, "units": "mm", "scale": 0.1, "angle_units": "rad", "tool": "hand",
             "joints": joints, "links": out_links, "license": lic}
    return model, finger_joints


def _under(mjm, b, top):
    while b > 0:
        b = mjm.body_parentid[b]
        if b == top:
            return True
    return False


# ── a 3D file of the conveyor (glTF binary), baked into the cell model ────────────────────────────────────────────
def glb_meshes(data):
    """the triangles of a .glb: [(vertices (m, Z up), faces, colour)] with every node's transform applied"""
    import struct
    n = struct.unpack("<I", data[12:16])[0]
    js = json.loads(data[20:20 + n])
    off = 20 + n
    bl = struct.unpack("<I", data[off:off + 4])[0]
    binc = data[off + 8:off + 8 + bl]
    CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def acc(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt = np.dtype(CT[a["componentType"]])
        k = NC[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dt.itemsize * k
        raw = np.frombuffer(binc, dtype=np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * k, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], dt.itemsize * k), strides=(stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(a["count"], k).astype(np.float64 if dt == np.float32 else np.int64)

    def node_T(nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        T = np.eye(4)
        if "scale" in nd:
            T = np.diag(list(nd["scale"]) + [1.0]) @ T
        if "rotation" in nd:
            x, y, z, w = nd["rotation"]
            R = quat_R((w, x, y, z))
            M = np.eye(4); M[:3, :3] = R
            T = M @ T
        if "translation" in nd:
            M = np.eye(4); M[:3, 3] = nd["translation"]
            T = M @ T
        return T

    cols = []
    for mt in js.get("materials", []):
        c = (mt.get("pbrMetallicRoughness") or {}).get("baseColorFactor")
        cols.append(c)
    out = []

    def walk(i, Tp):
        nd = js["nodes"][i]
        T = Tp @ node_T(nd)
        if "mesh" in nd:
            mesh = js["meshes"][nd["mesh"]]
            for pr in mesh["primitives"]:
                if pr.get("mode", 4) != 4:
                    continue
                v = acc(pr["attributes"]["POSITION"])
                v = v @ T[:3, :3].T + T[:3, 3]
                f = acc(pr["indices"]).reshape(-1, 3) if "indices" in pr else np.arange(len(v)).reshape(-1, 3)
                mi = pr.get("material")
                c = cols[mi] if mi is not None and mi < len(cols) else None
                mname = js["materials"][mi].get("name", "") if mi is not None and mi < len(js.get("materials", [])) else ""
                out.append((v, f, c, " ".join([str(nd.get("name", "")), str(mesh.get("name", "")), str(mname)]).lower()))
        for ch in nd.get("children", []):
            walk(ch, T)
    sc = js.get("scenes", [{"nodes": list(range(len(js.get("nodes", []))))}])[js.get("scene", 0)]
    Yup = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])        # (glTF is Y up; the cell is Z up)
    for i in sc["nodes"]:
        walk(i, Yup)
    return out


CONVEYOR = {"mode": "flat", "fit": None, "asset": None}   # mode: textured (the 3D view draws the file), flat (baked in colours), boxes
CONVEYOR_LEN = 2 * S.BELT_HALF_LEN   # (m) the simulated conveyor's length (its 3D file at its own proportions)
FLOOR_Z = -0.75                   # the floor (the xArm's pedestal is 75 cm tall)


def part_colour(c, name):
    """a part's colour: its material's, else one by its name (a textured model has none)"""
    if c is not None:
        return hexcol(c)
    if "belt" in name or "rubber" in name:
        return 0x1d1f23
    if "leg" in name or "stand" in name or "foot" in name or "feet" in name:
        return 0x4a4f57
    return 0x9aa1aa


def _pieces(v, f):
    """each triangle's piece: triangles joined by their corners (corners at the same place count as one)"""
    _, vid = np.unique(np.round(np.asarray(v) / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    tri = vid.reshape(-1)[np.asarray(f)]
    lab = np.arange(tri.max() + 1)
    while True:
        m = lab[tri].min(1)
        new = lab.copy()
        for k in range(3):
            np.minimum.at(new, tri[:, k], m)
        new = new[new]
        if np.array_equal(new, lab):
            return lab[tri[:, 0]]
        lab = new


def frame_pieces(v, f, lo, hi):
    """the frame's triangles by what they are ({finish key: which triangles}): the motor (the only part below the
    frame, with its gearbox out at the side), the bearing plates at the belt's four corners (with their bearings and
    bolts), and the rest of the frame. In the file's metres, the belt along x (lo, hi: the whole conveyor's box)"""
    lab = _pieces(v, f)
    ids, idx = np.unique(lab, return_inverse=True)
    tv = np.asarray(v)[np.asarray(f)]
    a = np.array([tv[idx == k].reshape(-1, 3).min(0) for k in range(len(ids))])
    b = np.array([tv[idx == k].reshape(-1, 3).max(0) for k in range(len(ids))])
    out = np.where(a[:, 1] * b[:, 1] > 0, np.minimum(np.abs(a[:, 1]), np.abs(b[:, 1])), 0.0)   # (how far out at the side)
    motor = a[:, 2] < FRAME_LOW
    if motor.any():
        side = np.sign((a[motor, 1] + b[motor, 1]).sum())
        x0, x1 = a[motor, 0].min() - 0.05, b[motor, 0].max() + 0.05
        motor |= (a[:, 0] >= x0) & (b[:, 0] <= x1) & (np.sign(a[:, 1] + b[:, 1]) == side) & (out >= PLATE_FACE)
    plates = ~motor & (out >= RAIL_OUT) & ((a[:, 0] >= hi[0] - CORNER) | (b[:, 0] <= lo[0] + CORNER))
    return {("motor",): motor[idx], ("plates",): plates[idx], ("frame",): ~(motor | plates)[idx]}


# (m, in the conveyor's file) the frame's pieces below FRAME_LOW are the motor's; the bearing plates are out beyond the
# side rails (RAIL_OUT) within CORNER of the belt's ends; the gearbox stands out beyond the plates' face (PLATE_FACE)
FRAME_LOW, RAIL_OUT, PLATE_FACE, CORNER = 0.55, 0.385, 0.405, 0.15


def conveyor_mesh(path, log):
    """the conveyor's 3D file at its own proportions: scaled alike in every direction so that its belt's top is on the
    simulated belt (its feet then on the floor), its long side along the belt, its belt centred on the simulated one.
    The simulated belt was measured from this file (scene.py): a file of other proportions is said so in the log."""
    data = open(path, "rb").read()
    parts = glb_meshes(data)
    if not parts:
        return None
    allv = np.concatenate([p[0] for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    ext = hi - lo
    turn = ext[1] > ext[0]                         # (its long side along y: turned a quarter so it runs along x)
    if turn:
        Rq = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        parts = [(v @ Rq.T, f, c, nm) for v, f, c, nm in parts]
        allv = np.concatenate([p[0] for p in parts])
        lo, hi = allv.min(0), allv.max(0)
        ext = hi - lo
    belt = [p for p in parts if "belt" in p[3]]
    if belt:
        bv = np.concatenate([p[0] for p in belt])
        b_lo, b_hi = bv.min(0), bv.max(0)
    else:                                          # (no part named belt: the belt is taken as the whole width, under the top)
        b_lo, b_hi = lo.copy(), hi.copy()
    k = (S.BELT_TOP - FLOOR_Z) / max(b_hi[2] - lo[2], 1e-6)       # (one scale for every direction)
    sc = np.array([k, k, k])
    shift = np.array([S.BELT_X0, S.BELT_CY, S.BELT_TOP]) - np.array([(b_lo[0] + b_hi[0]) / 2, (b_lo[1] + b_hi[1]) / 2, b_hi[2]]) * sc
    blen, bw = (b_hi[0] - b_lo[0]) * k, (b_hi[1] - b_lo[1]) * k
    log("Conveyor model: %d parts, %d triangles; %.2f m long, %.2f m wide, %.2f m high in its file%s, its belt %.2f m wide with its top at %.2f m. "
        "Drawn at its own proportions, scaled %.3f: %.2f m long, its belt %.2f m wide, its top on the belt and its feet on the floor."
        % (len(parts), sum(len(p[1]) for p in parts), ext[0], ext[1], ext[2], ", turned a quarter" if turn else "", b_hi[1] - b_lo[1], b_hi[2] - lo[2],
           k, ext[0] * k, bw))
    if abs(blen - CONVEYOR_LEN) > 0.03 or abs(bw - S.BELT_W) > 0.03:
        log("Note: the simulated belt is %.2f m long and %.2f m wide (scene.py), this file's %.2f m and %.2f m: the objects ride "
            "on the simulated one." % (CONVEYOR_LEN, S.BELT_W, blen, bw))
    CONVEYOR["fit"] = {"kind": "model", "id": "conveyor", "asset": os.path.basename(path), "model_units": "m", "up": "y",
                       "rpy": [0, 0, round(math.pi / 2, 6) if turn else 0], "scale": [round(float(x), 5) for x in sc],
                       "pos": [round(float(x) * 1000, 1) for x in shift]}
    by_col = {}
    for v, f, c, nm in parts:
        vs = v * sc + shift
        if "belt" in nm:            # (the belt apart: it carries the moving texture)
            by_col.setdefault(("belt",), []).append((vs, f, part_colour(c, nm)))
        elif "frame" in nm:          # (the frame, the bearing plates at its corners, the motor)
            for key, sel in frame_pieces(v, f, lo, hi).items():
                by_col.setdefault(key, []).append((vs, f[sel], CONVEYOR_FINISH[key]["color"]))
        elif "leg" in nm:           # (the feet: the legs' triangles down at the floor)
            low = v[f][:, :, 2].max(1) < lo[2] + FEET_H
            by_col.setdefault(("feet",), []).append((vs, f[low], CONVEYOR_FINISH[("feet",)]["color"]))
            by_col.setdefault(("frame",), []).append((vs, f[~low], CONVEYOR_FINISH[("frame",)]["color"]))
        else:
            by_col.setdefault(part_colour(c, nm), []).append((vs, f, part_colour(c, nm)))
    links, frame = [], []
    for key, items in by_col.items():
        items = [it for it in items if len(it[1])]
        if not items:
            continue
        if key == ("belt",):          # (the belt: a 3D file of its own, its rubber running round the rollers)
            CONVEYOR["belt_glb"], CONVEYOR["belt_period"] = belt_glb(items, log)
            continue
        if key == ("frame",):          # (the frame and its legs: a 3D file of their own, in their worn paint)
            frame += items
            continue
        m = Mesh()
        for v, f, _ in items:
            vv, ff = decimate(v[f] * 1000.0, 2.0) if len(f) > 3000 else (v * 1000.0, f)
            m.add(vv / 1000.0, ff)
        links.append((items[0][2], m, CONVEYOR_FINISH.get(key)))
    if frame:
        CONVEYOR["frame_glb"] = frame_glb(frame, CONVEYOR_FINISH[("frame",)], log)
    return links


# the conveyor's look: its frame and legs glossy blue, the bearing plates at its corners and the feet bare metal, the
# motor black metal
_GLOSSY_BLUE = {"color": 0x1f5fc4, "roughness": 0.18, "metalness": 0.1, "clearcoat": 1.0}
_METAL = {"color": 0xc9cdd3, "roughness": 0.22, "metalness": 1.0, "clearcoat": 0.0}
CONVEYOR_FINISH = {("frame",): _GLOSSY_BLUE, ("feet",): _METAL, ("plates",): _METAL,
                   ("motor",): {"color": 0x1c1d20, "roughness": 0.32, "metalness": 0.85, "clearcoat": 0.3}}
FEET_H = 0.05                     # (m, in the file) the feet: the legs up to this height above the floor


# the belt's rubber: pictures baked into its own 3D file (colour, gloss, relief), one every BELT_TEX_ALONG along it
# (a whole number of them round its loop) and BELT_TEX_ACROSS across
BELT_TEX_ALONG, BELT_TEX_ACROSS = 0.40, 0.34          # (m)


def _noise(rng, h, w, beta):
    """noise that wraps round both ways (shaped in its spectrum: the larger beta, the broader its features)"""
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2)
    k[0, 0] = 1.0
    n = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) / k ** beta))
    return (n - n.mean()) / n.std()


def _normal_png(height, strength):
    """a tangent-space normal map (glTF: x along u, y along v) of a height picture that wraps round"""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2
    n = np.stack([-strength * dx, strength * dy, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return _png(((n * 0.5 + 0.5) * 255).astype(np.uint8))


def _mr_png(rough, metal=0.0):
    """a glTF metal-roughness picture: green the roughness, blue the metalness"""
    rgb = np.zeros(rough.shape + (3,), np.uint8)
    rgb[..., 0] = 255
    rgb[..., 1] = (np.clip(rough, 0, 1) * 255).astype(np.uint8)
    rgb[..., 2] = int(metal * 255)
    return _png(rgb)


def belt_maps(w=512, h=448, lines=2, seed=7):
    """the belt's rubber, three pictures that repeat without a seam both ways (x: along the belt, y: across it):
    colour (dark rubber, uneven wear, a fine grain, faint scuffs along the travel, specks and pits), gloss (polished
    lanes where objects ride and slip, duller rubber between, the grooves dull, their edges polished) and relief (the
    grooves, the grain, the specks), with lines across the belt at equal spaces, each a groove with a worn edge"""
    rng = np.random.default_rng(seed)
    grain, wear = _noise(rng, h, w, 0.4), _noise(rng, h, w, 1.6)
    img = 0.13 + 0.018 * wear + 0.014 * grain + 0.006 * np.repeat(_noise(rng, h, 8, 1.0), w // 8, axis=1)
    bumps = np.zeros((h, w))
    for _ in range(260):
        y, x, r = rng.integers(0, h), rng.integers(0, w), rng.integers(1, 3)
        up = rng.random() < 0.5
        cells = np.ix_(np.arange(y - r, y + r) % h, np.arange(x - r, x + r) % w)
        img[cells] += 0.045 if up else -0.04
        bumps[cells] += 1.0 if up else -1.0
    col = np.arange(w)
    groove, edge = np.zeros(w), np.zeros(w)
    for k in range(lines):
        d = (col - w * (2 * k + 1) // (2 * lines) + w // 2) % w - w // 2      # (columns from the line's middle)
        groove += np.where(np.abs(d) < 5, 0.5 * (1 + np.cos(np.pi * d / 5)), 0.0)
        edge += np.where((d >= 4) & (d <= 7), 1.0, 0.0)
    wob = 1 + 0.15 * _noise(rng, h, 1, 1.2)
    img = img - 0.1 * groove[None, :] * wob + 0.11 * edge[None, :] * wob      # (the worn edges catch the eye as the belt runs)
    base = _png((np.clip(np.stack([img * 0.98, img, img * 1.03], -1), 0, 1) * 255).astype(np.uint8))
    lanes = np.exp(-((np.arange(h) / h - 0.5) / 0.22) ** 2)[:, None]
    rough = 0.86 - 0.42 * lanes + 0.05 * _noise(rng, h, w, 1.2) + 0.03 * grain + 0.35 * groove[None, :] - 0.3 * edge[None, :]
    height = -groove[None, :] * wob + 0.12 * grain + 0.25 * bumps
    return base, _mr_png(np.clip(rough, 0.2, 1.0)), _normal_png(height, 2.5)


FLOOR_SIZE, FLOOR_TILE = 24.0, 2.0      # (m) the floor round the cell, and its slabs (one picture each)


def floor_glb(px=1024, seed=5):
    """the floor as a 3D file of its own: dark polished concrete in slabs, its pictures repeating slab by slab: colour
    (mottled, with fine aggregate and the slabs' saw-cut joints), gloss (polished, duller in patches and in the joints,
    so that the light and the cell show in it unevenly) and relief (the joints, a faint grain)"""
    rng = np.random.default_rng(seed)
    mott, cloud, grain = _noise(rng, px, px, 1.5), _noise(rng, px, px, 2.2), _noise(rng, px, px, 0.3)
    i = np.arange(px)
    d = np.minimum(i, px - 1 - i)                                    # (pixels from the slab's edge)
    joint = np.maximum(np.exp(-(d[:, None] / 2.5) ** 2), np.exp(-(d[None, :] / 2.5) ** 2))
    img = 0.115 + 0.014 * mott + 0.006 * cloud + 0.01 * grain - 0.06 * joint
    for _ in range(900):                                              # (specks of the aggregate, light and dark)
        y, x = rng.integers(0, px, 2)
        img[y:y + 2, x:x + 2] += rng.choice([0.05, -0.03])
    base = _png((np.clip(np.stack([img, img * 1.01, img * 1.04], -1), 0, 1) * 255).astype(np.uint8))
    rough = 0.3 + 0.12 * np.clip(cloud, -1.5, 2.5) + 0.05 * mott + 0.45 * joint
    height = -joint + 0.04 * grain
    s, k = FLOOR_SIZE / 2, FLOOR_SIZE / FLOOR_TILE
    p = np.array([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, -s, 0], [s, s, 0], [-s, s, 0]], float)
    uv = (p[:, :2] + s) / FLOOR_SIZE * k
    return glb_bytes(p, np.tile([0.0, 0.0, 1.0], (6, 1)), uv, "floor", {"base": base, "mr": _mr_png(np.clip(rough, 0.15, 1.0)), "normal": _normal_png(height, 1.5)})


def _png(rgb):
    """an RGB picture (h, w, 3, bytes) as a PNG file"""
    import struct
    import zlib
    h, w = rgb.shape[:2]
    raw = b"".join(b"\0" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def _smooth_normals(p, fn, crease=40.0):
    """each corner's normal: the faces at its place that turn less than crease degrees from its own (rounded where
    the surface curves, sharp at its edges)"""
    _, key = np.unique(np.round(p / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    key = key.reshape(-1)
    fc = np.repeat(fn, 3, axis=0)
    out = fc.copy()
    order = np.argsort(key, kind="stable")
    bounds = np.flatnonzero(np.diff(key[order])) + 1
    cos = math.cos(math.radians(crease))
    for grp in np.split(order, bounds):
        if len(grp) < 2:
            continue
        g = fc[grp]
        near = (g @ g.T) > cos
        out[grp] = near @ g
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def belt_glb(items, log):
    """the belt as a 3D file of its own (glTF binary, Z up, in the cell's metres) and the length one picture of its
    rubber covers (m): one surface round the rollers, its texture coordinates along the loop (u, in pictures: the top
    from the belt's start, round the far roller, back underneath and round the near one) and across it (v)"""
    tri = np.concatenate([v[f] for v, f, _ in items])          # (n, 3 corners, xyz)
    p = tri.reshape(-1, 3)
    x0, x1, z0, z1 = p[:, 0].min(), p[:, 0].max(), p[:, 2].min(), p[:, 2].max()
    r, zc = (z1 - z0) / 2, (z0 + z1) / 2                       # (the rollers' radius and height, from the belt round them)
    xl, xr = x0 + r, x1 - r
    L = xr - xl
    T = 2 * L + 2 * math.pi * r                                # (the loop's length)
    x, z = p[:, 0], p[:, 2]
    s = np.where(x > xr, L + r * (math.pi / 2 - np.arctan2(z - zc, x - xr)),
                 np.where(x < xl, 2 * L + math.pi * r + r * np.mod(-math.pi / 2 - np.arctan2(z - zc, x - xl), 2 * math.pi),
                          np.where(z >= zc, x - xl, L + math.pi * r + (xr - x)))).reshape(-1, 3)
    seam = (s.max(1) - s.min(1)) > T / 2                       # (a triangle across the loop's start: its corners on one side)
    s = np.where(seam[:, None] & (s < T / 2), s + T, s)
    period = T / max(1, round(T / BELT_TEX_ALONG))
    uv = np.stack([s.reshape(-1) / period, (p[:, 1] - p[:, 1].min()) / BELT_TEX_ACROSS], 1)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    CONVEYOR["belt_tri"] = tri                    # (it shades the frame: see frame_glb)
    base, mr, nm = belt_maps()
    log("The belt: one surface %.2f m round its rollers, its rubber %d times round it (one every %.3f m), %.2f m across: "
        "its colour, gloss and relief scroll with it." % (T, round(T / period), period, BELT_TEX_ACROSS))
    return glb_bytes(p, _smooth_normals(p, fn, 60.0), uv, "belt", {"base": base, "mr": mr, "normal": nm}, roughness=1.0), period


WEAR_ATLAS = 2048                 # (px) the frame's wear is baked into one picture this size, each flat face its own place in it


def _edges(tri, fn):
    """the mesh's edges between faces: for each edge with two faces, its faces and whether it is smooth (the faces turn
    less than 25 degrees), a convex edge (an outer edge, worn by knocks) or a concave one (an inner corner, where grime
    gathers); an edge with one face is an open, outer edge"""
    _, key = np.unique(np.round(tri.reshape(-1, 3) / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    vid = key.reshape(-1, 3)
    pairs = {}
    for t in range(len(tri)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            k = (min(vid[t, a], vid[t, b]), max(vid[t, a], vid[t, b]))
            pairs.setdefault(k, []).append((t, a, b))
    cent = tri.mean(1)
    kind = {}                     # (triangle, corner a, corner b) -> "smooth", "convex", "concave", "flat" (inside a face)
    link = []                     # triangle pairs in one flat face
    for k, lst in pairs.items():
        if len(lst) != 2:
            for t, a, b in lst:
                kind[(t, a, b)] = "convex"
            continue
        (t1, a1, b1), (t2, a2, b2) = lst
        c = float(fn[t1] @ fn[t2])
        if c > 0.999:
            link.append((t1, t2))
            kind[(t1, a1, b1)] = kind[(t2, a2, b2)] = "flat"
        elif c > math.cos(math.radians(25)):
            kind[(t1, a1, b1)] = kind[(t2, a2, b2)] = "smooth"
        else:
            convex = float((cent[t2] - cent[t1]) @ fn[t1]) < 0
            kind[(t1, a1, b1)] = kind[(t2, a2, b2)] = "convex" if convex else "concave"
    return kind, link


def _charts(n, link):
    """the flat faces: groups of triangles joined across flat edges"""
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in link:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    groups = {}
    for t in range(n):
        groups.setdefault(find(t), []).append(t)
    return list(groups.values())


def _occlusion(pos, nrm, occ, rays=24, reach=0.15):
    """how open each point is to the light around it (1: all of it; ambient occlusion): rays over the half of the sky
    its normal faces (more of them overhead, as light falls), each blocked by the triangles occ (m, 3, 3) nearer than
    reach (m) blocking it the more the nearer"""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f32 = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)     # noqa: E731
    P, N, T = f32(pos), f32(nrm), f32(occ)
    v0, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    k = torch.arange(rays, device=dev, dtype=torch.float32) + 0.5
    r, ph = torch.sqrt(k / rays), k * 2.39996323
    rng = torch.Generator(device=dev)
    rng.manual_seed(3)
    a = torch.where((N[:, 0].abs() < 0.9)[:, None], torch.tensor([1.0, 0, 0], device=dev), torch.tensor([0, 1.0, 0], device=dev))
    t1 = torch.nn.functional.normalize(torch.cross(N, a, dim=1), dim=1)
    t2 = torch.cross(N, t1, dim=1)
    out = torch.ones(len(P), device=dev)
    tlo, thi = T.min(1).values, T.max(1).values
    for s0 in range(0, len(P), 256):        # (a patch of points, against the triangles within reach of it)
        plo, phi = P[s0:s0 + 256].min(0).values - reach, P[s0:s0 + 256].max(0).values + reach
        near_t = ((tlo <= phi) & (thi >= plo)).all(1)
        if not bool(near_t.any()):
            continue
        out[s0:s0 + 256] = _occlusion_part(torch, P[s0:s0 + 256], N[s0:s0 + 256], t1[s0:s0 + 256], t2[s0:s0 + 256],
                                           v0[near_t], e1[near_t], e2[near_t], r, ph, rng, rays, reach)
    return out.cpu().numpy()


def _occlusion_part(torch, P, N, t1, t2, v0, e1, e2, r, ph, rng, rays, reach):
    dev = P.device
    out = torch.ones(len(P), device=dev)
    step = max(1, int(4e6 // (rays * len(v0))))
    for s in range(0, len(P), step):
        n_, o_ = N[s:s + step], P[s:s + step] + 0.002 * N[s:s + step]
        tw = torch.rand(len(n_), 1, generator=rng, device=dev) * 6.2832       # (turned at random point to point: no banding)
        c, sn, z = r * torch.cos(ph + tw), r * torch.sin(ph + tw), torch.sqrt(1 - r * r).expand(len(n_), rays)
        D = (c[..., None] * t1[s:s + step, None] + sn[..., None] * t2[s:s + step, None] + z[..., None] * n_[:, None]).reshape(-1, 3)
        O = o_[:, None].expand(-1, rays, 3).reshape(-1, 3)
        pv = torch.cross(D[:, None].expand(-1, len(v0), 3), e2[None].expand(len(D), -1, 3), dim=2)
        det = (e1[None] * pv).sum(-1)
        inv = 1.0 / torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
        tv = O[:, None] - v0[None]
        u = (tv * pv).sum(-1) * inv
        q = torch.cross(tv, e1[None].expand(len(D), -1, 3), dim=2)
        v = (D[:, None] * q).sum(-1) * inv
        t = (e2[None] * q).sum(-1) * inv
        hit = (det.abs() > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < reach)
        near = torch.where(hit, t, torch.full_like(t, reach)).min(1).values
        out[s:s + step] = 1 - (1 - near / reach).reshape(-1, rays).mean(1)
    return out


def frame_glb(items, finish, log):
    """the conveyor's frame (and its feet) as a 3D file of its own, in its paint worn as equipment wears: each flat face
    unwrapped to its own place in one picture (at the same scale everywhere), and on it, from the frame's own shape,
    the paint chipped along the outer edges and corners (to the primer, and at the sharpest of them to bare metal),
    more on some edges than others, and grime gathered in the inner corners; the faces in between clean paint"""
    tri = np.concatenate([v[f] for v, f, _ in items]).astype(float)
    p = tri.reshape(-1, 3)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(fn, axis=1) / 2
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    kind, link = _edges(tri, fn)
    charts = _charts(len(tri), link)
    # each flat face in its own plane, in metres
    flat = []
    for ch in charts:
        nrm = fn[ch[0]]
        pts = tri[ch].reshape(-1, 3)
        e = tri[ch[int(np.argmax(area[ch]))]]
        u = e[1] - e[0]
        u -= (u @ nrm) * nrm
        u /= max(np.linalg.norm(u), 1e-12)
        v = np.cross(nrm, u)
        loc = np.stack([pts @ u, pts @ v], 1)
        lo = loc.min(0)
        flat.append((ch, loc - lo, (loc - lo).max(0), (u, v, lo, float(pts[0] @ nrm), nrm)))
    # packed in shelves, the tallest first, at the largest scale that fits
    S, pad = WEAR_ATLAS, 3
    order = sorted(range(len(flat)), key=lambda i: -flat[i][2][1])
    dens = 1000.0
    while True:
        x = y = shelf = 0
        place = {}
        for i in order:
            w, h = (np.ceil(flat[i][2] * dens) + 2 * pad).astype(int)
            if x + w > S:
                x, y, shelf = 0, y + shelf, 0
            place[i] = (x + pad, y + pad)
            x, shelf = x + w, max(shelf, h)
        if y + shelf <= S and max(f[2][0] for f in flat) * dens + 2 * pad <= S:
            break
        dens *= 0.9
    uv = np.zeros((len(p), 2))
    rng = np.random.default_rng(5)
    conv_d = np.full((S, S), 1e9)
    conc_d = np.full((S, S), 1e9)
    corner_d = np.full((S, S), 1e9)
    inside = np.zeros((S, S), bool)
    AO_STEP = 6                                   # (the occlusion: every 6th pixel each way, then smoothed between)
    ao_pts, ao_nrm, ao_at = [], [], []
    for i, (ch, loc, size, (bu, bv, blo, bh, bn)) in enumerate(flat):
        ox, oy = place[i]
        loc3 = loc.reshape(-1, 3, 2)
        for k, t in enumerate(ch):
            uv[3 * t:3 * t + 3] = (np.array([ox, oy]) + loc3[k] * dens) / S
        w, h = (np.ceil(size * dens) + 2).astype(int)
        gx, gy = np.meshgrid(np.arange(w) - 1 + 0.5, np.arange(h) - 1 + 0.5)
        P = np.stack([gx.ravel(), gy.ravel()], 1) / dens                       # (pixel centres, in metres on the face)
        ins = np.zeros(len(P), bool)
        segs = {"convex": [], "concave": []}
        for k, t in enumerate(ch):
            A, B, C = loc3[k]
            d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
            if abs(d) < 1e-14:
                continue
            l1 = ((B[1] - C[1]) * (P[:, 0] - C[0]) + (C[0] - B[0]) * (P[:, 1] - C[1])) / d
            l2 = ((C[1] - A[1]) * (P[:, 0] - C[0]) + (A[0] - C[0]) * (P[:, 1] - C[1])) / d
            ins |= (l1 >= -0.02) & (l2 >= -0.02) & (1 - l1 - l2 >= -0.02)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                kd = kind.get((t, a, b))
                if kd in segs:
                    segs[kd].append((loc3[k][a], loc3[k][b]))
        out = {}
        for kd, ss in segs.items():
            if not ss:
                out[kd] = np.full(len(P), 1e9)
                continue
            a = np.array([s[0] for s in ss])
            b = np.array([s[1] for s in ss])
            ab = b - a
            tt = np.clip(((P[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12)[None], 0, 1)
            out[kd] = np.linalg.norm(P[:, None] - (a[None] + tt[..., None] * ab[None]), axis=-1).min(1)
        if segs["convex"]:        # (corners: where two outer edges meet)
            ends = np.array([q for s in segs["convex"] for q in s])
            _, cnt = np.unique(np.round(ends / 1e-4), axis=0, return_counts=True)
            uq = np.unique(np.round(ends / 1e-4), axis=0)[cnt >= 2] * 1e-4
            cd = np.linalg.norm(P[:, None] - uq[None], axis=-1).min(1) if len(uq) else np.full(len(P), 1e9)
        else:
            cd = np.full(len(P), 1e9)
        ys, xs = (gy.ravel() - 0.5 + oy).astype(int), (gx.ravel() - 0.5 + ox).astype(int)
        ok = ins & (xs >= 0) & (ys >= 0) & (xs < S) & (ys < S)
        inside[ys[ok], xs[ok]] = True
        sel = ok & (ys % AO_STEP == 0) & (xs % AO_STEP == 0)
        if sel.any():
            Q = P[sel] + blo
            ao_pts.append(Q[:, :1] * bu + Q[:, 1:] * bv + bh * bn)
            ao_nrm.append(np.repeat(bn[None], int(sel.sum()), 0))
            ao_at.append((ys[sel] // AO_STEP, xs[sel] // AO_STEP))
        conv_d[ys[ok], xs[ok]] = out["convex"][ok]
        conc_d[ys[ok], xs[ok]] = out["concave"][ok]
        corner_d[ys[ok], xs[ok]] = cd[ok]
    # the wear, from the shape: chips along the outer edges and at the corners, in patches (some lengths of an edge
    # knocked, others untouched) with ragged outlines; grime in the inner corners, heavier in places
    def blobs(size_m):        # (noise whose features are about size_m across, on the faces as unwrapped)
        sig = max(0.5, size_m * dens)
        ky, kx = np.fft.fftfreq(S)[:, None], np.fft.fftfreq(S)[None, :]
        n = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((S, S))) * np.exp(-2 * (np.pi * sig) ** 2 * (kx ** 2 + ky ** 2))))
        return (n - n.mean()) / n.std()
    patches = np.clip(0.75 * blobs(0.03) + 0.35, 0, 1.6)
    ragged = blobs(0.0015)
    wear = (np.exp(-conv_d / 0.004) + 0.8 * np.exp(-corner_d / 0.01)) * patches * (1 + 0.45 * ragged)
    primer = np.clip((wear - 0.5) / 0.08, 0, 1)
    metal = np.clip((wear - 1.05) / 0.08, 0, 1)
    grime = np.clip(np.exp(-conc_d / 0.012) * (0.45 + 0.3 * blobs(0.05)), 0, 0.75)
    fine = blobs(0.002)
    # the occlusion, from the frame's shape and the belt in it: the channels' insides and the gaps dark
    occ = np.concatenate([tri] + ([CONVEYOR["belt_tri"]] if CONVEYOR.get("belt_tri") is not None else []))
    t_ao = time.time()
    vals = _occlusion(np.concatenate(ao_pts), np.concatenate(ao_nrm), occ)
    Sc = -(-S // AO_STEP)
    coarse, have = np.ones((Sc, Sc)), np.zeros((Sc, Sc), bool)
    cy = np.concatenate([a[0] for a in ao_at])
    cx = np.concatenate([a[1] for a in ao_at])
    coarse[cy, cx], have[cy, cx] = vals, True
    for _ in range(3):            # (spread past each face's edge, so the smoothing takes nothing from the empty picture)
        acc, cnt = np.zeros_like(coarse), np.zeros_like(coarse)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            acc += np.roll(np.roll(np.where(have, coarse, 0), dy, 0), dx, 1)
            cnt += np.roll(np.roll(have, dy, 0), dx, 1)
        grow = ~have & (cnt > 0)
        coarse[grow], have = acc[grow] / cnt[grow], have | grow
    import torch
    ao = torch.nn.functional.interpolate(torch.as_tensor(coarse, dtype=torch.float32)[None, None], scale_factor=AO_STEP, mode="bilinear", align_corners=False)[0, 0, :S, :S].numpy()
    ao = np.clip(ao, 0, 1)
    log("The frame's occlusion: %d points, %d rays each against %d triangles (%.0f s)." % (len(vals), 24, len(occ), time.time() - t_ao))
    paint = np.array([(int(finish["color"]) >> s) & 255 for s in (16, 8, 0)], float) / 255
    mott = 0.025 * blobs(0.06)
    rgb = paint[None, None] * (1 + mott[..., None])
    rgb = rgb * (1 - primer[..., None]) + np.array([0.60, 0.63, 0.66]) * primer[..., None]
    rgb = rgb * (1 - metal[..., None]) + np.array([0.56, 0.57, 0.59]) * metal[..., None]
    rgb = rgb * (1 - 0.6 * grime[..., None]) + np.array([0.10, 0.09, 0.08]) * 0.6 * grime[..., None]
    rgb = rgb * (0.7 + 0.3 * ao[..., None])        # (dust and shade where it is closed in)
    rough = 0.2 + 0.3 * primer - 0.15 * metal + 0.5 * grime
    height = -0.5 * primer - 0.6 * metal + 0.02 * fine
    # the pictures spread a few pixels past each face, so its edges take no colour from its neighbours in the picture
    for _ in range(4):
        grown = inside.copy()
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nb = np.roll(np.roll(inside, dy, 0), dx, 1)
            take = nb & ~grown
            for arr in (rgb, rough, metal, height, ao):
                arr[take] = np.roll(np.roll(arr, dy, 0), dx, 1)[take]
            grown |= nb
        inside = grown
    base = _png((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    mr = np.zeros((S, S, 3), np.uint8)
    mr[..., 0], mr[..., 1], mr[..., 2] = 255, (np.clip(rough, 0, 1) * 255).astype(np.uint8), (np.clip(metal, 0, 1) * 255).astype(np.uint8)
    log("The conveyor's frame: %d triangles, %d flat faces unwrapped at %.1f mm a pixel; its paint worn at its outer edges and "
        "corners, grime in its inner ones." % (len(tri), len(flat), 1000 / dens))
    aopng = _png(np.repeat((np.clip(ao, 0, 1) * 255).astype(np.uint8)[..., None], 3, -1))
    return glb_bytes(p, _smooth_normals(p, fn), uv, "frame", {"base": base, "mr": _png(mr), "normal": _normal_png(height, 3.0), "ao": aopng},
                     roughness=1.0, metalness=1.0, clearcoat=finish.get("clearcoat", 0.0))


def glb_bytes(pos, nrm, uv, material, maps, roughness=1.0, metalness=0.0, clearcoat=0.0, color=(1.0, 1.0, 1.0)):
    """a glTF binary of one mesh, its corners not shared (pos, nrm: (n, 3), uv: (n, 2)), with one material by name and
    its pictures (maps: PNG files by their place: base, the colour; mr, the metal-roughness; normal, the relief),
    repeated as its texture coordinates go"""
    import struct
    pos, nrm, uv = (np.asarray(a, np.float32) for a in (pos, nrm, uv))
    idx = np.arange(len(pos), dtype=np.uint32)
    blobs, views, accs, off = [], [], [], 0

    def blob(b, view):
        nonlocal off
        views.append(dict(view, buffer=0, byteOffset=off, byteLength=len(b)))
        blobs.append(b + b"\0" * (-len(b) % 4))
        off += len(blobs[-1])
        return len(views) - 1
    for arr, typ, target in ((pos, "VEC3", 34962), (nrm, "VEC3", 34962), (uv, "VEC2", 34962), (idx, "SCALAR", 34963)):
        accs.append({"bufferView": blob(arr.tobytes(), {"target": target}), "componentType": 5125 if arr.dtype == np.uint32 else 5126,
                     "count": len(arr), "type": typ})
    accs[0]["min"], accs[0]["max"] = pos.min(0).tolist(), pos.max(0).tolist()
    pbr = {"baseColorFactor": [float(c) for c in color] + [1.0], "metallicFactor": metalness, "roughnessFactor": roughness}
    mat, images = {"name": material}, []
    for slot, png in (maps or {}).items():
        images.append({"bufferView": blob(png, {}), "mimeType": "image/png"})
        ref = {"index": len(images) - 1}
        if slot == "base":
            pbr["baseColorTexture"] = ref
        elif slot == "mr":
            pbr["metallicRoughnessTexture"] = ref
        elif slot == "ao":
            mat["occlusionTexture"] = ref
        else:
            mat["normalTexture"] = ref
    mat["pbrMetallicRoughness"] = pbr
    js = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": material}],
          "meshes": [{"name": material, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
          "materials": [mat], "bufferViews": views, "accessors": accs}
    if images:
        js.update(images=images, samplers=[{"wrapS": 10497, "wrapT": 10497}], textures=[{"source": i, "sampler": 0} for i in range(len(images))])
    if clearcoat:
        mat["extensions"] = {"KHR_materials_clearcoat": {"clearcoatFactor": float(clearcoat), "clearcoatRoughnessFactor": 0.08}}
        js["extensionsUsed"] = ["KHR_materials_clearcoat"]
    js["buffers"] = [{"byteLength": off}]
    j = json.dumps(js, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    binc = b"".join(blobs)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(binc)) + struct.pack("<I", len(j)) + b"JSON" + j
            + struct.pack("<I", len(binc)) + b"BIN\0" + binc)


def objects_model(info, conveyor=None):
    """belt_objects.robot.json: each object on its own free mount, then the conveyor (its 3D file, if given, as fixed
    parts with their finishes; its belt is a 3D file of its own, conveyor_belt.glb)"""
    joints, links = [], [{}]
    for k, o in enumerate(info):
        par = "base"
        for nm, typ, axis in (("x", "prismatic", [1, 0, 0]), ("y", "prismatic", [0, 1, 0]), ("z", "prismatic", [0, 0, 1]),
                              ("a", "revolute", [0, 0, 1]), ("b", "revolute", [0, 1, 0]), ("c", "revolute", [1, 0, 0])):
            jn = "%s_%s" % (o["key"], nm)
            joints.append({"name": jn, "type": typ, "parent": par, "xyz": [0, 0, PARK_MM if par == "base" else 0],
                           "rpy": [0, 0, 0], "axis": axis})       # (at rest, its joints at 0: under the floor, out of sight)
            par = jn
            links.append({})
        m = Mesh()
        for pt in o["parts"]:
            t, size, pos, eul = (pt["type"], pt["size"], pt["pos"], pt["euler"]) if isinstance(pt, dict) else pt
            v, f = prim(t, size)
            m.add(v, f, quat_R(S.part_quat(eul)), pos)
        links[-1] = m.link(hexcol(o["rgba"]))
    # the conveyor's parts last: the 3D view gives the joint items' values to the joints in their order, fixed ones too
    for k, (col, m, fin) in enumerate(conveyor or []):
        joints.append({"name": "conveyor_%d" % k, "type": "fixed", "parent": "base", "xyz": [0, 0, 0], "rpy": [0, 0, 0], "axis": [0, 0, 1]})
        links.append(m.link(col) if not fin else _rig_link([dict(fin, v=np.concatenate(m.v), f=np.concatenate(m.f))]))
    return {"kind": "esasim.robot/1", "robot": OBJS, "units": "mm", "scale": 0.1, "angle_units": "rad", "joints": joints, "links": links,
            "base": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}}


# ── the cell's sounds (the 3D scene view plays them, their levels and hits from the channel cell) ────────────────────────────
SOUND_RATE = 32000


def _wav(x, rate=SOUND_RATE):
    """a mono 16-bit WAV file of x (peak at 1)"""
    import struct
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


def _band_noise(rng, n, lo, hi, tilt=0.0, rate=SOUND_RATE):
    """noise between lo and hi Hz that loops without a seam (made in its spectrum), its level falling by tilt dB an octave"""
    f = np.fft.rfftfreq(n, 1 / rate)
    spec = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    w = ((f >= lo) & (f <= hi)).astype(float) * (np.maximum(f, 1) / max(lo, 1)) ** (-tilt / 6.02)
    x = np.fft.irfft(spec * w, n)
    return x / (np.abs(x).max() + 1e-12)


def _peak(x, p):
    return x / (np.abs(x).max() + 1e-12) * p


def sound_files(seed=11):
    """the cell's sounds (WAV): the belt's motor and rollers (a loop), the arm's servos (a loop, its pitch and level from
    how fast the joints move), the fingers rubbing on the moving belt (a loop), an object landing on the belt's rubber
    and one dropping into the plastic bin (each a single hit)"""
    rng = np.random.default_rng(seed)
    R = SOUND_RATE
    out = {}
    # the belt: its electric motor's low hum (100 Hz, twice the mains', with the harmonics that make it sound electric)
    # over a faint, deep rumble of the rollers
    n = 4 * R
    t = np.arange(n) / R
    hum = sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in ((50, 0.35, 0), (100, 1.0, 0.7), (200, 0.4, 1.9), (300, 0.22, 0.3),
                                                                (400, 0.1, 2.6), (500, 0.05, 1.2), (600, 0.03, 0.8)))
    roll = 0.12 * _band_noise(rng, n, 25, 160, tilt=6)
    out["belt_hum.wav"] = _wav(_peak(hum * (1 + 0.03 * np.sin(2 * np.pi * 0.5 * t)) + roll, 0.7))
    # the actuators: gentle electric drives, a soft smooth whir (air and bearings, no hum or whine to it)
    n = 2 * R
    out["servo.wav"] = _wav(_peak(_band_noise(rng, n, 90, 900, tilt=7), 0.7))
    # rubbing: soft fingertips brushing over the moving rubber, a muffled, low friction (its level wandering slowly, as
    # the pressure does), no squeal and no grit
    wander = 0.75 + 0.25 * _band_noise(rng, n, 1.0, 6.0)
    out["rub.wav"] = _wav(_peak(_band_noise(rng, n, 90, 700, tilt=6) * wander, 0.7))
    # landing on the belt: a short, dull thud on the rubber over the steel bed (low and quickly damped) with a soft slap
    n = int(0.15 * R)
    t = np.arange(n) / R
    body = (np.sin(2 * np.pi * 95 * t) * np.exp(-t / 0.025) + 0.5 * np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.015)
            + 0.2 * np.sin(2 * np.pi * 410 * t) * np.exp(-t / 0.008))
    out["drop_belt.wav"] = _wav(_peak(body + 0.5 * _band_noise(rng, n, 200, 1400, tilt=4) * np.exp(-t / 0.006), 0.8))
    # into the bin: a dull knock on thick plastic (low, heavily damped: it does not ring as metal would) with the soft
    # tap of the hit, then two smaller bounces as the object settles
    n = int(0.6 * R)
    t = np.arange(n) / R
    modes = ((150, 0.03, 1.0), (270, 0.02, 0.6), (480, 0.012, 0.3))

    def knock(t0, a, shift):
        tt, on = np.clip(t - t0, 0, None), (t >= t0).astype(float)
        ring = sum(m * np.sin(2 * np.pi * f * shift * tt) * np.exp(-tt / d) for f, d, m in modes)
        return a * on * (ring + 0.35 * _band_noise(rng, n, 300, 2000, tilt=6) * np.exp(-tt / 0.004))
    out["drop_bin.wav"] = _wav(_peak(knock(0.0, 1.0, 1.0) + knock(0.075, 0.4, 1.04) + knock(0.135, 0.15, 0.97), 0.9))
    return out


# ── the camera on its pole: the security camera's 3D file, its head turned to look as the simulated camera does ──
CAMERA = {}                        # (the camera's parts for the scene, from its 3D file: see camera_parts)
SECCAM_SCALE = 0.7                 # (the file's camera, 58 cm tall, at seven tenths: about 40 cm)
SECCAM_HEAD = {"WiperHolder_low", "WiperBase_low", "Wiper_low", "LensSmall_low", "Screw_low", "ProtectiveGlass_low", "MainSphere_low",
               "LensBig_low", "Screw2_low", "ProtectiveGlass2_low", "LensBig2_low"}   # (its head: the ball, its lenses, glass and wiper)
POLE_W = 0.04                       # (m) the pole: a 40 x 40 mm aluminium extrusion, on a steel base plate
POLE_BASE = (0.24, 0.012)           # (m) the base plate's side and thickness


def _glb_split(raw):
    """a glTF binary's JSON and binary chunk"""
    import struct
    n = struct.unpack("<I", raw[12:16])[0]
    return json.loads(raw[20:20 + n]), raw[20 + n + 8:]


def _glb_join(js, binc):
    import struct
    j = json.dumps(js, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    binc = binc + b"\0" * (-len(binc) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(binc)) + struct.pack("<I", len(j)) + b"JSON" + j
            + struct.pack("<I", len(binc)) + b"BIN\0" + binc)


def _gl_matrix(nd):
    if "matrix" in nd:
        return np.array(nd["matrix"], float).reshape(4, 4).T
    M = np.eye(4)
    if "translation" in nd:
        M[:3, 3] = nd["translation"]
    if "rotation" in nd:
        x, y, z, w = nd["rotation"]
        M[:3, :3] = quat_R([w, x, y, z])
    if "scale" in nd:
        M[:3, :3] = M[:3, :3] * np.asarray(nd["scale"], float)
    return M


def camera_parts(raw, cam_pos, cam_R, log):
    """the security camera's 3D file (glTF binary, y up) as two files placed for the scene (z up, metres, about the
    camera's place): its mount upright, its plate against the pole behind it; its head, turned about the ball's centre,
    so that its lenses look where the simulated camera looks (and its top is the camera's up); and where the pole goes.
    The file's head looks along its z, its mount's plate faces its x, at its top"""
    js, binc = _glb_split(raw)
    nodes = js["nodes"]
    W = {}

    def walk(i, P):
        W[i] = P @ _gl_matrix(nodes[i])
        for c in nodes[i].get("children", []):
            walk(c, W[i])
    root = js["scenes"][js.get("scene", 0)]["nodes"]
    for r in root:
        walk(r, np.eye(4))
    # the ball's centre (its pivot) in the file's frame
    ball = [i for i, nd in enumerate(nodes) if str(nd.get("name", "")).startswith("MainSphere") and "children" in nd]
    pivot = W[ball[0]][:3, 3] if ball else np.zeros(3)
    view = -np.asarray(cam_R)[:, 2]                     # (a MuJoCo camera looks along its -z, its up its y)
    up = np.asarray(cam_R)[:, 1]
    s = SECCAM_SCALE

    def placed(R):
        """the file's frame into the scene's: about the pivot, turned by R (the file's x, y, z into the scene's), scaled"""
        M = np.eye(4)
        M[:3, :3] = R * s
        M[:3, 3] = -(R * s) @ pivot
        return M
    # the head: the file's z (its lenses) along the view, its y along the camera's up
    head_R = np.stack([np.cross(up, view), up, view], 1)
    # the yoke that carries the ball (pans with it, does not pitch): upright, its hinge (the file's x) the ball's pitch
    # axis, so the file's z along the view's horizontal
    vh = np.array([view[0], view[1], 0.0])
    vh = vh / max(np.linalg.norm(vh), 1e-9)
    pan_R = np.stack([np.cross([0.0, 0.0, 1.0], vh), [0.0, 0.0, 1.0], vh], 1)
    # the mount: upright (the file's y up), its plate (the file's x) towards the pole, behind the camera
    back = -np.array([view[0], view[1], 0.0])
    back = back / max(np.linalg.norm(back), 1e-9)
    mount_R = np.stack([back, [0.0, 0.0, 1.0], np.cross(back, [0.0, 0.0, 1.0])], 1)
    # which part each of the file's parts goes with: the head (the ball, its lenses, glass, wiper; and any small part
    # inside the ball), the yoke (DomeInside, and small parts in it, below the electronics dome), else the mount
    def centre(i):
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        stack = [i]
        while stack:
            k = stack.pop()
            nd = nodes[k]
            stack += nd.get("children", [])
            if "mesh" in nd:
                for pr in js["meshes"][nd["mesh"]]["primitives"]:
                    a = js["accessors"][pr["attributes"]["POSITION"]]
                    c = np.array([[x, y, z] for x in (a["min"][0], a["max"][0]) for y in (a["min"][1], a["max"][1]) for z in (a["min"][2], a["max"][2])])
                    c = (W[k][:3, :3] @ c.T).T + W[k][:3, 3]
                    lo, hi = np.minimum(lo, c.min(0)), np.maximum(hi, c.max(0))
        return (lo + hi) / 2, hi - lo
    yoke = [i for i, nd in enumerate(nodes) if str(nd.get("name", "")).startswith("DomeInside")]
    dome_lo = None
    for i, nd in enumerate(nodes):
        if str(nd.get("name", "")).startswith("ElectronicsDome"):
            c, sz = centre(i)
            dome_lo = c[1] - sz[1] / 2

    def group(c):
        nm = str(nodes[c].get("name", ""))
        if nm in SECCAM_HEAD:
            return "head"
        if nm.startswith("DomeInside"):
            return "pan"
        if nm.startswith(("WallMount", "MountConnection", "ElectronicsDome")):
            return "mount"
        cc, sz = centre(c)
        if np.linalg.norm(cc - pivot) < 0.10 and sz.max() < 0.05:
            return "head"
        if yoke and dome_lo is not None and cc[1] < dome_lo + 0.01:
            return "pan"
        return "mount"
    groups = {}
    for i, nd in enumerate(nodes):
        if len(nd.get("children", [])) > 4:
            for c in nd["children"]:
                groups[c] = group(c)
    out = {}
    for part, R in (("head", head_R), ("pan", pan_R), ("mount", mount_R)):
        j2 = json.loads(json.dumps(js))
        for r in root:                                   # (the top node turned and placed; its parts chosen below it)
            j2["nodes"][r]["matrix"] = list((placed(R) @ _gl_matrix(nodes[r])).T.reshape(-1))
            for k in ("translation", "rotation", "scale"):
                j2["nodes"][r].pop(k, None)
        for i, nd in enumerate(nodes):                   # (the node whose children are the parts: the file's RootNode)
            ch = nd.get("children", [])
            if len(ch) > 4:
                j2["nodes"][i]["children"] = [c for c in ch if groups.get(c) == part]
        out[part] = _glb_join(j2, binc)
    # where the pole stands: behind the camera, against the mount's plate (the file's furthest x), up to the plate's top
    pts = []
    for i, nd in enumerate(nodes):
        if "mesh" in nd:
            for pr in js["meshes"][nd["mesh"]]["primitives"]:
                a = js["accessors"][pr["attributes"]["POSITION"]]
                lo, hi = np.asarray(a["min"]), np.asarray(a["max"])
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                pts.append((W[i][:3, :3] @ corners.T).T + W[i][:3, 3])
    pts = np.concatenate(pts) - pivot
    reach, top = float(pts[:, 0].max()) * s, float(pts[:, 1].max()) * s
    pole_xy = np.asarray(cam_pos[:2], float) + (reach + POLE_W / 2) * back[:2]
    log("The camera: the security camera's 3D file at %.0f%% (%.0f cm tall): its yoke panned and its ball pitched to look "
        "as the simulated camera does (%s on the yoke); its mount on a %d mm aluminium pole behind it."
        % (s * 100, (pts[:, 1].max() - pts[:, 1].min()) * s * 100,
           ", ".join(str(nodes[c].get("name", "")) for c, g in groups.items() if g == "pan"), POLE_W * 1000))
    return out["head"], out["mount"], pole_xy, float(cam_pos[2]) + top, out["pan"]


def pole_glb(height):
    """the camera's pole: a 40 x 40 mm aluminium extrusion (a groove down each side, its corners chamfered), its foot
    at 0, its top at height (m), anodised aluminium"""
    w, g, d, c = POLE_W / 2, 0.004, 0.006, 0.002          # (half width, groove half width and depth, corner chamfer)
    q = [(w, -g), (w - d, -g), (w - d, g), (w, g), (w, w - c), (w - c, w)]   # (one side's outline, then turned round)
    ring = []
    for k in range(4):
        a = k * math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        ring += [(ca * x - sa * y, sa * x + ca * y) for x, y in q]
    n = len(ring)
    tri, nrm = [], []
    for k in range(n):                                    # the sides, each face flat
        (x0, y0), (x1, y1) = ring[k], ring[(k + 1) % n]
        a, b, cc, dd = (x0, y0, 0), (x1, y1, 0), (x1, y1, height), (x0, y0, height)
        e = np.array([y1 - y0, -(x1 - x0), 0.0])
        e /= max(np.linalg.norm(e), 1e-12)
        tri += [a, b, cc, a, cc, dd]
        nrm += [e] * 6
    for k in range(n):                                    # the top (the outline is star-shaped about its middle)
        (x0, y0), (x1, y1) = ring[k], ring[(k + 1) % n]
        tri += [(0, 0, height), (x0, y0, height), (x1, y1, height)]
        nrm += [(0, 0, 1.0)] * 3
    p = np.array(tri, float)
    return glb_bytes(p, np.array(nrm, float), np.zeros((len(p), 2)), "aluminium", None, roughness=0.32, metalness=1.0, color=(0.80, 0.82, 0.85))


def base_glb():
    """the pole's base: a steel plate, its edges bevelled, dark grey"""
    a, t, b = POLE_BASE[0] / 2, POLE_BASE[1], 0.003
    top = [(-a + b, -a + b), (a - b, -a + b), (a - b, a - b), (-a + b, a - b)]
    bot = [(-a, -a), (a, -a), (a, a), (-a, a)]
    tri, nrm = [], []

    def quad(p0, p1, p2, p3):
        n_ = np.cross(np.subtract(p1, p0), np.subtract(p2, p0))
        n_ = n_ / max(np.linalg.norm(n_), 1e-12)
        tri.extend([p0, p1, p2, p0, p2, p3])
        nrm.extend([n_] * 6)
    quad(*[(x, y, t) for x, y in top])
    for k in range(4):
        (x0, y0), (x1, y1) = bot[k], bot[(k + 1) % 4]
        (u0, v0), (u1, v1) = top[k], top[(k + 1) % 4]
        quad((x0, y0, 0), (x1, y1, 0), (x1, y1, t - b), (x0, y0, t - b))
        quad((x0, y0, t - b), (x1, y1, t - b), (u1, v1, t), (u0, v0, t))
    p = np.array(tri, float)
    return glb_bytes(p, np.array(nrm, float), np.zeros((len(p), 2)), "steel", None, roughness=0.45, metalness=0.8, color=(0.23, 0.24, 0.26))


def write_models(ctx, port, mjm, info, cache, conveyor_file=None, robot_file=None, camera_file=None):
    links = xarm_links(cache, ctx.log) or simple_xarm_links()
    rig = None
    ready = None
    if robot_file and str(robot_file).endswith(".robot.json.gz"):
        # (the robot model made outside the block, with the gripper's CAD meshes: its joints must be those streamed)
        try:
            ready = json.loads(gzip.decompress(open(robot_file, "rb").read()))
            want = len(arm_model(mjm, links, None)[0]["joints"])
            if len(ready.get("joints", [])) != want:
                raise ValueError("%d joints, the simulation streams %d" % (len(ready.get("joints", [])), want))
            ctx.log("The robot is drawn from %s (%d joints)." % (os.path.basename(robot_file), want))
        except Exception as e:      # noqa: BLE001
            ctx.log("The robot model %s could not be used (%s): it is made from the simulation's shapes." % (os.path.basename(robot_file), e))
            ready = None
        robot_file = None
    if robot_file is None and ready is None:
        rig = ur_gripper_rig(mjm, ctx.log) or None
    if robot_file:
        try:            # (each finger body's place in the hand's frame: its bodies keep the hand's axes)
            import mujoco
            hb, bodies = mjm.body("hand").id, {}
            for b in range(mjm.nbody):
                if b != hb and _under(mjm, b, hb):
                    pos, a = np.zeros(3), b
                    while a != hb:
                        pos = pos + np.asarray(mjm.body_pos[a], float)
                        a = mjm.body_parentid[a]
                    bodies[mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b)] = pos
            rig = rig_parts(robot_file, bodies)
            ctx.log("The robot is drawn from its rigged model (%s): %d parts with their finishes." % (os.path.basename(robot_file), sum(len(v) for v in rig.values())))
        except Exception as e:      # noqa: BLE001
            ctx.log("The robot's rigged model could not be read (%s): it is drawn from the xArm's meshes and the hand's capsules." % e)
            rig = None
    arm = ready if ready is not None else arm_model(mjm, links, rig)[0]
    conv = None
    if conveyor_file:
        try:
            conv = conveyor_mesh(conveyor_file, ctx.log)
        except Exception as e:      # noqa: BLE001
            ctx.log("The conveyor's 3D file could not be read (%s): the belt is drawn with boxes." % e)
    objs = objects_model(info, conv)
    objs["conveyor"] = bool(conv)
    for name, model in ((ARM, arm), (OBJS, objs)):
        raw = json.dumps(model, separators=(",", ":")).encode()
        with open(ctx.output(port, "%s.robot.json.gz" % name), "wb") as fh:
            fh.write(gzip.compress(raw, 9))
        ctx.log("%s.robot.json.gz: %d joints, %d KB." % (name, len(model["joints"]), len(gzip.compress(raw, 9)) // 1024))
    CAMERA.clear()
    if camera_file:
        try:
            import mujoco
            d = mujoco.MjData(mjm)
            mujoco.mj_forward(mjm, d)
            ci = mjm.camera("cam").id
            head, mount, pxy, top, pan = camera_parts(open(camera_file, "rb").read(), d.cam_xpos[ci], d.cam_xmat[ci].reshape(3, 3), ctx.log)
            CAMERA.update(head=head, mount=mount, pole_xy=pxy, top=top, pan=pan)
        except Exception as e:      # noqa: BLE001
            ctx.log("The camera's 3D file could not be read (%s): the camera is drawn as a box on a pole." % e)
    if CAMERA:
        for name, data in (("camera_head.glb", CAMERA["head"]), ("camera_mount.glb", CAMERA["mount"]), ("camera_yoke.glb", CAMERA["pan"]), ("camera_base.glb", base_glb()),
                           ("camera_pole.glb", pole_glb(CAMERA["top"] - FLOOR_Z - POLE_BASE[1] + 0.01))):
            with open(ctx.output(port, name), "wb") as fh:
                fh.write(data)
    with open(ctx.output(port, "cell.scene.json"), "w", encoding="utf-8") as fh:
        json.dump(scene_file(mjm, bool(conv)), fh, indent=1)
    if conv and CONVEYOR.get("belt_glb"):
        with open(ctx.output(port, "conveyor_belt.glb"), "wb") as fh:
            fh.write(CONVEYOR["belt_glb"])
    if conv and CONVEYOR.get("frame_glb"):
        with open(ctx.output(port, "conveyor_frame.glb"), "wb") as fh:
            fh.write(CONVEYOR["frame_glb"])
    with open(ctx.output(port, "floor.glb"), "wb") as fh:
        fh.write(floor_glb())
    for name, data in sound_files().items():
        with open(ctx.output(port, name), "wb") as fh:
            fh.write(data)
    ctx.log("cell.scene.json: the cell for the 3D scene view (scene: models/cell.scene.json)%s." % (
        ", with the conveyor's belt and frame as 3D files of their own (conveyor_belt.glb, conveyor_frame.glb)" if conv else ""))


# ── the arm's angles: inverse kinematics on the hand's pose ───────────────────────────────────────────────────────
def fk(q):
    T = np.eye(4)
    for (xyz, rpy), a in zip(XARM6, q):
        J = np.eye(4); J[:3, :3] = rot_rpy(*rpy); J[:3, 3] = np.array(xyz) / 1000.0
        Z = np.eye(4); Z[:3, :3] = rz(a)
        T = T @ J @ Z
    return T


LO = np.radians([l for l, h in XARM6_LIM])
HI = np.radians([h for l, h in XARM6_LIM])
SEEDS = [np.array(s) for s in ([0.6, -0.4, -1.2, 0, 1.4, 0], [1.2, -0.3, -1.3, 0, 1.4, 0], [0.0, -0.5, -1.0, 0, 1.2, 0],
                               [2.2, 0.0, -1.0, 0, 1.0, 0], [-1.0, -0.3, -1.2, 0, 1.3, 0])]


def err6(T, Tt):
    e = Tt[:3, 3] - T[:3, 3]
    Re = Tt[:3, :3] @ T[:3, :3].T
    v = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    c = max(-1.0, min(1.0, (np.trace(Re) - 1) / 2))
    ang = math.acos(c)
    s = np.linalg.norm(v)
    if s > 1e-9:
        w = v / s * ang
    elif c > 0:
        w = v
    else:                                       # (half a turn: about the axis Re leaves alone)
        k = int(np.argmax(np.diag(Re)))
        ax = Re[:, k] + np.eye(3)[k]
        w = ax / np.linalg.norm(ax) * math.pi
    return np.concatenate([e, 0.25 * w])


def ik_from(q, Tt, iters=30):
    q = q.copy()
    for _ in range(iters):
        e = err6(fk(q), Tt)
        if np.linalg.norm(e) < 2e-4:
            break
        J = np.zeros((6, 6))
        for j in range(6):
            q2 = q.copy(); q2[j] += 1e-4
            J[:, j] = (err6(fk(q2), Tt) - e) / -1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + 4e-4 * np.eye(6), e)
        q = np.clip(q + np.clip(dq, -0.3, 0.3), LO, HI)
    e = err6(fk(q), Tt)
    return q, float(np.linalg.norm(e[:3]))


class ArmIK:
    """the xArm's angles for where the simulation has the hand (warm-started from the last ones, so the arm moves
    smoothly)"""

    def __init__(self):
        self.q = SEEDS[0].copy()

    def solve(self, hand_pos, hand_R):
        Tt = np.eye(4)
        Tt[:3, :3] = hand_R @ R_FH.T
        Tt[:3, 3] = hand_pos - Tt[:3, :3] @ P_FH
        q, e = ik_from(self.q, Tt)
        if e > 0.003:
            for s in SEEDS:
                q2, e2 = ik_from(s, Tt, 60)
                if e2 < e:
                    q, e = q2, e2
        self.q = q
        return q, e


# ── the cell for the 3D scene view (esasim.scene/2) ──────────────────────────────────────────────────────────────
def scene_file(mjm, conveyor):
    """the cell as the 3D scene view draws it (models/cell.scene.json, in metres, its ground at 0: the cell raised by
    the pedestal's height): the arm and the objects (their joints from the telemetry channel cell), the conveyor's belt
    (its texture scrolled by how far the belt has run), the bin, the pedestal, the camera on its pole; the run's events
    at the top right. Without the conveyor's 3D file, the belt and its frame are boxes"""
    import mujoco
    d = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, d)

    def up(p):
        return [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]) - FLOOR_Z, 4)]
    models = [{"id": "floor", "model": "models/floor.glb", "up": "z", "position": [0, 0, 0]},
              {"id": "arm", "model": "models/%s.robot.json.gz" % ARM, "position": up((S.BASE_POS[0], S.BASE_POS[1], S.BASE_POS[2])),
               "rotation": [0, 0, round(math.degrees(S.BASE_YAW), 3)], "joints": "@cell.arm", "angle_units": "rad"},
              {"id": "objects", "model": "models/%s.robot.json.gz" % OBJS, "position": up((0, 0, 0)), "joints": "@cell.objects", "angle_units": "rad"}]
    boxes = [("bin_floor", "#2f6db5"), ("bin_w1", "#3a7fd0"), ("bin_w2", "#3a7fd0"), ("bin_w3", "#3a7fd0"), ("bin_w4", "#3a7fd0"), ("bin_stand", "#4a4f57")]
    if conveyor and CONVEYOR.get("belt_glb"):
        models.append({"id": "belt", "model": "models/conveyor_belt.glb", "up": "z", "position": up((0, 0, 0)),
                       "materials": {"belt": {"scroll": [{"expr": "@cell.travel / %.6f" % CONVEYOR["belt_period"]}, 0]}}})
    if conveyor and CONVEYOR.get("frame_glb"):
        models.append({"id": "frame", "model": "models/conveyor_frame.glb", "up": "z", "position": up((0, 0, 0))})
    elif not conveyor:
        boxes = [("belt_frame", "#5a6068"), ("rail_l", "#9aa1aa"), ("rail_r", "#9aa1aa")] + boxes
        models.append({"id": "belt", "shape": "box", "position": up((S.BELT_X0, S.BELT_CY, -0.012)), "size": [round(CONVEYOR_LEN, 4), round(S.BELT_W, 4), 0.024], "color": "#1d1f23"})
    for nm, col in boxes:
        g = mjm.geom(nm).id
        models.append({"id": nm, "shape": "box", "position": up(d.geom_xpos[g]), "size": [round(float(x) * 2, 4) for x in mjm.geom_size[g]], "color": col})
    models.append({"id": "pedestal", "shape": "box", "position": up((S.BASE_POS[0], S.BASE_POS[1], (FLOOR_Z + S.BASE_POS[2]) / 2)), "size": [0.18, 0.18, round(S.BASE_POS[2] - FLOOR_Z, 4)], "color": "#3a3f47"})
    cp = d.cam_xpos[mjm.camera("cam").id]
    if CAMERA:            # (the security camera, its head turned as the simulated camera looks, on its pole)
        px, py = (round(float(x), 4) for x in CAMERA["pole_xy"])
        for nm in ("camera_mount", "camera_yoke", "camera_head"):
            models.append({"id": nm, "model": "models/%s.glb" % nm, "up": "z", "position": up(cp)})
        models.append({"id": "camera_pole", "model": "models/camera_pole.glb", "up": "z", "position": [px, py, POLE_BASE[1]]})
        models.append({"id": "camera_base", "model": "models/camera_base.glb", "up": "z", "position": [px, py, 0]})
    else:
        models.append({"id": "camera", "shape": "box", "position": up(cp), "size": [0.07, 0.07, 0.06], "color": "#20242c"})
        models.append({"id": "camera_pole", "shape": "cylinder", "radius": 0.012, "height": round(float(cp[2]) - FLOOR_Z, 4),
                       "position": up((cp[0], cp[1], (float(cp[2]) + FLOOR_Z) / 2)), "color": "#8e959f"})
    c = ((S.BASE_POS[0] + S.BELT_X0) / 2, (S.BASE_POS[1] + S.BELT_CY) / 2, 0.0)
    return {"format": "esasim.scene/2", "title": "Conveyor grasping", "units": "m", "up": "z",
            "renderer": {"bloom": {"strength": 0.35, "radius": 0.5, "threshold": 0.85}},     # (the highlights glow a little)
            "data": {"delay": 1.5, "smooth": 0.1, "events": "events"},
            # (a black space round the cell, the sun its one light: its shadow offsets small, so that the frame's channels
            # and the gaps between the parts are in shade; it covers the cell's 5 m round the camera's target)
            "environment": {"sky": "space", "ground": {"type": "none"}},
            "lights": [{"type": "sun", "intensity": 3.2, "color": "#fff3e2", "elevation": 55, "azimuth": 70, "bias": -0.0004, "normal_bias": 0.004, "extent": 2.5}],
            "models": models,
            # (the sounds: the belt's motor all along; the servos and the fingers rubbing on the belt as loud as the cell
            # says (their missing values silent); a hit each time an object lands on the belt or in the bin)
            "sounds": [{"id": "belt_motor", "sound": "models/belt_hum.wav", "volume": {"expr": "0.05 * clamp(@cell.belt_on or 0, 0, 1)"}},
                       {"id": "servos", "sound": "models/servo.wav", "volume": {"expr": "clamp((@cell.servo or 0) * 0.25, 0, 0.15)"}},
                       {"id": "rub", "sound": "models/rub.wav", "volume": {"expr": "0.35 * (@cell.rub or 0)"}},
                       {"id": "drop_belt", "sound": "models/drop_belt.wav", "on": {"expr": "(@cell.drop_belt or 0) > 0"}, "volume": 0.55},
                       {"id": "drop_bin", "sound": "models/drop_bin.wav", "on": {"expr": "(@cell.drop_bin or 0) > 0"}, "volume": 0.8}],
            "cameras": [{"id": "cell", "type": "orbit", "position": up((c[0] + 1.6, c[1] - 1.9, 1.1)), "look_at": up(c)}], "start": "cell",
            "overlay": [{"type": "events", "at": "top-right", "count": 4}]}


class Pose3D:
    """turns a cell of the simulation into joint items for the 3D view"""

    def __init__(self, env):
        mjm = env.mjm
        self.env = env
        self.hand = mjm.body("hand").id
        import mujoco
        hb = self.hand
        self.fq, self.fq_slots = [], []          # (every body under the hand in order: its joint, or -1 if it is fixed)
        for b in range(mjm.nbody):
            if b != hb and _under(mjm, b, hb):
                if mjm.body_jntnum[b] > 0:
                    self.fq_slots.append(len(self.fq))
                    self.fq.append(int(mjm.jnt_qposadr[mjm.body_jntadr[b]]))
                else:
                    self.fq_slots.append(-1)
        self.fq_t = env.t.as_tensor(self.fq, device=env.dev)
        self.nobj = len(env.info)
        self.err = 0.0
        self.n_sent = 0
        self.last_obj, self.last_eul = None, None
        self.n_q = None
        self.prev = None                     # (the last frame's step, angles, object and its height: for the sounds)
        self.tsite = env.t.as_tensor([int(mjm.sensor_objid[mjm.sensor("t_" + nm).id]) for nm in S.TOUCH_SITES], device=env.dev)

    def snap(self, i=0):
        """what the 3D view needs of cell i, now (kept to be turned into joint items later, off the learning's way)"""
        env, sim = self.env, self.env.sim
        return (sim.qpos[i, env.qh].float().cpu().numpy().astype(float), env.touches()[i].cpu().numpy().astype(float),
                sim.qpos[i, self.fq_t].float().cpu().numpy().astype(float), int(env.obj[i]),
                sim.xpos[i, env.ob].float().cpu().numpy().astype(float), sim.xquat[i, env.ob].float().cpu().numpy().astype(float),
                -float(env.belt_travel[i]), int(env.k), float(sim.site_xpos[i, self.tsite, 2].min()),
                float(sim.site_xpos[i, env.gsite, 0]), float(sim.site_xpos[i, env.gsite, 1]))

    def snap_many(self, cells):
        """snap() for several cells, read from the simulation in one go"""
        env, sim = self.env, self.env.sim
        ix = env.t.as_tensor(cells, device=env.dev)
        q = sim.qpos[ix][:, env.qh].float().cpu().numpy().astype(float)
        f = env.touches()[ix].cpu().numpy().astype(float)
        fq = sim.qpos[ix][:, self.fq_t].float().cpu().numpy().astype(float)
        ob = env.obj[ix].tolist()
        op = sim.xpos[ix, env.ob].float().cpu().numpy().astype(float)
        oq = sim.xquat[ix, env.ob].float().cpu().numpy().astype(float)
        bt = (-env.belt_travel[ix].float()).tolist()
        tz = sim.site_xpos[ix][:, self.tsite, 2].min(1).values.tolist()
        hp = sim.site_xpos[ix, env.gsite, :2].float().tolist()
        return {c: (q[k], f[k], fq[k], int(ob[k]), op[k], oq[k], float(bt[k]), int(env.k), float(tz[k]), hp[k][0], hp[k][1]) for k, c in enumerate(cells)}

    def items(self, sn):
        """one item of the channel cell: the arm's joints (its six, the hand fixed, the fingers), the objects' (each on
        its free mount: the one in play where it is, the others under the floor) and how far the belt has run (m)"""
        q, _, fq, o, op, oq, belt = sn[:7]        # (the arm's angles are the simulated arm's own)
        arm = [round(float(a), 4) for a in q] + [0.0] + [0.0 if s < 0 else round(float(fq[s]), 4) for s in self.fq_slots]
        if o != self.last_obj:
            self.last_eul = None
        self.last_obj = o
        r, p, y = self.last_eul = rpy_near(quat_R(oq), self.last_eul)
        objs = [0.0] * (6 * self.nobj)      # (every item complete: the objects not in play at rest, under the floor)
        objs[6 * o:6 * o + 6] = [round(op[0] * 1000, 1), round(op[1] * 1000, 1), round(op[2] * 1000 - PARK_MM, 1), round(y, 4), round(p, 4), round(r, 4)]
        self.n_q = (len(arm), len(objs))
        item = {"arm": arm, "objects": objs, "travel": round(-float(belt), 4)}
        item.update(self.sounds(sn))
        last = getattr(self, "last_item", None)
        # (the belt's motor: on while the belt has run since the item before)
        item["belt_on"] = 1 if last is None or last.get("travel") is None or abs(item["travel"] - last["travel"]) > 1e-5 else 0
        self.last_item = item
        return item

    def idle(self, ctx, travel, running=True):
        """between trials: the cell as it was left, the belt running on (how far it has run, m): the 3D view moves the
        belt's surface between two such items at a steady pace. running False: the belt stands (and its motor is off)"""
        it = getattr(self, "last_item", None)
        if not it:
            return
        it = dict(it, travel=round(float(travel), 4), servo=0.0, rub=0.0, drop_belt=0, drop_bin=0, belt_on=1 if running else 0)
        self.last_item = it
        ctx.telemetry("cell", it)

    def sounds(self, sn):
        """what the cell sounds like at this frame, from it and the one before: servo, how fast the arm and the fingers
        move (0 to 1); rub, how hard the fingertips press on the moving belt (0 to 1); drop_belt and drop_bin, 1 at the
        frame an object lands on the belt or in the bin (it was falling and has stopped)"""
        from sims import CTRL_DT
        out = {"servo": 0.0, "rub": 0.0, "drop_belt": 0, "drop_bin": 0}
        if len(sn) < 11:
            return out
        q, fq, o, op, k, tipz, hx, hy = np.asarray(sn[0]), np.asarray(sn[2]), sn[3], sn[4], sn[7], sn[8], sn[9], sn[10]
        pv, self.prev = self.prev, [k, q, fq, o, float(op[2]), None]
        if abs(hx - S.BELT_X0) < CONVEYOR_LEN / 2 and abs(hy - S.BELT_CY) < S.BELT_W / 2:
            out["rub"] = round(float(np.clip((0.016 - tipz) / 0.008, 0, 1)), 2)
        if pv is None or k <= pv[0] or pv[3] != o or (k - pv[0]) * CTRL_DT > 1.0:
            return out
        dt = (k - pv[0]) * CTRL_DT
        v = float(np.linalg.norm(q - pv[1])) / dt + 0.3 * float(np.abs(fq - pv[2]).mean()) / dt
        out["servo"] = round(min(1.0, v / 1.2), 2)
        vz = (float(op[2]) - pv[4]) / dt
        self.prev[5] = vz
        if pv[5] is not None and -6.0 < pv[5] < -0.3 and vz > -0.08 and op[2] > -0.05:
            in_bin = abs(op[0] - S.BIN_C[0]) < S.BIN_HALF[0] and abs(op[1] - S.BIN_C[1]) < S.BIN_HALF[1]
            out["drop_bin" if in_bin else "drop_belt"] = 1
        return out

    def cut(self, ctx):
        """a break between two episodes: the 3D view eases from one item to the next, so without it the arm and the
        object would glide from where one episode ended to where the next begins. An item with no values in it is not
        eased to or from: the view holds the last pose, then jumps to the next episode's first one"""
        self.last_obj, self.last_eul = None, None
        self.prev = None
        if not self.n_q:
            return
        # (the belt is not cut: it runs on from where it was)
        last = getattr(self, "last_item", None)
        ctx.telemetry("cell", {"arm": [None] * self.n_q[0], "objects": [None] * self.n_q[1], "travel": last.get("travel") if last else None})
        time.sleep(0.03)

    def send(self, ctx, sn):
        self.n_sent += 1
        if sn[1] is not None and self.n_sent % 3 == 1:
            ctx.telemetry("touch", touch_row(sn[1]))
        ctx.telemetry("cell", self.items(sn))


def touch_row(f):
    """what the gripper feels (N) as the gauges show it: each pad and each belt by its name (f1_pad ... f4_belt), each
    finger in all (f1_n ...), the pads and the belts in all, the grip in all, and whether it is holding (a finger of
    each side, finger1 or finger2 against finger3 or finger4, pressing)"""
    f = [max(0.0, float(x)) for x in f]
    row = {n: round(x, 2) for n, x in zip(S.TOUCH_NAMES, f)}
    by = dict(zip(S.TOUCH_NAMES, f))
    fin = {d: by.get(d + "_pad", 0.0) + by.get(d + "_belt", 0.0) for d in S.FINGER_NAMES}
    for d in S.FINGER_NAMES:
        row[d + "_n"] = round(fin[d], 2)
    row["pads_n"] = round(sum(by.get(d + "_pad", 0.0) for d in S.FINGER_NAMES), 2)
    row["belts_n"] = round(sum(by.get(d + "_belt", 0.0) for d in S.FINGER_NAMES), 2)
    row["grip_n"] = round(sum(f), 2)
    row["touching"] = sum(1 for x in fin.values() if x > 0.3)
    row["holding"] = 1 if max(fin["f1"], fin["f2"]) > 0.5 and max(fin["f3"], fin["f4"]) > 0.5 else 0
    return row


class TelemetryBudget:
    """EsaSim keeps the first 20 000 live items of a run and drops the rest without a word: sent as fast as the cell
    moves (two poses, the touch and pictures, 30 a second), the 3D view, the gauges and the charts all stop after
    11 minutes. This takes the place of ctx.telemetry and spreads the run's items over its minutes:
    - the learning curve, the events and the scene always go (they are few), until the very end of the allowance;
    - the live items (the poses, the touch, the camera's pictures) share the rest, evenly over the run: whole
      episodes are bought before they are played (afford), so what is shown is shown smoothly, and the view waits
      between them rather than stuttering through all of them"""
    CAP = 20000
    LIVE = ("cell", "touch", "camera_picture")

    def __init__(self, send, seconds, cap=19400, reserve=3000, log=None):
        import threading
        self.send, self.cap, self.reserve, self.log = send, cap, reserve, log
        self.t0, self.seconds = time.time(), max(120.0, float(seconds))
        self.used, self.live_used, self.pool, self.dropped = 0, 0, 0, 0
        self.lock = threading.Lock()

    def _allowance(self):
        frac = min(1.0, (time.time() - self.t0) / self.seconds)
        return (self.cap - self.reserve) * frac + 400 - self.live_used        # (400: the first episode at once)

    def afford(self, n):
        """n live items for an episode about to be played: True and kept for it, or False (not yet: try later)"""
        with self.lock:
            if self._allowance() >= n and self.used + n <= self.cap - 300:
                self.pool += n
                self.live_used += n
                return True
            return False

    def settle(self):
        """the episode is over: what it did not use goes back"""
        with self.lock:
            self.live_used -= self.pool
            self.pool = 0

    def __call__(self, channel, data):
        with self.lock:
            if self.used >= self.cap:
                return
            if channel in self.LIVE:
                if self.pool > 0:
                    self.pool -= 1
                elif self._allowance() >= 1 and self.used < self.cap - 300:
                    self.live_used += 1
                else:
                    self.dropped += 1
                    return
            self.used += 1
        self.send(channel, data)


def budget_telemetry(ctx, seconds):
    """ctx.telemetry from now on within EsaSim's 20 000 items of a run (see TelemetryBudget)"""
    b = TelemetryBudget(ctx.telemetry, seconds, log=ctx.log)
    try:
        ctx.telemetry = b
    except Exception:      # noqa: BLE001
        pass
    return b


def afford(ctx, n):
    """(the live cell, the replays) may an episode of about n live items be shown now?"""
    f = getattr(ctx.telemetry, "afford", None)
    return True if f is None else f(n)


def settle(ctx):
    f = getattr(ctx.telemetry, "settle", None)
    if f is not None:
        f()


class Replayer:
    """plays the episodes of one cell in the 3D view in real time, on a thread of its own (learning goes on meanwhile)"""

    def __init__(self, ctx, pose, dt):
        import queue
        import threading
        self.ctx, self.pose, self.dt = ctx, pose, dt
        self.q = queue.Queue(maxsize=64)
        self.alive = True
        self.playing = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def idle(self):
        """nothing playing nor waiting: the next episode can be shown at once"""
        return not self.playing and self.q.empty()

    def waiting(self):
        """episodes in the queue, not yet shown"""
        return self.q.qsize()

    def play(self, frames, text=None, picture=None):
        try:
            self.q.put_nowait((frames, text, picture))
        except Exception:          # noqa: BLE001  (busy: this one is skipped)
            pass

    def _run(self):
        import time
        while self.alive:
            try:
                frames, text, picture = self.q.get(timeout=0.5)
            except Exception:      # noqa: BLE001
                continue
            if not afford(self.ctx, int(len(frames) * 2.6) + 6):
                continue            # (the run's live items would run out: this episode is not shown)
            self.playing = True
            try:
                if text:
                    self.ctx.telemetry("events", {"text": text})
                if picture:
                    self.ctx.telemetry("camera_picture", {"image": picture})
                self.pose.cut(self.ctx)
                t0 = time.time()
                for k, sn in enumerate(frames):
                    if not self.alive:
                        break
                    pic = None
                    if len(sn) == 2:            # (a frame with the camera's picture of that moment)
                        sn, pic = sn
                    self.pose.send(self.ctx, sn)
                    if pic is not None:
                        self.ctx.telemetry("camera_picture", {"image": rgb_png(pic)})
                    lag = t0 + (k + 1) * self.dt - time.time()
                    if lag > 0:
                        time.sleep(lag)
            except Exception as e:  # noqa: BLE001
                self.ctx.log("3D view: %s" % e)
            finally:
                settle(self.ctx)
                time.sleep(0.4)     # (a breath between episodes)
                self.playing = False

    def stop(self):
        self.alive = False


def rgb_png(pic):
    """a camera picture kept with a replay (rgb (h, w, 3) uint8, its background mask, and maybe (scale, lines): the
    lines to draw over it at that scale) as a PNG, enlarged (twice, or to the lines' scale)"""
    rgb, bg = pic[0], pic[1]
    lines = pic[2] if len(pic) > 2 else None
    k = 2 if lines is None else int(lines[0])
    rgb = np.where(bg[..., None], np.array([28, 30, 34], np.uint8), rgb)
    rgb = np.ascontiguousarray(np.repeat(np.repeat(rgb, k, 0), k, 1))
    for ln in (lines[1] if lines else ()):
        draw_line(rgb, *ln)
    return png_rgb(rgb)


def draw_line(img, a, b, colour, width=1):
    """a line from a to b ((column, row), in pixels; None: not drawn) on an (h, w, 3) uint8 picture"""
    if a is None or b is None:
        return
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
    t = np.linspace(0, 1, max(2, n * 2))
    cs = np.round(a[0] + (b[0] - a[0]) * t).astype(int)
    rs = np.round(a[1] + (b[1] - a[1]) * t).astype(int)
    h, w = img.shape[:2]
    for dr in range(-width + 1, width):
        for dc in range(-width + 1, width):
            rr, cc = rs + dr, cs + dc
            ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            img[rr[ok], cc[ok]] = colour


def png_rgb(rgb):
    """an (h, w, 3) uint8 picture as a PNG data URL"""
    import base64
    import struct
    import zlib
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(t, data):
        c = struct.pack(">I", len(data)) + t + data
        return c + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()
'''
_SOURCES['ppo_part'] = r'''import math


class Norm:
    """running mean and variance of what goes into a network"""

    def __init__(self, torch, n, dev):
        self.t = torch
        self.mean = torch.zeros(n, device=dev)
        self.var = torch.ones(n, device=dev)
        self.count = torch.full((n,), 1e-4, device=dev)          # (one count per input: new inputs learn their scale fast)

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-2)).clamp(-5.0, 5.0)     # (what never changes stays near 0)

    def state(self):
        return {"mean": self.mean.cpu(), "var": self.var.cpu(), "count": self.count.cpu()}

    def load(self, st, dev):
        torch = self.t
        n = self.mean.shape[0]
        m, v, c = st["mean"].to(dev), st["var"].to(dev), st["count"]
        c = c.to(dev) if torch.is_tensor(c) else torch.full((m.shape[0],), float(c), device=dev)
        k = m.shape[0]               # (a policy with fewer inputs: the new ones start unscaled, with no count)
        self.mean[:k], self.var[:k], self.count[:k] = m, v, c
        if k < n:
            self.mean[k:], self.var[k:], self.count[k:] = 0.0, 1.0, 1e-4


def mlp(nn, i, sizes, o):
    layers, d = [], i
    for h in sizes:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def make_ac(torch, obs, priv, act, hidden=(512, 256, 128)):
    import torch.nn as nn

    class AC(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = mlp(nn, obs, hidden, act)
            self.critic = mlp(nn, priv, hidden, 1)
            self.log_std = nn.Parameter(torch.full((act,), math.log(0.35)))    # exploration: the hand's and fingers' moves jitter by a third of their step at first
            with torch.no_grad():     # a new policy starts by keeping still (its last layer near zero)
                self.actor[-1].weight.mul_(0.01)
                self.actor[-1].bias.zero_()
    return AC()


class PPO:
    def __init__(self, torch, dev, n_env, obs, priv, act, horizon=24, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=5,
                 minibatches=4, entropy=0.001, desired_kl=0.01, schedule="fixed"):
        self.t, self.dev = torch, dev
        self.ac = make_ac(torch, obs, priv, act).to(dev)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=lr)
        self.lr = lr
        self.on = Norm(torch, obs, dev)
        self.pn = Norm(torch, priv, dev)
        self.n, self.T, self.obs_dim, self.priv_dim, self.act_dim = n_env, horizon, obs, priv, act
        self.gamma, self.lam, self.clip, self.epochs, self.mb, self.ent, self.kl_want = gamma, lam, clip, epochs, minibatches, entropy, desired_kl
        self.schedule = schedule
        self.lr_max = 1e-3            # (the adaptive step never beyond this: larger steps undid what had been learned)
        T, n = horizon, n_env
        z = lambda *s: torch.zeros(*s, device=dev)   # noqa: E731
        self.b_obs, self.b_priv, self.b_act = z(T, n, obs), z(T, n, priv), z(T, n, act)
        self.b_lp, self.b_val, self.b_rew, self.b_done, self.b_mu = z(T, n), z(T, n), z(T, n), z(T, n), z(T, n, act)

    def act(self, obs, priv, t=None, deterministic=False):
        torch = self.t
        with torch.no_grad():
            x = self.on(obs)
            mu = self.ac.actor(x)
            if deterministic:
                return mu
            std = self.ac.log_std.exp()
            a = mu + std * torch.randn_like(mu)
            if t is not None:
                v = self.ac.critic(self.pn(priv)).squeeze(-1)
                lp = (-0.5 * ((a - mu) / std) ** 2 - self.ac.log_std - 0.9189385).sum(-1)
                self.b_obs[t], self.b_priv[t], self.b_act[t], self.b_lp[t], self.b_val[t], self.b_mu[t] = obs, priv, a, lp, v, mu
            return a

    def record(self, t, rew, done, timeout, priv_next):
        """the reward of step t; an episode cut by the clock is worth what the critic says of where it stopped"""
        torch = self.t
        with torch.no_grad():
            if bool(timeout.any()):
                v_next = self.ac.critic(self.pn(priv_next)).squeeze(-1)
                rew = rew + self.gamma * v_next * timeout.float()
            self.b_rew[t], self.b_done[t] = torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0), done.float()

    def update(self, priv_last, critic_only=False):
        """one learning step on the batch gathered (critic_only: the policy holds still while the critic learns new ground)"""
        torch = self.t
        T, n = self.T, self.n
        with torch.no_grad():
            last_v = self.ac.critic(self.pn(priv_last)).squeeze(-1)
            adv = torch.zeros_like(self.b_rew)
            gae = torch.zeros(n, device=self.dev)
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else self.b_val[t + 1]
                nonterm = 1.0 - self.b_done[t]
                delta = self.b_rew[t] + self.gamma * nv * nonterm - self.b_val[t]
                gae = delta + self.gamma * self.lam * nonterm * gae
                adv[t] = gae
            ret = adv + self.b_val
        N = T * n
        obs, priv, act = self.b_obs.reshape(N, -1), self.b_priv.reshape(N, -1), self.b_act.reshape(N, -1)
        lp_old, val_old, mu_old = self.b_lp.reshape(N), self.b_val.reshape(N), self.b_mu.reshape(N, -1)
        adv, ret = adv.reshape(N), ret.reshape(N)
        xo, xp = self.on(obs), self.pn(priv)
        size = N // self.mb
        stats = {"kl": 0.0, "vloss": 0.0, "ploss": 0.0}
        std_old = self.ac.log_std.detach().exp()
        stop, stop_ok = False, True
        for _ in range(self.epochs):
            if stop:
                break
            perm = torch.randperm(N, device=self.dev)
            for i in range(self.mb):
                idx = perm[i * size:(i + 1) * size]
                mu = self.ac.actor(xo[idx])
                ls = self.ac.log_std
                std = ls.exp()
                v = self.ac.critic(xp[idx]).squeeze(-1)
                # how far the policy has moved from the one that gathered this batch (KL)
                with torch.no_grad():
                    kl = (torch.log(std / std_old) + (std_old ** 2 + (mu_old[idx] - mu) ** 2) / (2 * std ** 2) - 0.5).sum(-1).mean()
                    if self.schedule == "adaptive":          # the step size follows it
                        if kl > 2 * self.kl_want:
                            self.lr = max(1e-5, self.lr / 1.5)
                        elif 0 < kl < self.kl_want / 2:
                            self.lr = min(getattr(self, "lr_max", 1e-2), self.lr * 1.5)
                        for g in self.opt.param_groups:
                            g["lr"] = self.lr
                if kl > 4 * self.kl_want and stop_ok and not critic_only:
                    stop = True                                 # moved far enough on this batch: no more steps on it
                    break
                a_ = adv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                nlp = (-0.5 * ((act[idx] - mu) / std) ** 2 - ls - 0.9189385).sum(-1)
                ratio = (nlp - lp_old[idx]).exp()
                pl = -torch.min(ratio * a_, ratio.clamp(1 - self.clip, 1 + self.clip) * a_).mean()
                vc = val_old[idx] + (v - val_old[idx]).clamp(-self.clip, self.clip)
                vl = torch.max((v - ret[idx]) ** 2, (vc - ret[idx]) ** 2).mean()
                ent = (ls + 1.4189385).sum()
                loss = vl if critic_only else pl + 1.0 * vl - self.ent * ent
                bc = getattr(self, "bc", None)
                if bc is not None and not critic_only and getattr(self, "bc_coef", 0) > 0.01:
                    # (after learning from demonstrations: a term that keeps the policy near them, fading update by update)
                    jb = torch.randint(len(bc[0]), (4096,))
                    ob, ab = bc[0][jb].to(self.dev).float(), bc[1][jb].to(self.dev).float()
                    loss = loss + self.bc_coef * ((self.ac.actor(self.on(ob)) - ab) ** 2).mean()
                if not bool(torch.isfinite(loss)):
                    continue                                    # (a batch with a broken number in it: skipped, the networks stay sound)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ac.parameters(), 1.0)
                self.opt.step()
                stats["kl"], stats["vloss"], stats["ploss"] = float(kl), float(vl.detach()), float(pl.detach())
        if getattr(self, "bc", None) is not None and not critic_only:
            self.bc_coef = max(1.0, getattr(self, "bc_coef", 1.0) * 0.998)
            self.lr = min(self.lr, getattr(self, "lr_max", 1e-3))
            for g in self.opt.param_groups:
                g["lr"] = self.lr
        with torch.no_grad():     # (the input scaling follows what it sees, after the update that used the old one)
            if not getattr(self, "on_frozen", False):
                self.on.update(obs)
            self.pn.update(priv)
        stats["std"] = float(self.ac.log_std.detach().exp().mean())
        stats["lr"] = self.lr
        return stats

    def state(self):
        return {"ac": self.ac.state_dict(), "obs_norm": self.on.state(), "priv_norm": self.pn.state(), "lr": self.lr, "opt": self.opt.state_dict()}

    def load(self, st):
        sd = st["ac"]
        same = sd["actor.0.weight"].shape[1] == self.obs_dim and sd["critic.0.weight"].shape[1] == self.priv_dim
        self.ac.load_state_dict(widen(self.t, sd, self.obs_dim, self.priv_dim))
        self.on.load(st["obs_norm"], self.dev)
        self.pn.load(st["priv_norm"], self.dev)
        self.lr = min(float(st.get("lr") or self.lr), 3e-4)
        # the optimizer's running moments too, when the network is the same shape: training carries on where it was
        if same and st.get("opt"):
            try:
                self.opt.load_state_dict(st["opt"])
            except Exception:      # noqa: BLE001
                pass


def widen(torch, sd, obs, priv):
    """a policy's weights for more inputs than it had: the new inputs' weights start at zero (it acts as before)"""
    sd = dict(sd)
    for key, want in (("actor.0.weight", obs), ("critic.0.weight", priv)):
        w = sd[key]
        if w.shape[1] < want:
            sd[key] = torch.cat([w, torch.zeros(w.shape[0], want - w.shape[1], dtype=w.dtype, device=w.device)], 1)
    return sd



def chunks(rows, budget=40000):
    """the frames in pieces small enough for a telemetry item (at most 60 KB each)"""
    import json
    per = max(1, len(json.dumps(rows[0]))) * 1.15 if rows else 1
    size = max(10, int(budget / per))
    for i in range(0, len(rows), size):
        yield i // size, rows[i:i + size], i + size >= len(rows)


def policy_stamp(path, name):
    """when a policy was made: the date in its name (grasp_reach_20261119_1926_64.pt), else its file's time"""
    import os
    import re
    import time
    m = re.search(r"(\d{8})_(\d{4})", str(name))
    if m:
        try:
            return time.mktime(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M"))
        except ValueError:
            pass
    return os.path.getmtime(path)
'''
_SOURCES['train'] = r'''# ── the modes: learn to see, learn to reach / grasp / place, and the test with new objects ─────────────────────────
import base64
import collections
import csv
import glob
import json
import math
import os
import shutil
import time

import numpy as np

import scene as S
from sims import CTRL_DT, make_sim
from grasp_env import ACT_DIM, OBS_DIM, PRIV_DIM, STAGES, DROP, GraspEnv, make_seenet, see_loss
from ppo_part import PPO, chunks, make_ac, Norm, policy_stamp, widen
import viz

# (the UR5e with the IntelliMan gripper: its own formats, so that the networks the xArm with the five-fingered hand
# left on the same machines, its camera network included, are never carried on from here)
FORMAT = "esasim.intelliman-policy/1"
SEE_FORMAT = "esasim.intelliman-see/1"     # (the network finds the object's pixels, then its box)
VIEW = "esasim.grasp/1"
SHOW_CELLS = 32                   # cells recorded for the 3D view's replays (each one is recorded at every step: more of them slow the learning)
REPLAY_QUEUE = 40                 # episodes waiting their turn in the 3D view (they come in bursts: the cells advance together)

STAGE_NAME = {"reach": "Reach", "grasp": "Grasp", "place": "Place"}


def object_item(env, i):
    o = env.info[int(env.obj[i])]
    parts = []
    for pt in o["parts"]:
        t, size, pos, eul = (pt["type"], pt["size"], pt["pos"], pt["euler"]) if isinstance(pt, dict) else pt
        parts.append({"t": t, "s": [round(float(x), 5) for x in size], "p": [round(float(x), 5) for x in pos],
                      "q": [round(float(x), 6) for x in S.part_quat(eul)]})
    return {"key": o["key"], "label": o["label"], "test": bool(o["test"]), "rgba": [round(float(x), 3) for x in o["rgba"]], "parts": parts}


PIC_EVERY = 12                    # steps between the camera pictures kept with a replay (0.5 s)


def camera_pics(env, n):
    """the camera's pictures of cells 0..n-1 now, as the network sees them (rgb uint8, background mask), for replays"""
    img = env.last_img[:n]
    rgb = (img[:, 3:6].clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    bg = (env.last_seg[:n] < 0)
    bg = (bg[..., 0] if bg.dim() == 4 else bg).cpu().numpy()
    try:                   # (with the lines to draw over each when it is shown: kept small, drawn then)
        lines = overlay_lines(env, list(range(n)))
        return [(rgb[i], bg[i], (PIC_SCALE, lines[i])) for i in range(n)]
    except Exception:      # noqa: BLE001
        return [(rgb[i], bg[i]) for i in range(n)]


PIC_SCALE = 3                     # (the camera's picture shown three times finer than the network's, the lines drawn on it)
HI_W, HI_H = S.CAM_W * PIC_SCALE, S.CAM_H * PIC_SCALE


def _cam_geometry(env):
    """(once per cell set) the camera's place and turn, for drawing points of the cell onto its picture"""
    if getattr(env, "_cam_geo", None) is None:
        import mujoco
        dd = mujoco.MjData(env.mjm)
        mujoco.mj_forward(env.mjm, dd)
        cid = env.mjm.camera("cam").id
        fy = 0.5 * S.CAM_H / math.tan(math.radians(S.CAM_FOVY) / 2)
        sid = {nm: env.mjm.site(nm).id for nm in ("thumb_tip", "index_tip", "middle_tip")}
        env._cam_geo = (np.array(dd.cam_xpos[cid]), np.array(dd.cam_xmat[cid]).reshape(3, 3), fy, sid)
    return env._cam_geo


def _to_pixel(env, p):
    """a point of the cell (m) -> (column, row) on the picture shown (None: behind the camera)"""
    pos, R, fy, _ = _cam_geometry(env)
    c = R.T @ (np.asarray(p, float) - pos)
    if c[2] > -1e-3:
        return None
    col = (c[0] / -c[2]) * fy + S.CAM_W / 2 - 0.5
    row = -(c[1] / -c[2]) * fy + S.CAM_H / 2 - 0.5
    return (col + 0.5) * PIC_SCALE - 0.5, (row + 0.5) * PIC_SCALE - 0.5


def hires_rgb(env, i):
    """the camera's picture of cell i drawn again, PIC_SCALE times finer than the network's (HI_W x HI_H), with the same
    colours and shading: only for whoever watches (the network keeps its own picture). The camera's rays are cast on the
    CPU against the cell as it is now, in the model of the object in it"""
    import mujoco
    from sims import CAM_GROUPS
    if getattr(env, "_hi", None) is None:
        fy = 0.5 * HI_H / math.tan(math.radians(S.CAM_FOVY) / 2)
        X, Y = np.meshgrid((np.arange(HI_W) + 0.5 - HI_W / 2) / fy, -(np.arange(HI_H) + 0.5 - HI_H / 2) / fy)
        d = np.stack([X, Y, -np.ones_like(X)], -1).reshape(-1, 3)
        env._hi = {"dirs": d / np.linalg.norm(d, axis=1, keepdims=True), "data": {}}
    o = int(env.obj[i])
    m = env.models[o]
    d = env._hi["data"].get(o)
    if d is None:
        d = env._hi["data"][o] = mujoco.MjData(m)
    d.qpos[:] = env.sim.qpos[i].double().cpu().numpy()
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    cid = m.camera("cam").id
    pnt = d.cam_xpos[cid].copy()
    dirs = env._hi["dirs"] @ d.cam_xmat[cid].reshape(3, 3).T
    nr = len(dirs)
    dist, gid = np.zeros(nr), np.zeros(nr, np.int32)
    mujoco.mj_multiRay(m, d, pnt, dirs.reshape(-1).copy(), CAM_GROUPS, 1, -1, gid, dist, None, nr, 10.0)
    hit = gid >= 0
    P = (pnt + dirs * np.where(hit, dist, 0.0)[:, None]).reshape(HI_H, HI_W, 3)
    rgba = env.rgba[i].float().cpu().numpy()
    if rgba.shape[0] != m.ngeom:
        rgba = np.array(m.geom_rgba)
    col = rgba[np.clip(gid, 0, None), :3].reshape(HI_H, HI_W, 3)
    gx, gy = np.zeros_like(P), np.zeros_like(P)        # (shaded by the surface's slope, lit from above: as the network's)
    gx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    gy[1:-1] = P[2:] - P[:-2]
    nrm = np.cross(gx, gy)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
    col = col * (0.45 + 0.55 * np.abs(nrm[..., 2]))[..., None]
    rgb = (np.clip(col, 0, 1) * 255).astype(np.uint8)
    rgb[~hit.reshape(HI_H, HI_W)] = (28, 30, 34)
    return np.ascontiguousarray(rgb)


def camera_png(env, i):
    """the camera's picture of cell i (its colours, shaded), as a PNG for the camera view: drawn finer than the network's
    own (hires_rgb), or else the network's own enlarged; with the lines of draw_grasp_overlay over it"""
    rgb = None
    if not getattr(env, "_hi_off", False):
        try:
            rgb = hires_rgb(env, i)
        except Exception as e:      # noqa: BLE001  (the network's own picture, enlarged)
            env._hi_off = True
            env.log("Camera view: the finer picture could not be drawn (%s); the network's own is shown, enlarged." % e)
    if rgb is None:
        img = env.last_img[i]
        rgb = (img[3:6].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        seg = env.last_seg[i].cpu().numpy()
        rgb = np.where((seg < 0)[..., None], np.array([28, 30, 34], np.uint8), rgb)
        rgb = np.ascontiguousarray(np.repeat(np.repeat(rgb, PIC_SCALE, 0), PIC_SCALE, 1))
    try:
        draw_grasp_overlay(rgb, env, i)
    except Exception:          # noqa: BLE001  (a picture without its lines rather than none)
        pass
    return viz.png_rgb(rgb)


def draw_grasp_overlay(img, env, i):
    """over the camera's picture, for whoever watches (the policy never sees it): the object's box as the camera network
    sees it (yellow) and its long axis (orange), and the hand's grasping axis, from the thumb's tip to the middle of the
    index's and the middle finger's tips (cyan). In a good grasp the cyan line crosses the orange one"""
    for ln in overlay_lines(env, [i])[0]:
        viz.draw_line(img, *ln)


def overlay_lines(env, cells):
    """the lines of draw_grasp_overlay for each of the cells now: (from, to, colour, width), in the picture's pixels"""
    C = env.est_c[cells].float().cpu().numpy()
    E = env.est_e[cells].float().cpu().numpy()
    Y = env.est_y[cells].float().cpu().numpy()
    SX = env.sim.site_xpos[cells].float().cpu().numpy()
    return [_cell_lines(env, C[k], E[k], Y[k], SX[k]) for k in range(len(cells))]


def _touch_dots(env, sx, sm, f):
    """the hand's pressure sensors as dots, grey when they feel nothing, yellow to red up to 10 N: drawn only when the
    palm's side of the hand faces the camera (so the palm is never taken for the back of the hand)"""
    pos, _, _, _ = _cam_geometry(env)
    if getattr(env, "_touch_sites", None) is None:
        env._touch_sites = [env.mjm.site(nm).id for nm in S.TOUCH_NAMES]
    ids = env._touch_sites
    p0 = env.mjm.site("palm_1").id
    normal = -sm[p0].reshape(3, 3)[:, 2]                 # (the palm's side: the hand's -z)
    if float(normal @ (pos - sx[p0])) <= 0:
        return []
    out = []
    for k, sid in enumerate(ids):
        px = _to_pixel(env, sx[sid])
        x = min(float(f[k]), 10.0) / 10.0
        col = (150, 150, 150) if f[k] < 0.3 else (255, int(220 * (1 - x)), 0)
        out.append((px, px, col, 3))
    return out


def _cell_lines(env, c, e, y, sx):
    out = []
    psi = 0.5 * math.atan2(float(y[1]), float(y[0]))
    u = np.array([math.cos(psi), math.sin(psi), 0.0])
    v = np.array([-math.sin(psi), math.cos(psi), 0.0])
    top = np.array([c[0], c[1], c[2] + e[2]])
    corners = [top + sa * e[0] * u + sb * e[1] * v for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    px = [_to_pixel(env, p) for p in corners]
    for k in range(4):
        out.append((px[k], px[(k + 1) % 4], (255, 214, 10), 1))
    out.append((_to_pixel(env, top - 1.3 * e[0] * u), _to_pixel(env, top + 1.3 * e[0] * u), (255, 120, 20), 2))
    _, _, _, sid = _cam_geometry(env)
    th = sx[sid["thumb_tip"]]
    fi = 0.5 * (sx[sid["index_tip"]] + sx[sid["middle_tip"]])
    mid, half = 0.5 * (th + fi), 0.5 * (fi - th)
    out.append((_to_pixel(env, mid - 1.2 * half), _to_pixel(env, mid + 1.2 * half), (40, 220, 255), 2))
    return out


def episode_result(info, i, stage):
    return {"success": bool(info["success"][i]), "fail": bool(info["fail"][i])}


def results_text(stage, ok, fail):
    if ok:
        return {"reach": "reached it", "grasp": "grasped it and held it", "place": "put it in the bin"}[stage]
    return "dropped it or let it go by" if fail else "ran out of time"


# ── the live cell: the policy as it is now, playing in real time while it learns ──────────────────────────────
class LiveCell:
    """one cell of its own, on the CPU, where the policy being learned plays episode after episode in real time (its
    mean action, the hand starting at rest), for the 3D view, the camera's picture and the hand's sensors: the
    thousands of learning cells each advance far slower than real time, so they cannot be watched. After every
    update of the learning its newest weights come here, so what the view shows is the robot as it is now."""

    def __init__(self, ctx, stage, seed, dt):
        import threading
        import torch
        import mujoco
        import cell
        self.ctx, self.stage, self.dt, self.t = ctx, stage, dt, torch
        lib = cell.compile_library(mujoco)
        self.sim, _ = make_sim(lib[0], lib, 1, "CPU", lambda *a: None, cam=True)
        self.env = GraspEnv(torch, self.sim, lib, stage=stage, seed=seed + 7919)
        self.env.assist = 0.0
        see, _ = load_see(ctx, "cpu")
        if see is not None:
            self.env.see = see
        self.ac = make_ac(torch, OBS_DIM, PRIV_DIM, ACT_DIM)
        self.ac.eval()
        self.on = Norm(torch, OBS_DIM, "cpu")
        self.pose = viz.Pose3D(self.env)
        self.lock = threading.Lock()
        self.pending, self.version, self.ready = None, 0, False
        self.alive = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def update(self, algo, it):
        """the learning's newest weights (copied: the learning goes on changing its own)"""
        sd = {k: v.detach().to("cpu", copy=True) for k, v in algo.ac.state_dict().items()}
        st = {k: v.detach().to("cpu", copy=True) for k, v in algo.on.state().items()}
        with self.lock:
            self.pending = (sd, st, it)

    def stop(self):
        self.alive = False

    def _take(self):
        with self.lock:
            p, self.pending = self.pending, None
        if p is not None:
            self.ac.load_state_dict(p[0])
            self.on.load(p[1], "cpu")
            self.version, self.ready = p[2], True

    def _run(self):
        torch, env, sim = self.t, self.env, self.sim
        ep = 0
        while self.alive:
            try:
                self._take()
                if not self.ready:
                    time.sleep(0.2)
                    continue
                # (the episode's live items, at most: a pose every 3 steps (2 items, the touch every 3rd), the pictures)
                cost = int(env.max_steps / 3 * 2.4 + env.max_steps / PIC_EVERY) + 8
                if not viz.afford(self.ctx, cost):
                    self.waited = getattr(self, "waited", 0) + 1
                    time.sleep(1.0)     # (the run's live items are spread over its minutes: the next episode in a moment)
                    continue
                env.reset_all()
                sim.refresh()
                env.perceive()
                obj = object_item(env, 0)
                self.pose.cut(self.ctx)
                ep += 1
                t0, k = time.time(), 0
                cam_err, near, curl_max, lift_max = [], 9.0, 0.0, 0.0
                while self.alive:
                    obs, _ = env.obs()
                    with torch.no_grad():       # (as it acts while it learns: its moves with their spread; the fingers'
                        mu = self.ac.actor(self.on(obs))     # commands add up step by step, and that spread is what closes them)
                        a = mu + self.ac.log_std.exp() * torch.randn_like(mu)
                    _, done, info = env.step(a)
                    k += 1
                    curl_max = max(curl_max, float(env.curl[0].mean()))
                    lift_max = max(lift_max, float(info["lift"][0]))
                    c_true = env.truth()[2]
                    if float(env.est_age[0]) < 1e-6:          # (a camera frame that saw it: how far off its box was)
                        cam_err.append(float((env.est_c[0, :2] - c_true[0, :2]).norm()))
                    g, _ = env.hand_state()
                    near = min(near, float((g[0] - c_true[0]).norm()))
                    if k % 3 == 0:
                        self.pose.send(self.ctx, self.pose.snap(0))
                    if k % PIC_EVERY == 0:
                        self.ctx.telemetry("camera_picture", {"image": camera_png(env, 0)})
                    lag = t0 + k * CTRL_DT - time.time()
                    if lag > 0:
                        time.sleep(lag)
                    if bool(done[0]):
                        ok, fl = bool(info["success"][0]), bool(info["fail"][0])
                        txt = "Live, the policy after %d updates: %s, %s after %.1f s (camera %.1f cm off; hand within %.1f cm; fingers closed up to %.0f%%; lifted up to %.1f cm)" % (
                            self.version, obj["label"], results_text(self.stage, ok, fl), k * CTRL_DT,
                            100 * sum(cam_err) / max(1, len(cam_err)), 100 * near, 100 * curl_max, 100 * lift_max)
                        self.ctx.telemetry("events", {"text": txt})
                        self.ctx.log(txt)
                        self.pose.send(self.ctx, self.pose.snap(0))
                        time.sleep(0.8)          # (a moment to see how it ended)
                        viz.settle(self.ctx)
                        break
            except Exception as e:      # noqa: BLE001
                self.ctx.log("Live cell: %s" % e)
                time.sleep(2.0)


# ── checkpoints to carry on from ────────────────────────────────────────────────────────────────────────────────
def find_files(ctx, port, checkpoint, fmt):
    import torch
    out = []

    def consider(path, name, where):
        try:
            st = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:     # noqa: BLE001
            ctx.log("Skipped %s: %s" % (name, e))
            return
        if st.get("format") != fmt:
            return
        nets = st.get("ac") or st.get("net") or {}
        if any(torch.is_tensor(v) and v.is_floating_point() and not bool(torch.isfinite(v).all()) for v in nets.values()):
            ctx.log("Skipped %s: its network is broken (numbers that are not numbers)." % name)
            return
        out.append({"st": st, "name": str(name), "where": where, "path": path, "stamp": policy_stamp(path, name),
                    "steps": int(st.get("steps") or 0), "stage": st.get("stage")})
    for f in (ctx.inputs.get(port) or []):
        if str(f.name).endswith(".pt"):
            consider(f.path, f.name, "dataset")
    here = os.getcwd()
    jobs = os.path.dirname(os.path.dirname(here))
    if os.path.basename(jobs).lower() == "jobs":
        for pth in sorted(glob.glob(os.path.join(jobs, "*", "*", checkpoint)), key=os.path.getmtime, reverse=True)[:40]:
            if os.path.dirname(os.path.abspath(pth)) == os.path.abspath(here):
                continue
            consider(pth, "the one run #%s left on this machine" % os.path.basename(os.path.dirname(os.path.dirname(pth))), "machine")
    return out


def cell_signature():
    """a short fingerprint of the cell the policies learn in (its geometry, the arm, the hand, the belt, the bin): a
    policy learned in another version of the cell is not carried on from"""
    import hashlib
    keep = S.ARM_MESHES
    S.ARM_MESHES = None         # (whether the camera has the arm's meshes does not change the cell)
    try:
        import grasp_env
        return hashlib.md5((S.scene_xml() + "curl %g" % grasp_env.CURL_RATE).encode()).hexdigest()[:12]
    finally:
        S.ARM_MESHES = keep


def pick_policy(ctx, found, stage):
    """the policy to carry on from for a stage: the furthest stage there is up to this one, but never one older than a
    policy of an earlier stage (a place policy from before the grasp was learned again belongs to the old grasp),
    nor one learned in another version of the cell; among those the newest"""
    order = {s: k for k, s in enumerate(STAGES)}
    sig = cell_signature()
    ok = []
    for f in found:
        if order.get(f["stage"], 9) > order[stage]:
            continue
        cs = f["st"].get("cell")
        if cs != sig:           # (no fingerprint: from before it was recorded, so from an older cell as well)
            ctx.log("Not carrying on from %s: it learned in another version of the cell." % f["name"])
            continue
        ok.append(f)
    # the furthest stage first (a newer policy of an earlier stage no longer throws away one of a later stage), and
    # within it the newest: each run keeps the best snapshot it reached, and the success of runs with other settings
    # (episode length, demonstrations) is not comparable
    cur = list(ok)
    cur.sort(key=lambda f: (order.get(f["stage"], 0), f["stamp"]), reverse=True)
    return cur


def load_see(ctx, dev, need=False):
    import torch
    found = find_files(ctx, "see", "see_checkpoint.pt", SEE_FORMAT)
    found += find_files(ctx, "policy", "see_checkpoint.pt", SEE_FORMAT)
    if not found:
        if need:
            raise RuntimeError("No camera network yet: run Learn to see first.")
        return None, None
    found.sort(key=lambda x: (x["stamp"]), reverse=True)
    pick = found[0]
    net = make_seenet(torch).to(dev)
    net.load_state_dict(pick["st"]["net"])
    net.eval()
    return net, pick


def time_budget(ctx, minutes):
    left = ctx.time_left() if hasattr(ctx, "time_left") else None
    if left is not None and left / 60.0 - 3.0 < minutes:
        cut = max(1.0, left / 60.0 - 3.0)
        ctx.log("The run stops after %.0f minutes (Stop after): learning ends at %.0f minutes, so what it learned is kept." % (left / 60.0, cut))
        return cut
    return minutes


def finish_asked(ctx, ch):
    for m in ctx.messages(ch):
        d = m.get("data") if isinstance(m, dict) else None
        if isinstance(d, dict) and str(d.get("control", "")).lower() in ("finish now", "finish"):
            return True
    return False


def build(ctx, n, stage, cam=True, seed=1, test_objects=False):
    import mujoco
    import cell
    ctx.log("Building the cell: the belt, the bin, the camera, the hand and %d objects (%d to learn with, %d kept for the test)." % (len(S.TRAIN) + len(S.TEST), len(S.TRAIN), len(S.TEST)))
    lib = cell.compile_library(mujoco)
    sim, label = make_sim(lib[0], lib, n, ctx.params.get("accelerator") or "auto", ctx.log, cam=cam)
    env = GraspEnv(__import__("torch"), sim, lib, stage=stage, seed=seed, test_objects=test_objects)
    return lib, sim, label, env


# ── Learn to see ────────────────────────────────────────────────────────────────────────────────────────────────
def see_run(ctx):
    import torch
    p = ctx.params
    n = int(p.get("worlds") or 1024)
    minutes = time_budget(ctx, float(p.get("minutes") or 30))
    seed = int(p.get("seed") or 1)
    ch_bot, ch_train, ch_ctl = p.get("robot_channel") or "robot", p.get("channel") or "train", p.get("control_channel") or "control"
    torch.manual_seed(seed)
    lib, sim, label, env = build(ctx, n, "reach", seed=seed)
    n, dev = sim.n, sim.tdev
    net = make_seenet(torch).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    prev = None if str(p.get("training") or "").lower().startswith("start") else load_see(ctx, dev)[1]
    if prev:
        net.load_state_dict(prev["st"]["net"])
        ctx.log("Continuing from %s." % prev["name"])
    ctx.log("Learning to see on %s: %d cells at once, for up to %.0f minutes. The camera (%dx%d, depth and colour) looks at the belt; "
            "the network learns where the object is, how big, and which way it lies." % (label, n, minutes, S.CAM_W, S.CAM_H))
    pose = viz.Pose3D(env)
    cap = min(16384, 12 * n)
    B_img = torch.zeros(cap, 6, S.CAM_H, S.CAM_W, dtype=torch.float16, device=dev)
    B_c, B_e, B_y, B_s = torch.zeros(cap, 3, device=dev), torch.zeros(cap, 3, device=dev), torch.zeros(cap, 2, device=dev), torch.zeros(cap, dtype=torch.bool, device=dev)
    B_m = torch.zeros(cap, S.CAM_H, S.CAM_W, dtype=torch.bool, device=dev)       # which pixels are the object (the camera's segmentation)
    fill, head = 0, 0
    goal = torch.zeros(n, 3, device=dev)
    env.reset_all()
    curve = open(ctx.output("curve", "see.csv"), "w", newline="", encoding="utf-8")
    cw = csv.writer(curve)
    cw.writerow(["minutes", "iteration", "images", "centre_cm", "size_cm", "yaw_deg", "test_centre_cm", "test_size_cm", "test_yaw_deg", "seen_pct"])
    t0, it, last_tel, best = time.time(), 0, 0.0, 1e9
    test_m = None
    out_path = os.path.join(os.getcwd(), "see_checkpoint.pt")
    seen_total = 0
    player = viz.Replayer(ctx, pose, 2 * CTRL_DT)     # (the cells' hands wandering over their objects, replayed in the 3D view)
    # (several cells recorded at once: each advances slowly while the network learns, so their finished episodes wait
    # in a queue and the view keeps playing one after the other)
    show = list(range(min(SHOW_CELLS, n)))
    recs = {i: [] for i in show}

    def wander():
        """the hand wanders about the object (hiding it, now and then), the fingers open and close"""
        nonlocal goal
        new = (env.steps % 25 == 0)
        if bool(new.any()):
            _, _, c, _, _ = env.truth()
            gg = c + torch.stack([(torch.rand(n, device=dev) - 0.5) * 0.3, (torch.rand(n, device=dev) - 0.5) * 0.3, torch.rand(n, device=dev) * 0.3], -1)
            far = torch.rand(n, device=dev) < 0.3
            gg = torch.where(far[:, None], torch.as_tensor(S.HOME, dtype=torch.float32, device=dev).expand(n, 3), gg)
            goal = torch.where(new[:, None], gg, goal)
        a = torch.zeros(n, ACT_DIM, device=dev)
        a[:, :3] = ((goal - env.tgt_p) / 0.018).clamp(-1, 1)
        a[:, 3:] = torch.randn(n, ACT_DIM - 3, device=dev) * 0.5
        return a

    def evaluate(img, c, e, y, s):
        with torch.no_grad():
            out = []
            for k in range(0, img.shape[0], 256):
                out.append(net(img[k:k + 256].float()))
            cc = torch.cat([o[0] for o in out]); ee = torch.cat([o[1] for o in out]); yy = torch.cat([o[2] for o in out]); ll = torch.cat([o[3] for o in out])
        m = s.float()
        el = ((e[:, 0] - e[:, 1]) / e[:, 0].clamp(min=1e-3)) > 0.3
        ce = float(((cc - c).norm(dim=1) * m).sum() / m.sum().clamp(min=1) * 100)
        se = float(((ee - e).abs().mean(1) * m).sum() / m.sum().clamp(min=1) * 100)
        pa = 0.5 * torch.atan2(yy[:, 1], yy[:, 0]); pb = 0.5 * torch.atan2(y[:, 1], y[:, 0])
        dy = torch.remainder(pa - pb + math.pi / 2, math.pi) - math.pi / 2
        mm = m * el.float()
        ye = float((dy.abs() * mm).sum() / mm.sum().clamp(min=1) * 180 / math.pi)
        acc = float(((torch.sigmoid(ll) > 0.5) == s).float().mean() * 100)
        return ce, se, ye, acc, (cc, ee, yy)

    def save(note, stats):
        torch.save({"format": SEE_FORMAT, "net": net.state_dict(), "note": note, "images": seen_total, "stats": stats,
                    "cam": {"w": S.CAM_W, "h": S.CAM_H, "fovy": S.CAM_FOVY}}, out_path)

    stop = "time"
    stats = {}
    while time.time() - t0 < minutes * 60:
        if finish_asked(ctx, ch_ctl):
            stop = "asked"
            break
        for _ in range(3):
            env.step(wander())
            par = (env.steps[:len(show)] % 2 == 0).tolist()
            sn = pose.snap_many(show)
            for i in show:
                if par[i]:
                    recs[i].append(sn[i])
            dn = env.steps >= 120
            idx = dn.nonzero().flatten()
            if len(idx):
                for i in dn[:len(show)].nonzero().flatten().tolist():
                    if len(recs[i]) > 10 and player.waiting() < REPLAY_QUEUE:
                        player.play(recs[i], "Learning to see (cell %d): the hand moves over a %s while the camera looks" % (i + 1, env.info[int(env.obj[i])]["label"].lower()), camera_png(env, i))
                    recs[i] = []
                env.reset(idx)
                sim.refresh()
        img, objpix = env.perceive()
        _, _, c, e, y = env.truth()
        s = objpix >= 6
        ok_ = torch.isfinite(img).flatten(1).all(1) & torch.isfinite(c).all(1) & torch.isfinite(e).all(1) & torch.isfinite(y).all(1)
        img, c, e, y, s = torch.nan_to_num(img), torch.nan_to_num(c), torch.nan_to_num(e), torch.nan_to_num(y), s & ok_
        k = img.shape[0]
        ids = (torch.arange(k, device=dev) + head) % cap
        B_img[ids] = img.half(); B_c[ids] = c; B_e[ids] = e; B_y[ids] = y; B_s[ids] = s
        B_m[ids] = torch.isin(env.last_seg, torch.as_tensor(env.gs, device=dev))
        head = (head + k) % cap
        fill = min(cap, fill + k)
        seen_total += k
        net.train()
        for _ in range(max(2, min(16, k // 128))):
            j = torch.randint(fill, (256,), device=dev)
            loss, st_ = see_loss(torch, net(B_img[j].float(), mask_out=True), B_c[j], B_e[j], B_y[j], B_s[j], B_m[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        it += 1
        if it % 25 == 0 or time.time() - last_tel > 5:
            ce, se, ye, acc, _ = evaluate(img, c, e, y, s)
            # the objects it never learned on: a look at each of them every so often
            if test_m is None or it % 100 == 0:
                env.pool = env.test_ids
                env.reset_all()
                for _ in range(15):
                    env.step(wander())
                timg, _ = env.perceive()
                _, _, tc, te, ty = env.truth()
                ts = torch.isin(env.last_seg, torch.as_tensor(env.gs, device=dev)).sum((1, 2)) >= 6
                tce, tse, tye, tacc, pred = evaluate(timg, tc, te, ty, ts)
                test_m = (tce, tse, tye)
                # the camera picture of one cell, with what the network made of it
                env.est_c[0], env.est_e[0], env.est_y[0] = pred[0][0], pred[1][0], pred[2][0]
                ctx.telemetry("camera_picture", {"image": camera_png(env, 0)})
                ctx.telemetry("events", {"text": "Unseen object: %s, its centre found within %.1f cm" % (env.info[int(env.obj[0])]["label"], float((pred[0][0] - tc[0]).norm()) * 100)})
                env.pool = env.train_ids
                env.reset_all()
            last_tel = time.time()
            el = (time.time() - t0) / 60
            stats = {"centre_cm": round(ce, 2), "size_cm": round(se, 2), "yaw_deg": round(ye, 1), "test_centre_cm": round(test_m[0], 2),
                     "test_size_cm": round(test_m[1], 2), "test_yaw_deg": round(test_m[2], 1), "seen_pct": round(acc, 1)}
            row = {"iteration": it, "minutes": round(el, 2), "images_k": round(seen_total / 1000, 1), **stats}
            ctx.telemetry(ch_train, row)
            cw.writerow([row["minutes"], it, seen_total, ce, se, ye, test_m[0], test_m[1], test_m[2], acc])
            curve.flush()
            ctx.progress(min(99, 100 * (time.time() - t0) / (minutes * 60)), "centre off by %.1f cm (unseen objects %.1f cm) · %.0f k images" % (ce, test_m[0], seen_total / 1000))
            score = test_m[0] + 0.5 * test_m[1] + 0.05 * test_m[2]
            if score < best and it > 50:
                best = score
                save("best so far", stats)
    curve.close()
    player.stop()
    if not os.path.exists(out_path):
        save("final", stats)
    name = "grasp_see_%s.pt" % time.strftime("%Y%m%d_%H%M")
    shutil.copyfile(out_path, ctx.output("policy", name))
    ctx.log("Camera network written: %s. On objects it never saw: centre off by %.1f cm, size by %.1f cm, long axis by %.0f°." % (name, *(test_m or (0, 0, 0))))
    ctx.log("Done (%s): %d iterations, %.0f thousand images." % ("time is up" if stop == "time" else "finished on request", it, seen_total / 1000))
    return {"test_centre_cm": round(test_m[0], 2) if test_m else None, "images_k": round(seen_total / 1000)}


# ── Learn to reach / grasp / place ──────────────────────────────────────────────────────────────────────────────
CHECK_EVERY = 30                   # (place) updates between checks of the policy without exploration


def learn_run(ctx, stage):
    import torch
    p = ctx.params
    n = int(p.get("worlds") or 2048)
    minutes = time_budget(ctx, float(p.get("minutes") or 60))
    seed = int(p.get("seed") or 1)
    replay_every = float(p.get("replay_every") or 0)     # (at least this many seconds between replays; 0: one after the other)
    ch_bot, ch_train, ch_ctl = p.get("robot_channel") or "robot", p.get("channel") or "train", p.get("control_channel") or "control"
    torch.manual_seed(seed)
    lib, sim, label, env = build(ctx, n, stage, seed=seed)
    n, dev = sim.n, sim.tdev
    t_start = time.time()                 # (long steps before the first update, such as learning from demonstrations, report as they go:
    env.progress = lambda _p, msg: ctx.progress(min(99, 100 * (time.time() - t_start) / (minutes * 60 + 1)), msg)   # the time spent)
    see, sp = load_see(ctx, dev)
    if see is not None:
        env.see = see
        ctx.log("It sees through the camera network (%s)." % sp["name"])
    else:
        ctx.log("No camera network yet (Learn to see): it learns with the object's true box, blurred as a camera would. Run Learn to see first for the real thing.")
    algo = PPO(torch, dev, n, OBS_DIM, PRIV_DIM, ACT_DIM, horizon=32, lr=3e-4, entropy=0.002, schedule="adaptive")
    steps_done, warm = 0, 0
    order = {s: k for k, s in enumerate(STAGES)}
    task = getattr(ctx, "task", None)
    n_tasks = int(getattr(task, "count", 1) or 1)
    t_idx = int(getattr(task, "index", 0) or 0)
    rt = int(float(p.get("round_task") or 0))         # (a round made of several nodes of this block, each its own worker)
    if n_tasks <= 1 and rt > 0:
        n_tasks, t_idx = max(2, rt), rt - 1
    lead = t_idx == 0                                  # (the first task drives the 3D view and the learning curve)
    ch_train = ch_train if lead else "%s_%d" % (ch_train, t_idx)
    found = [] if str(p.get("training") or "").lower().startswith("start") else find_files(ctx, "policy", "policy_checkpoint.pt", FORMAT)
    if n_tasks > 1:        # every task of a parallel round starts from the same policy: the newest given as input
        found = [f for f in found if f["where"] == "dataset"]
    found = pick_policy(ctx, found, stage)
    env.policy_stage = found[0]["stage"] if found else None
    if found:
        pick = found[0]
        st = pick["st"]
        algo.load(st)
        steps_done = int(st.get("steps") or 0)
        if pick["stage"] != stage:
            warm = 20
            with torch.no_grad():
                algo.ac.log_std.fill_(math.log(0.3))
            ctx.log("Starting from the %s policy (%s, %.0f%% success there): its critic first learns what this stage is worth." % (STAGE_NAME[pick["stage"]], pick["name"], float(st.get("score") or 0)))
        else:
            ctx.log("Continuing from %s (%.0f%% success, %.0f million steps)." % (pick["name"], float(st.get("score") or 0), steps_done / 1e6))
    else:
        ctx.log("No policy to carry on from: a new one learns from nothing.")
    ctx.log("Learning to %s on %s: %d cells at once, for up to %.0f minutes%s." % (stage, label, n, minutes,
            (" (task %d of this round: its policy is averaged with the others' when they are done)" % (t_idx + 1)) if n_tasks > 1 else ""))
    steps_start = steps_done
    pose = viz.Pose3D(env)
    live = None
    want_live = str(p.get("live_cell") or "No").lower().startswith("y")
    if lead and want_live:
        try:
            live = LiveCell(ctx, stage, seed, CTRL_DT)
            live.update(algo, 0)
        except Exception as e:      # noqa: BLE001
            ctx.log("No live cell (%s): the 3D view replays episodes of the learning cells instead." % e)
            live = None
    if live is None and lead:
        player = viz.Replayer(ctx, pose, 2 * CTRL_DT)
    else:
        player = viz.Replayer.__new__(viz.Replayer)          # (a silent one: only the first task, without a live cell, shows replays)
        player.play = lambda *a, **k: None
        player.waiting = lambda: 10 ** 6
        player.stop = lambda: None
    env.reset_all()
    env.perceive()
    a_obs, a_priv = env.obs()
    curve = open(ctx.output("curve", "%s.csv" % stage), "w", newline="", encoding="utf-8")
    cw = csv.writer(curve)
    cw.writerow(["minutes", "iteration", "steps", "success_pct", "fail_pct", "episode_s", "reward", "steps_per_s"])
    hist = collections.deque(maxlen=max(300, min(3000, n)))
    per_obj = collections.defaultdict(lambda: collections.deque(maxlen=60))
    t0, last_tel, last_replay, it, best, stop = time.time(), 0.0, -1e9, 0, -1.0, "time"
    out_path = os.path.join(os.getcwd(), "policy_checkpoint.pt")
    # the 3D view replays whole episodes: many cells are recorded at once (with thousands of cells each one advances
    # slowly: a few seconds of its time take a minute or so), and the episodes they finish wait in a queue to be
    # shown one after the other, so that the view keeps playing between the learning's updates
    show = list(range(min(SHOW_CELLS, n))) if live is None else []
    recs = {i: [] for i in show}
    rec_objs = {i: object_item(env, i) for i in show}
    rec_ep = 0
    dist_ = collections.deque(maxlen=3000)          # how far the grasp point ended from where it should be (cm)

    def score():
        return 100.0 * sum(h[0] for h in hist) / len(hist) if len(hist) >= 50 else 0.0

    def save(note, sc_=None):
        st = algo.state()
        st.update({"format": FORMAT, "stage": stage, "cell": cell_signature(), "obs_dim": OBS_DIM, "priv_dim": PRIV_DIM, "act_dim": ACT_DIM, "score": score() if sc_ is None else sc_, "note": note,
                   "steps": steps_done, "round_steps": steps_done - steps_start, "device": label, "minutes": (time.time() - t0) / 60, "ctrl_dt": CTRL_DT,
                   "episodes": len(hist), "arm": "xarm6-in-physics", "round_task": (t_idx + 1) if n_tasks > 1 else 0,
                   "per_object": {k: round(100 * sum(v) / max(1, len(v))) for k, v in per_obj.items()}})
        torch.save(st, out_path)

    last_stats = {}

    def tel_row(it_, steps_):
        """the learning's numbers so far (the chart and gauge rows): sent after each update, and every few seconds
        while the cells gather the next batch, from the episodes that have ended (an update comes every minute or two)"""
        k_ = max(1, len(hist))
        row = {"iteration": round(it_, 2), "minutes": round((time.time() - t0) / 60, 2), "steps_m": round(steps_ / 1e6, 2), "success": round(score(), 1),
               "failed": round(100.0 * sum(h[1] for h in hist) / k_, 1), "episode_s": round(sum(h[2] for h in hist) / k_, 1),
               "reward": round(sum(h[3] for h in hist) / k_, 1), "end_dist_cm": round(sum(dist_) / max(1, len(dist_)), 1),
               "restarted": env.n_bad, "episodes": len(hist)}
        row.update(last_stats)
        # the success of the episodes that started with the hand at rest (it had to find the object and reach
        # it first) apart from those that started with the hand already over it (a share of the grasp and
        # place episodes, to learn the closing early): the first is what the robot can really do
        for key, flag in (("success_from_rest", False), ("success_hand_over", True)):
            hs = [h[0] for h in hist if h[4] == flag]
            if len(hs) >= 20:
                row[key] = round(100.0 * sum(hs) / len(hs), 1)
        if len(hist) < 50:          # (too few episodes ended yet for a rate: the short ones, the failures, end first)
            row.pop("success", None)
            row.pop("failed", None)
        return row

    imi = {"t": 0.0, "hist": collections.deque(maxlen=300), "fresh": []}

    def watch(done, info, doing):
        """while the policy learns from the demonstrations (within the first update, many minutes): the 3D view goes on
        replaying the shown cells' episodes, and the curve gets a row every 10 s (imitation_success: the episodes
        that ended, the controller or the policy driving)"""
        nonlocal rec_ep
        for i in imi["fresh"]:
            rec_objs[i] = object_item(env, i)
        imi["fresh"] = []
        if done is not None:
            if lead and show:
                sn = pose.snap_many(show)
                pics = camera_pics(env, len(show)) if env.k % PIC_EVERY == 0 else None
                par = (env.steps[:len(show)] % 2 == 0).tolist()
                for i in show:
                    if par[i] or pics is not None:
                        recs[i].append((sn[i], pics[i]) if pics is not None else sn[i])
            if bool(done.any()):
                idx = done.nonzero(as_tuple=False).flatten()
                imi["hist"].extend(info["success"][idx].float().tolist())
                for i in done[:len(show)].nonzero(as_tuple=False).flatten().tolist() if show else []:
                    if lead and len(recs[i]) > 10 and player.waiting() < REPLAY_QUEUE:
                        rec_ep += 1
                        ok_, fl_ = bool(info["success"][i]), bool(info["fail"][i])
                        player.play(recs[i], "Episode %d (learning from demonstrations, %s; cell %d): %s, %s after %.1f s" % (
                            rec_ep, doing, i + 1, rec_objs[i]["label"], results_text(stage, ok_, fl_), float(env.steps[i]) * CTRL_DT))
                    recs[i] = []
                    imi["fresh"].append(i)
        if time.time() - imi["t"] > 10.0:
            imi["t"] = time.time()
            h = imi["hist"]
            row = {"minutes": round((time.time() - t0) / 60, 2), "iteration": 0, "steps_m": round(steps_done / 1e6, 2), "learning": "from demonstrations: " + doing}
            if len(h) >= 20:
                row["imitation_success"] = round(100.0 * sum(h) / len(h), 1)
            ctx.telemetry(ch_train, row)
            if time.time() - imi.get("logged", t0) > 60.0:
                imi["logged"] = time.time()
                ctx.log("Learning from demonstrations (%s): %.1f min, control step %d, %d episodes ended%s." % (
                    doing, (time.time() - t0) / 60, int(env.k), len(h), (", %.0f%% of them succeeded" % (100.0 * sum(h) / len(h))) if h else ""))

    env.watch = watch
    # (place) the policy kept is the best one checked without exploration on every cell: right after it imitated the
    # controller, then every CHECK_EVERY updates and at the end (PPO's own rate, with exploration and the episodes
    # that start with the hand over the object, is not what the test sees)
    use_check = stage == "place" and n_tasks <= 1
    chk = {"best": -1.0, "last": 0}

    def check(note):
        import grasp_env as GE
        rate, tot = GE.policy_rate(env, algo, env.max_steps + 10)
        ctx.log("Checked (%s): %.0f%% of %d episodes in the bin." % (note, rate, tot))
        ctx.telemetry(ch_train, {"minutes": round((time.time() - t0) / 60, 2), "iteration": it, "steps_m": round(steps_done / 1e6, 2), "checked_success": round(rate, 1)})
        chk["last"] = it
        if rate > chk["best"]:
            chk["best"] = rate
            save("checked: %s" % note, rate)
        env.reset_all()
        env.perceive()
        for i in show:
            recs[i] = []
            rec_objs[i] = object_item(env, i)

    if use_check:
        env.after_imitation = lambda algo_: check("before PPO")
    try:
        while time.time() - t0 < minutes * 60:
            if finish_asked(ctx, ch_ctl):
                stop = "asked"
                break
            tt = time.time()
            for t in range(algo.T):
                act = algo.act(a_obs, a_priv, t)
                rew, done, info = env.step(act)
                o2, p2 = env.obs()
                algo.record(t, rew, done, info["timeout"], p2)
                if lead and show:
                    st_ = env.steps[:len(show)]
                    par = (st_ % 2 == 0).tolist()
                    sn = pose.snap_many(show)
                    pics = camera_pics(env, len(show)) if env.k % PIC_EVERY == 0 else None
                    for i in show:
                        if par[i] or pics is not None:
                            recs[i].append((sn[i], pics[i]) if pics is not None else sn[i])
                if bool(done.any()):
                    idx = done.nonzero(as_tuple=False).flatten()
                    sc_, fl_, ln_ = info["success"][idx].tolist(), info["fail"][idx].tolist(), env.steps[idx].tolist()
                    dist_.extend((info["d"][idx] * 100).tolist())
                    rt_, ob_, as_ = env.ep_ret[idx].tolist(), env.obj[idx].tolist(), env.assisted[idx].tolist()
                    for a_, b_, c_, d_, o_, h_ in zip(sc_, fl_, ln_, rt_, ob_, as_):
                        hist.append((1.0 if a_ else 0.0, 1.0 if b_ else 0.0, c_ * CTRL_DT, d_, bool(h_)))
                        per_obj[env.info[o_]["key"]].append(1.0 if a_ else 0.0)
                    ended = done[:len(show)].nonzero(as_tuple=False).flatten().tolist()
                    for i in ended:
                        if lead and len(recs[i]) > 10 and player.waiting() < REPLAY_QUEUE and time.time() - last_replay > replay_every:
                            last_replay = time.time()
                            rec_ep += 1
                            ok, fl = bool(info["success"][i]), bool(info["fail"][i])
                            lab = "Episode %d (%s, cell %d): %s, %s after %.1f s" % (rec_ep, STAGE_NAME[stage], i + 1, rec_objs[i]["label"], results_text(stage, ok, fl), float(env.steps[i]) * CTRL_DT)
                            player.play(recs[i], lab)        # (the camera's pictures go with the frames they were taken at)
                        recs[i] = []
                    env.reset(idx)
                    sim.refresh()
                    for i in ended:
                        rec_objs[i] = object_item(env, i)
                    o2, p2 = env.obs()
                a_obs, a_priv = o2, p2
                if time.time() - last_tel > 10.0 and hist:     # (between the updates too: the numbers move as episodes end)
                    last_tel = time.time()
                    ctx.telemetry(ch_train, tel_row(it + (t + 1) / algo.T, steps_done + (t + 1) * n))
            stats = algo.update(a_priv, critic_only=it < warm)
            it += 1
            a_obs, a_priv = env.obs()       # (learning from demonstrations, within the first update, starts the cells again)
            if live is not None:
                live.update(algo, it)
            steps_done += algo.T * n
            sps = algo.T * n / max(1e-6, time.time() - tt)
            sc = score()
            if use_check:
                if it - chk["last"] >= CHECK_EVERY and it > warm + 10:
                    check("after %d updates" % it)
                    a_obs, a_priv = env.obs()
            elif sc > best and len(hist) >= 50 and it > warm + 10:
                best = sc
                save("best so far")
            if True:                    # (after every update, with its own numbers: the spread of the actions, the step)
                last_tel = time.time()
                last_stats.update({"steps_per_s": round(sps), "std": round(stats["std"], 3), "kl": round(stats["kl"], 4)})
                row = tel_row(it, steps_done)
                ctx.telemetry(ch_train, row)
                cw.writerow([row["minutes"], it, steps_done, row.get("success", ""), row.get("failed", ""), row["episode_s"], row["reward"], row["steps_per_s"]])
                curve.flush()
                ctx.progress(min(99, 100 * (time.time() - t0) / (minutes * 60 + 1)), "%s: %.0f%% success%s · ends %.1f cm from the object · %.1f M steps" % (STAGE_NAME[stage], sc, (" (%.0f%% from rest)" % row["success_from_rest"]) if "success_from_rest" in row and "success_hand_over" in row else "", row["end_dist_cm"], steps_done / 1e6))
    finally:
        curve.close()
        player.stop()
        if live is not None:
            live.stop()
    if use_check:
        check("at the end")
    elif best < 0 or score() >= best or n_tasks > 1:
        save("final")
    final = torch.load(out_path, map_location="cpu", weights_only=False)
    name = "grasp_%s_%s_%02d.pt" % (stage, time.strftime("%Y%m%d_%H%M"), int(round(max(0.0, float(final.get("score") or 0)))))
    shutil.copyfile(out_path, ctx.output("policy", name))
    if sp:      # (and the camera network it saw with, so that the next stage has both wherever it runs)
        shutil.copyfile(sp["path"], ctx.output("policy", "grasp_see_%s.pt" % time.strftime("%Y%m%d_%H%M", time.localtime(sp["stamp"]))))
    po = final.get("per_object") or {}
    if po:
        ctx.log("Success per object: " + ", ".join("%s %d%%" % (S.TRAIN[k][0] if k in S.TRAIN else k, v) for k, v in sorted(po.items(), key=lambda x: -x[1])))
    if env.n_bad:
        ctx.log("%d times a cell's physics blew up (a hard contact among thousands): those episodes were dropped and the cells started again." % env.n_bad)
    ctx.log("Policy written: %s (%s success %.0f%%)." % (name, STAGE_NAME[stage], float(final.get("score") or 0)))
    ctx.log("Done (%s): %d iterations, %.0f million steps in %.1f minutes." % ("time is up" if stop == "time" else "finished on request", it, steps_done / 1e6, (time.time() - t0) / 60))
    return {"success_pct": round(float(final.get("score") or 0), 1), "stage": stage, "steps_m": round(steps_done / 1e6, 1)}


# ── a parallel round's combine task: the tasks' policies averaged ────────────────────────────────────────────────
def combine_run(ctx, stage):
    """the policies the round's tasks learned (each from the same start, on its own worker and hardware) averaged into
    one: each weighted by the experience it gathered in the round; the input scalings merged as the statistics of all
    their samples together. It is the start of the next round."""
    import torch
    pols, sees = [], []
    for port, files in ctx.inputs.items():
        for f in files:
            if str(f.name).endswith(".pt"):
                try:
                    st = torch.load(f.path, map_location="cpu", weights_only=False)
                except Exception as e:      # noqa: BLE001
                    ctx.log("Skipped %s: %s" % (f.name, e))
                    continue
                if st.get("format") == FORMAT and (stage is None or st.get("stage") == stage) and (getattr(f, "task", None) is not None or st.get("round_task")):
                    pols.append((f, st))
                elif st.get("format") == SEE_FORMAT:
                    sees.append(f)
    if not pols:
        raise RuntimeError("No policies from this round's tasks to combine (wire the Network outputs of the round's Learn nodes in).")
    if stage is None:              # (Combine a round: the stage of the policies wired in)
        order = {s_: k for k, s_ in enumerate(STAGES)}
        stage = max((st.get("stage") for f, st in pols), key=lambda s_: order.get(s_, -1))
        pols = [(f, st) for f, st in pols if st.get("stage") == stage]
    tag = lambda f, st: f.task if getattr(f, "task", None) is not None else st.get("round_task")    # noqa: E731
    w = np.array([max(1.0, float(st.get("round_steps") or 0)) for f, st in pols])
    w = w / w.sum()
    base = pols[int(np.argmax(w))][1]
    ac = {}
    for k, v in base["ac"].items():
        if torch.is_tensor(v) and v.is_floating_point():
            ac[k] = sum(float(wi) * st["ac"][k].float() for wi, (f, st) in zip(w, pols)).to(v.dtype)
        else:
            ac[k] = v

    def merge(key):
        ms = [st[key] for f, st in pols]
        cnt = [m["count"].double() if torch.is_tensor(m["count"]) else torch.tensor(float(m["count"])).double() for m in ms]
        tot = sum(cnt)
        mean = sum(c * m["mean"].double() for c, m in zip(cnt, ms)) / tot
        var = sum(c * (m["var"].double() + (m["mean"].double() - mean) ** 2) for c, m in zip(cnt, ms)) / tot
        return {"mean": mean.float(), "var": var.float(), "count": tot.float()}
    out = dict(base)
    out.pop("opt", None)          # (each task's optimizer moments belong to its own weights: the next round starts them afresh)
    out["ac"] = ac
    out["obs_norm"] = merge("obs_norm")
    out["priv_norm"] = merge("priv_norm")
    eps = [float(st.get("episodes") or 0) for f, st in pols]
    out["score"] = float(sum(e * float(st.get("score") or 0) for e, (f, st) in zip(eps, pols)) / max(1.0, sum(eps)))
    out["steps"] = int(max(float(st.get("steps") or 0) - float(st.get("round_steps") or 0) for f, st in pols) + sum(float(st.get("round_steps") or 0) for f, st in pols))
    out["round_steps"] = 0
    out["round_task"] = 0
    out["lr"] = float(np.median([float(st.get("lr") or 3e-4) for f, st in pols]))
    out["note"] = "averaged from %d workers" % len(pols)
    out["device"] = " + ".join(str(st.get("device")) for f, st in pols)
    name = "grasp_%s_%s_%02d.pt" % (stage, time.strftime("%Y%m%d_%H%M%S"), int(round(max(0.0, out["score"]))))
    torch.save(out, ctx.output("policy", name))
    for f in sees[:1]:
        shutil.copyfile(f.path, ctx.output("policy", f.name))
    for (f, st), wi in zip(pols, w):
        ctx.log("Task %s on %s: %.0f%% success, %.1f M steps this round, weight %.2f." % (tag(f, st), st.get("device"), float(st.get("score") or 0), float(st.get("round_steps") or 0) / 1e6, wi))
    ctx.log("Combined: %s (%.0f%% success across the workers, %.1f M steps in all)." % (name, out["score"], out["steps"] / 1e6))
    row = {"success": round(out["score"], 1), "steps_m": round(out["steps"] / 1e6, 2), "workers": len(pols)}
    for (f, st) in pols:
        row["task%s_steps_m" % tag(f, st)] = round(float(st.get("round_steps") or 0) / 1e6, 2)
        row["task%s_success" % tag(f, st)] = round(float(st.get("score") or 0), 1)
    ctx.telemetry("rounds", row)
    return {"success_pct": round(out["score"], 1), "stage": stage, "workers": len(pols), "steps_m": round(out["steps"] / 1e6, 1)}


# ── the test: objects it never learned on, chosen in the view ──────────────────────────────────────────────────
POSES = {"upright": 0, "on its side": 1, "side": 1, "any": 2, "random": 2, "tumbled": 2}


def test_run(ctx):
    import torch
    p = ctx.params
    minutes = time_budget(ctx, float(p.get("minutes") or 30))
    ch_bot, ch_ev, ch_ctl = p.get("robot_channel") or "robot", p.get("events_channel") or "events", p.get("control_channel") or "control"
    seed = int(p.get("seed") or 1)
    torch.manual_seed(seed)
    pace = float(p.get("pace") or 1.0)
    auto = str(p.get("autoplay") or "Yes").lower().startswith("y")
    drop = float(p.get("drop_cm") if p.get("drop_cm") not in (None, "") else 25) / 100.0      # from how high it falls onto the belt
    lib, sim, label, env = build(ctx, 1, "place", seed=seed, test_objects=True)
    dev = sim.tdev
    env.assist = 0.0
    # who drives: the learned policy, or the scripted controller it learns from (the same camera network and sensors)
    use_demo = "controller" in str(p.get("driver") or "").lower()
    # (the scripted controller can be tried before the camera has learned: it then gets the object's true box with a
    # camera's errors, as the policies do while the camera network is still to be learned)
    see, sp = load_see(ctx, dev, need=not use_demo)
    if see is None:
        sp = {"name": "none yet (the object's true box, with a camera's errors)"}
    env.see = see
    if use_demo:
        env.stage = "place"
        ctx.log("The test: the scripted controller (the teacher the policy imitates), camera network %s, on %s." % (sp["name"], label))
    else:
        pols = pick_policy(ctx, find_files(ctx, "policy", "policy_checkpoint.pt", FORMAT), "place")
        if not pols:
            raise RuntimeError("No policy yet: run Learn to reach, Learn to grasp and Learn to place first.")
        pol = pols[0]
        st = pol["st"]
        env.stage = pol["stage"]
        ac = make_ac(torch, OBS_DIM, PRIV_DIM, st["act_dim"]).to(dev)
        ac.load_state_dict(widen(torch, st["ac"], OBS_DIM, PRIV_DIM))     # (a policy from before the phalanges' sensors: they start unweighted)
        ac.eval()
        on = Norm(torch, OBS_DIM, dev)
        on.load(st["obs_norm"], dev)
        ctx.log("The test: %s policy (%s, %.0f%% in training), camera network %s, on %s." % (STAGE_NAME[pol["stage"]], pol["name"], float(st.get("score") or 0), sp["name"], label))
    env.max_steps = int(60.0 / CTRL_DT)       # (the object travels the whole belt: the episode ends when it is picked or falls off)
    objs = [o for o in env.info if o["test"]]
    if str(p.get("objects") or "").lower().startswith("all"):
        objs = env.info
    pose = viz.Pose3D(env)
    names = ", ".join(o["label"] for o in env.info if o["test"])
    ctx.telemetry(ch_ev, {"text": "Ready. New to it: %s. Choose an object, how it lies, how it is turned and the belt's speed, "
                                  "then Put it on the belt (or let it pick)." % names})
    queue = collections.deque()
    rows = []
    out_csv = open(ctx.output("curve", "test.csv"), "w", newline="", encoding="utf-8")
    cw = csv.writer(out_csv)
    cw.writerow(["trial", "object", "seen_in_training", "pose", "yaw_deg", "belt_speed", "grasped", "placed", "result", "seconds", "max_force_N"])
    t0, trial, cyc = time.time(), 0, 0
    idle_since = time.time()
    keys = {o["key"]: k for k, o in enumerate(env.info)}
    labels = {o["label"].lower(): k for k, o in enumerate(env.info)}
    pick = {"object": None, "pose": 0, "yaw": 30.0, "speed": 0.10}

    def obj_index(v):
        v = str(v or "").strip()
        k = keys.get(v)
        if k is None:
            k = labels.get(v.lower().replace(" (new)", "").replace(" (seen)", ""))
        return k

    def read_controls():
        for m in ctx.messages(ch_ctl):
            d = m.get("data") if isinstance(m, dict) else None
            if not isinstance(d, dict):
                continue
            c = str(d.get("control", "")).strip().lower()
            v = d.get("value")
            if c in ("finish now", "finish"):
                return "finish"
            if c == "object":
                k = obj_index(v)
                if k is None:
                    ctx.telemetry(ch_ev, {"text": "Unknown object: %s" % v})
                else:
                    pick["object"] = k
            elif c == "pose":
                pick["pose"] = POSES.get(str(v or "any").lower(), 2)
            elif c in ("turned", "yaw"):
                pick["yaw"] = float(v)
            elif c in ("belt speed", "speed"):
                pick["speed"] = float(v) / 100.0 if float(v) > 1 else float(v)
            elif c in ("put it on the belt", "drop", "pick", "test"):
                w = v if isinstance(v, dict) else {}
                k = obj_index(w.get("object")) if w.get("object") else pick["object"]
                if k is None:
                    k = keys[objs[cyc % len(objs)]["key"]]
                queue.append({"obj": k, "pose": POSES.get(str(w.get("pose")).lower(), pick["pose"]) if w.get("pose") else pick["pose"],
                              "yaw": float(w["yaw"]) if w.get("yaw") not in (None, "") else pick["yaw"],
                              "speed": float(w["speed"]) if w.get("speed") not in (None, "") else pick["speed"]})
        return None

    stop = "time"
    while time.time() - t0 < minutes * 60:
        if read_controls() == "finish":
            stop = "asked"
            break
        if not queue:
            if auto and time.time() - idle_since > float(p.get("idle") or 8):
                o = objs[cyc % len(objs)]
                cyc += 1
                queue.append({"obj": keys[o["key"]], "pose": int(np.random.randint(3)), "yaw": None, "speed": None})
            else:
                # (the belt runs on while it waits: two items a second, the view moves the belt evenly between them)
                t_idle = time.time()
                time.sleep(0.5)
                v_idle = float(env.belt_v[0]) or float(pick["speed"])
                env.belt_travel[0] += v_idle * min(1.0, time.time() - t_idle)
                pose.idle(ctx, float(env.belt_travel[0]))
                continue
        req = queue.popleft()
        trial += 1
        idx = torch.zeros(1, dtype=torch.long, device=dev)
        yaw = None if req["yaw"] is None else math.radians(req["yaw"])
        env.reset(idx, obj=torch.tensor([req["obj"]], device=dev), mode=req["pose"], yaw=yaw, speed=req["speed"], drop=drop, x0=S.TEST_SPAWN_X)
        sim.refresh()
        o = env.info[req["obj"]]
        pose_txt = ["upright", "on its side", "tumbled"][req["pose"]]
        # (the trial's live items, bought before it is played: a pose every 3 steps, every 6 when the run's items run
        # short, none (the trial still runs, the view waits) when they have run out)
        every = 0
        for e in (3, 6):
            if viz.afford(ctx, int((env.max_steps + 105) / e * 2.4 + env.max_steps / 12) + 8):
                every = e
                break
        if every:
            pose.cut(ctx)       # (the new object appears where it is dropped: it does not glide there in the view)
        else:
            pose.idle(ctx, float(env.belt_travel[0]), running=False)     # (the view's belt stands meanwhile: its motor off)
            ctx.telemetry(ch_ev, {"text": "(The 3D view sits this trial out: the run's live items are spread over its minutes.)"})
        ctx.telemetry(ch_ev, {"text": "Trial %d: %s%s, dropped %s onto the belt at %.0f cm/s" % (trial, o["label"], " (new to it)" if o["test"] else " (seen in training)", pose_txt, float(env.belt_v[0]) * 100)})
        # it falls, bounces and settles on the moving belt (the hand waits); then the robot's turn begins
        wall0 = time.time()
        if drop:
            still = 0
            for k in range(60):
                env.step(torch.zeros(1, ACT_DIM, device=dev))
                if every and k % every == 0:
                    pose.send(ctx, pose.snap(0))
                ov = sim.qvel[0, env.do_:env.do_ + 6].float()
                rel = float((ov[0] + env.belt_v[0]).abs() + ov[1:3].abs().sum() + 0.05 * ov[3:].abs().sum())
                still = still + 1 if rel < 0.03 else 0
                if pace > 0:
                    lag = wall0 + (k + 1) * CTRL_DT / pace - time.time()
                    if lag > 0:
                        time.sleep(lag)
                if still >= 5 and k >= 10:
                    break
            env.restart_clock(idx)
            env.z_rest[0] = sim.xpos[0, env.ob, 2].float()
            _, _, c_, e_, _ = env.truth()
            low_ = float(c_[0, 2] - e_[0, 2])          # (the object's lowest point: on the belt it is at 0)
            txt_ = "Landed at %.0f cm along the belt, %.0f cm from its middle, after %.1f s; its lowest point %.1f cm above the belt" % (
                float(sim.xpos[0, env.ob, 0]) * 100, (float(sim.xpos[0, env.ob, 1]) - S.BELT_CY) * 100, (k + 1) * CTRL_DT, low_ * 100)
            ctx.telemetry(ch_ev, {"text": txt_})
            ctx.log(txt_)
        # the belt brings it along while the hand waits at rest: the robot's turn begins where the objects it learned
        # on were put on the belt (the policy is never asked to act on what it never saw in training)
        wall0, kw = time.time(), 0
        while float(sim.xpos[0, env.ob, 0]) > S.SPAWN_X[1] - 0.02 and float(sim.xpos[0, env.ob, 2]) > -0.05 and kw < 1500:
            env.step(torch.zeros(1, ACT_DIM, device=dev))
            kw += 1
            if every and kw % every == 0:
                pose.send(ctx, pose.snap(0))
            if pace > 0:
                lag = wall0 + kw * CTRL_DT / pace - time.time()
                if lag > 0:
                    time.sleep(lag)
        env.restart_clock(idx)
        env.z_rest[0] = sim.xpos[0, env.ob, 2].float()
        env.perceive()
        wall0 = time.time()
        grasped, maxf, result = False, 0.0, "ran out of time"
        env.restart_phase(idx)          # (the task starts now: the hand waited at rest)
        while True:
            if use_demo:
                a = env.demo_a.clone()
            else:
                obs, _ = env.obs()
                with torch.no_grad():       # (as it was checked and kept in training: with its small exploration)
                    mu = ac.actor(on(obs))
                    a = mu + ac.log_std.exp() * torch.randn_like(mu)
            r, done, info = env.step(a)
            grasped = grasped or bool(env.lifted_ever[0]) or bool(env.hold_cnt[0] >= 25) or float(info["lift"][0]) > 0.05
            maxf = max(maxf, float(env.touches()[0].max()))
            ts = float(env.steps[0]) * CTRL_DT
            if every and int(env.steps[0]) % every == 0:
                pose.send(ctx, pose.snap(0))
            if every and int(env.steps[0]) % 12 == 0:
                ctx.telemetry("camera_picture", {"image": camera_png(env, 0)})
            if pace > 0:
                lag = wall0 + ts / pace - time.time()
                if lag > 0:
                    time.sleep(lag)
            if bool(done[0]):
                if bool(info["success"][0]):
                    result = "in the bin" if env.stage == "place" else "grasped and held"
                elif bool(info["fail"][0]):
                    result = "dropped" if grasped else "missed it: it went off the end of the belt"
                    for k2 in range(45):       # (it falls to the floor, in the view)
                        env.step(torch.zeros(1, ACT_DIM, device=dev))
                        if every and k2 % every == 0:
                            pose.send(ctx, pose.snap(0))
                        if pace > 0:
                            time.sleep(CTRL_DT / pace)
                break
            if read_controls() == "finish":
                stop = "asked"
                break
        placed = result == "in the bin"
        rows.append((o["key"], grasped, placed))
        op_ = sim.xpos[0, env.ob].float().cpu().tolist()
        ctx.log("Trial %d, %s: %s; it ended at x %.0f cm, %.0f cm from the belt's middle, %.1f cm above the belt (%.1f s)" % (
            trial, o["label"], result, op_[0] * 100, (op_[1] - S.BELT_CY) * 100, op_[2] * 100, ts))
        viz.settle(ctx)
        ctx.telemetry(ch_ev, {"text": "Trial %d, %s: %s%s (%.1f s, grip up to %.1f N)" % (trial, o["label"], result, "" if placed or not grasped else ", it had grasped it", ts, maxf)})
        ctx.telemetry("test", {"trials": len(rows), "grasped": sum(r[1] for r in rows), "placed": sum(r[2] for r in rows),
                               "placed_pct": round(100.0 * sum(r[2] for r in rows) / len(rows), 1)})
        cw.writerow([trial, o["label"], not o["test"], pose_txt, req["yaw"], round(float(env.belt_v[0]), 3), grasped, placed, result, round(ts, 1), round(maxf, 1)])
        out_csv.flush()
        ctx.progress(min(99, 100 * (time.time() - t0) / (minutes * 60)), "%d trials: %d grasped, %d in the bin" % (len(rows), sum(r[1] for r in rows), sum(r[2] for r in rows)))
        idle_since = time.time()
        if stop == "asked":
            break
    out_csv.close()
    pose.idle(ctx, float(env.belt_travel[0]), running=False)     # (the belt stops, its motor off)
    g_, p_ = sum(r[1] for r in rows), sum(r[2] for r in rows)
    ctx.log("Test done: %d trials, %d grasped, %d put in the bin." % (len(rows), g_, p_))
    return {"trials": len(rows), "grasped": g_, "placed": p_}


def models_run(ctx):
    """the 3D view's two robots (the xArm with the hand, the objects), for the project's assets"""
    import mujoco
    import cell
    lib = cell.compile_library(mujoco)
    glb = [f.path for f in (ctx.inputs.get("conveyor") or []) + (ctx.inputs.get("policy") or []) if str(f.name).lower().endswith(".glb")]
    ready = [f.path for f in (ctx.inputs.get("policy") or []) if str(f.name).lower().endswith(".robot.json.gz") and viz.ARM in str(f.name)]
    # the camera's model (a file named for a camera), the robot's rigged model (named for the hand or the rig) and the
    # conveyor's (any other)
    cam = [g for g in glb if "camera" in os.path.basename(g).lower()]
    robot = [g for g in glb if g not in cam and ("hand" in os.path.basename(g).lower() or "rig" in os.path.basename(g).lower())]
    conv = [g for g in glb if g not in robot and g not in cam]
    if not conv:
        ctx.log("No conveyor 3D file wired in (Conveyor model input): the belt is drawn with boxes.")
    robot = ready or robot
    viz.write_models(ctx, "models", lib[0], lib[6], mesh_cache(), conv[0] if conv else None, robot[0] if robot else None, cam[0] if cam else None)
    return {"models": [viz.ARM, viz.OBJS], "conveyor_from_file": bool(conv), "robot_from_file": bool(robot)}


def mesh_cache():
    """the folder where the xArm's meshes are kept on this machine, from one job to the next"""
    here = os.path.abspath(os.getcwd())
    jobs = os.path.dirname(os.path.dirname(here))
    base = os.path.dirname(jobs) if os.path.basename(jobs).lower() == "jobs" else os.path.dirname(here)
    return os.path.join(base, "cache", "xarm6")


def run(ctx):
    what = str(ctx.params.get("mode") or "Learn to reach").lower()
    viz.budget_telemetry(ctx, 60.0 * float(ctx.params.get("minutes") or 60))      # (EsaSim keeps 20 000 live items a run)
    if what.startswith("apples"):      # (the second demo: apples picked from a trellis)
        # (orchard.py among the inputs: the project's own source of the orchard module, used in place of the copy
        # built into this block)
        src = [f for f in (ctx.inputs.get("policy") or []) if str(f.name).lower() == "orchard.py"]
        if src:
            import sys as _sys, types as _types
            mod = _types.ModuleType("orchard")
            mod.__file__ = str(src[0].path)
            _sys.modules["orchard"] = mod
            with open(src[0].path, encoding="utf-8") as fh:
                exec(compile(fh.read(), mod.__file__, "exec"), mod.__dict__)
            ctx.log("The orchard module from orchard.py (the project's source).")
        import orchard
        S.ARM_MESHES = None
        return orchard.models_run(ctx) if "model" in what else orchard.pick_run(ctx)
    rig = [f for f in (ctx.inputs.get("policy") or []) if str(f.name).lower().endswith(".glb") and "camera" not in str(f.name).lower()]
    # (the arm's look: the project's e-Series UR 3MF; the gripper's: its CAD meshes)
    ur3 = [f for f in (ctx.inputs.get("policy") or []) if str(f.name).lower().endswith(".3mf")]
    viz.UR_3MF = str(ur3[0].path) if ur3 else None
    gp = [f for f in (ctx.inputs.get("policy") or []) if str(f.name).lower().endswith(".npz") and "gripper" in str(f.name).lower()]
    viz.GRIP_PARTS = str(gp[0].path) if gp else None
    up = [f for f in (ctx.inputs.get("policy") or []) if str(f.name).lower().endswith(".npz") and "ur5e" in str(f.name).lower()]
    viz.UR_PARTS = str(up[0].path) if up else None
    S.ARM_MESHES = viz.camera_arm_meshes(mesh_cache(), ctx.log, str(rig[0].path) if rig else None)   # (the camera sees the arm as it is)
    bd = str(ctx.params.get("belt_drawing") or "flat").lower()
    viz.CONVEYOR["mode"] = "boxes" if bd.startswith("box") else "textured" if ("material" in bd or "textur" in bd) else "flat"
    glb = [f for f in (ctx.inputs.get("conveyor") or []) if str(f.name).lower().endswith(".glb")]
    if viz.CONVEYOR["mode"] == "textured" and glb and "model" not in what:
        try:              # (where the 3D view is to draw the conveyor's own file: fitted to the belt as the models are)
            viz.CONVEYOR["asset"] = str(getattr(glb[0], "rel", None) or glb[0].name).replace("\\", "/")
            viz.conveyor_mesh(glb[0].path, lambda *a: None)
        except Exception as e:      # noqa: BLE001
            ctx.log("The conveyor's 3D file could not be read (%s): the belt is drawn with boxes." % e)
    if "model" in what:
        return models_run(ctx)
    if "combine" in what:
        return combine_run(ctx, None)
    if "see" in what:
        return see_run(ctx)
    if "test" in what:
        return test_run(ctx)
    stage = next((s for s in STAGES if s in what), "reach")
    if getattr(getattr(ctx, "task", None), "kind", "run") == "combine":
        return combine_run(ctx, stage)
    return learn_run(ctx, stage)
'''
_SOURCES['orchard'] = r'''# ── apples from the tree: a mobile UR5e with the IntelliMan gripper picks apples off a free-standing apple tree ────────
# The tree stands in a ring of stones, its trunk planted in the soil. It is grown from a seed: a trunk, a central leader
# and four scaffold limbs, laterals on them, twigs and leaves; the apples hang from spurs on the laterals. In the physics
# every limb and lateral is a chain of segments on two-axis joints with the bending stiffness of green apple wood
# (EI / segment length), so a branch bends, resists and swings back when pulled; each apple hangs on its stem (a ball
# joint at its spur) welded to it until the pull on the stem exceeds what it holds (abscission). The robot: a UR5e with
# the IntelliMan gripper on the lift column of a wheeled rover (its motion kinematic), a camera on its mast, a crate on
# its deck. For each apple the rover drives round the ring to face it; the hand comes in level, takes the apple deep
# into the gripper (to its palm, where the compliant belts wrap it), closes, pulls it off, and drops it in the crate.
import csv
import itertools
import json
import math
import time

import numpy as np

import scene as S

# ── the layout (m; the trunk's foot at the origin, z up) ─────────────────────────────────────────────────────────────
RING_R = 0.80                          # the stone wall's middle line (radius)
WALL_T, WALL_H = 0.14, 0.22            # the low dry-stone wall round the bed: thickness, height (two courses and a cap)
SOIL_R = RING_R - WALL_T / 2           # the raised bed inside it
SOIL_Z = 0.13                          # the bed's soil level
WOOD_E, WOOD_RHO = 4.5e9, 900.0        # green (fresh) apple wood: Young's modulus (Pa), density (kg/m3)
WOOD_E_YOUNG = 3.0e9                   # the laterals: one- and two-year wood, softer
APPLE_R = (0.036, 0.042)               # 72-84 mm apples
APPLE_RHO = 840.0                      # kg/m3: an 80 mm apple weighs about 225 g
F_STRAIGHT, F_BENT = 28.0, 8.0         # the stem's hold (N): pulled straight off, and turned 60 degrees or more
N_APPLES = 8
CTRL = 0.04                            # control step (s)
ARM_LOCAL = np.array([0.16, 0.12, 0.86])   # the arm's base on the rover (its frame: x forward, y to the tree)
ARM_YAW = math.pi / 2                  # the arm's base turned to face the tree
CRATE_ROW, CRATE_PRE, CRATE_MAX = 4, 11, 60    # the crate's apples: a row; already in it at the start; it holds
CRATE_LOCAL = np.array([-0.28, 0.0, 0.40])  # the crate's floor centre on the rover's deck
CRATE_HALF, CRATE_H = (0.18, 0.24), 0.27     # an industrial stacking crate, 36 x 48 cm, 27 cm deep
CAM_LOCAL = np.array([-0.05, -0.05, 1.62])  # the rover's camera, on its mast
CAM_W, CAM_H, CAM_FOVY = 224, 168, 62.0
DEEP = 0.060                           # the grasp site (the pads' centre) this far beyond the apple's centre: the apple at the palm
STANDOFF = 0.16                        # the hand stops this far out from the apple before it goes in
REACH_D = 0.78                         # the arm's base this far (horizontally) from the apple it picks
WHEEL_R = 0.16
WHEEL_X, WHEEL_Y, WHEEL_W = 0.31, 0.37, 0.10    # the wheels' axle places and the tyres' width: outside the body
ARM_VMAX, ARM_AMAX = 1.8, 5.0             # the arm's joints: top speed (rad/s), acceleration (rad/s^2)
R_PATH = 1.38                          # the rover's centre runs on this circle round the trunk, always
ROVER_CLEAR = 0.42                     # the arm's base keeps this far outside the wall's middle line (the wheels clear it)
TURNS = (0.0, 0.35, -0.35, 0.7, -0.7)   # the hand's ways in to an apple: level towards the trunk, or turned this much (rad)
THIN_PUSH = 0.007                      # wood thinner than this (m) the hand pushes aside as it comes in
BREEZE = (2.5, 1.2, math.radians(35))  # the wind: mean speed, gust (m/s), the direction it blows to


# ── small rotations ─────────────────────────────────────────────────────────────────────────────────────────────────
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame_z(z, hint=(0.0, 0.0, 1.0)):
    """a frame whose z is z, its x horizontal where it can be (columns x, y, z)"""
    z = unit(z)
    x = np.cross(hint, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross((1.0, 0, 0), z)
    x = unit(x)
    return np.stack([x, np.cross(z, x), z], 1)


def rot_axis(axis, a):
    axis = unit(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def mat_quat(R):
    """w x y z"""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def yaw_quat(a):
    return np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


def _f(v):
    return " ".join("%.6g" % x for x in v)


# ── the tree, grown from a seed ─────────────────────────────────────────────────────────────────────────────────────
class Seg:
    """a straight piece of wood: from p0 (world, at rest) along R's z for L, radius r0 to r1; a body of its own (on a
    two-axis joint at p0 if jointed) or, if body is False, part of its parent's body (drawn only: the twigs)"""

    def __init__(self, parent, p0, R, L, r0, r1, kind, joint=True, body=True):
        self.parent, self.p0, self.R, self.L, self.r0, self.r1 = parent, np.asarray(p0, float), np.asarray(R, float), L, r0, r1
        self.kind, self.joint, self.body = kind, joint, body
        self.idx = -1
        self.leaves = []           # (point (world), normal-ish direction, size) of each leaf

    def p1(self):
        return self.p0 + self.R[:, 2] * self.L

    def at(self, f):
        return self.p0 + self.R[:, 2] * self.L * f

    def radius(self, f):
        return self.r0 + (self.r1 - self.r0) * f


class Tree:
    def __init__(self, seed=1):
        self.rng = rng = np.random.default_rng(seed)
        self.segs = []
        self.apples = []           # (seg index, fraction along, spur point (world), stem length, apple radius)

        def add(s):
            s.idx = len(self.segs)
            self.segs.append(s)
            return s

        def chain(parent, p0, dirs, lens, radii, kind, joint=True):
            out, par, p = [], parent, np.asarray(p0, float)
            for k, (d, L) in enumerate(zip(dirs, lens)):
                s = add(Seg(par, p, frame_z(d), L, radii[k], radii[k + 1], kind, joint))
                out.append(s)
                par, p = s.idx, s.p1()
            return out

        def dir_ae(az, el):
            return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])

        # the trunk (fixed in the ground: no joint), a little crooked, flaring into the soil
        lean = rng.uniform(0, 2 * math.pi)
        t0 = add(Seg(-1, (0, 0, 0), frame_z((0.05 * math.cos(lean), 0.05 * math.sin(lean), 1.0)), 0.40, 0.105, 0.080, "trunk", joint=False))
        t1 = add(Seg(t0.idx, t0.p1(), frame_z((-0.04 * math.cos(lean), -0.03 * math.sin(lean), 1.0)), 0.34, 0.080, 0.064, "trunk", joint=False))
        # the central leader, up to about 2.2 m
        leader = chain(t1.idx, t1.p1(), [(0.06, 0.03, 1.0), (-0.05, 0.06, 1.0), (0.03, -0.04, 1.0), (-0.04, 0.02, 1.0), (0.05, 0.04, 1.0)],
                       [0.32, 0.30, 0.28, 0.24, 0.20], [0.058, 0.046, 0.035, 0.025, 0.015, 0.006], "leader")
        # the lower tier: four scaffold limbs round the trunk, curving out
        az0 = rng.uniform(0, 2 * math.pi)
        scaff = []
        H = t0.L + t1.L
        for i in range(4):
            az = az0 + i * math.pi / 2 + rng.uniform(-0.25, 0.25)
            h = [0.66, 0.71, 0.62, 0.69][i] + rng.uniform(-0.03, 0.03)
            base = t0.p0 + (t1.p1() - t0.p0) * (h / H)
            els = [math.radians(e + rng.uniform(-4, 4)) for e in (48, 34, 22)]
            azs = [az + rng.uniform(-0.12, 0.12) for _ in range(3)]
            sc = chain(t1.idx if h > t0.L else t0.idx, base, [dir_ae(a, e) for a, e in zip(azs, els)],
                       [0.33 + rng.uniform(-0.02, 0.03), 0.31 + rng.uniform(-0.02, 0.03), 0.28 + rng.uniform(-0.02, 0.03)],
                       [0.044, 0.034, 0.024, 0.013], "scaffold")
            scaff.append(sc)
        # the upper tier: three shorter limbs off the leader, between the lower ones
        upper = []
        for i in range(3):
            az = az0 + math.pi / 4 + i * 2 * math.pi / 3 + rng.uniform(-0.2, 0.2)
            host = leader[1] if i < 2 else leader[2]
            f = rng.uniform(0.55, 0.9)
            els = [math.radians(e + rng.uniform(-5, 5)) for e in (40, 22)]
            up = chain(host.idx, host.at(f), [dir_ae(az, els[0]), dir_ae(az + rng.uniform(-0.15, 0.15), els[1])],
                       [0.27 + rng.uniform(-0.02, 0.03), 0.23 + rng.uniform(-0.02, 0.03)], [0.026, 0.018, 0.009], "scaffold")
            upper.append(up)
        # the laterals: on the scaffolds' outer segments, the upper limbs and the leader, out to the sides, roughly level
        self.laterals = []
        hosts = [s for sc in scaff for s in sc[1:]] + [s for up in upper for s in up] + leader[:4]
        for host in hosts:
            for _ in range(int(rng.integers(1, 3))):
                f = rng.uniform(0.30, 0.90)
                az_h = math.atan2(host.R[1, 2], host.R[0, 2])
                if host.kind == "leader":
                    az_h = rng.uniform(0, 2 * math.pi)
                az = az_h + rng.choice([-1, 1]) * rng.uniform(0.45, 1.15)
                el = math.radians(rng.uniform(-12, 22))
                d1 = dir_ae(az, el)
                d2 = dir_ae(az + rng.uniform(-0.25, 0.25), el - math.radians(rng.uniform(4, 14)))
                lat = chain(host.idx, host.at(f), [d1, d2], [0.21 + rng.uniform(-0.03, 0.05), 0.19 + rng.uniform(-0.03, 0.05)],
                            [0.0072, 0.0052, 0.0032], "lateral")
                self.laterals.append(lat)
        # the thin wood all over the tree (drawn only): twigs off every lateral and limb, forking once or twice, and
        # water sprouts standing straight up off the limbs' upper sides
        self.twigs = []

        def twig(parent, p0, d, L, r0, order):
            tw = add(Seg(parent.idx, p0, frame_z(d), L, r0, max(0.0009, r0 * 0.35), "twig", joint=False, body=False))
            self.twigs.append(tw)
            if order < 2:
                for _ in range(int(rng.integers(0, 3)) if order == 0 else int(rng.integers(0, 2))):
                    f = rng.uniform(0.35, 0.85)
                    d2 = unit(tw.R[:, 2] * 0.6 + rng.normal(0, 1, 3) * 0.55 + np.array([0, 0, 0.25]))
                    twig(tw, tw.at(f), d2, L * rng.uniform(0.4, 0.65), tw.radius(f) * 0.8, order + 1)
            return tw

        for s in list(self.segs):
            if s.kind == "trunk" or (s.kind == "scaffold" and s.r1 > 0.03):
                continue
            n = int(rng.integers(3, 7)) if s.kind == "lateral" else int(rng.integers(2, 6))
            for _ in range(n):
                f = rng.uniform(0.15, 1.0)
                d = unit(s.R[:, 2] * rng.uniform(0.3, 0.8) + rng.normal(0, 1, 3) * 0.7 + np.array([0, 0, 0.35]))
                twig(s, s.at(f), d, rng.uniform(0.09, 0.26), min(0.0042, s.radius(f) * 0.6), 0)
            if s.kind == "scaffold" and rng.uniform() < 0.6:          # (a water sprout or two)
                for _ in range(int(rng.integers(1, 3))):
                    f = rng.uniform(0.2, 0.8)
                    d = unit(np.array([0, 0, 1.0]) + rng.normal(0, 0.12, 3))
                    twig(s, s.at(f) + np.array([0, 0, s.radius(f) * 0.7]), d, rng.uniform(0.28, 0.48), 0.0052, 1)
        # the leaves: along the twigs and the laterals, and on the outer limbs and the leader's top
        for s in self.segs:
            if s.kind == "twig":
                n, f0 = max(3, int(rng.integers(5, 10) * s.L / 0.18)), 0.25
            elif s.kind == "lateral":
                n, f0 = int(rng.integers(7, 12)), 0.2
            elif s.kind in ("scaffold", "leader") and s.r1 < 0.025:
                n, f0 = int(rng.integers(6, 10)), 0.4
            else:
                continue
            for _ in range(n):
                f = rng.uniform(f0, 1.0)
                c = s.at(f)
                out = unit(rng.normal(0, 1, 3) + np.array([0, 0, 0.6]))
                s.leaves.append((c + out * rng.uniform(0.0, 0.03), out, rng.uniform(0.85, 1.25)))
        self.leader, self.scaff, self.upper, self.trunk = leader, scaff, upper, [t0, t1]

    # ── the apples: on spurs under the laterals, where the robot can come at them level from outside ───────────────
    def hang_apples(self, n=N_APPLES, seed=0):
        rng = np.random.default_rng(1000 + seed)
        cands = []
        hosts = [s for s in self.segs if s.kind in ("lateral", "branch", "limb") and s.r0 < 0.022]
        for s in hosts:
            if True:
                for f in np.linspace(0.1, 1.0, 10) + rng.uniform(-0.045, 0.045, 10):     # (anywhere along it)
                    f = float(np.clip(f, 0.05, 1.0))
                    c = s.at(f)
                    r_br = s.radius(f)
                    if r_br < 0.0045:          # (a twig that thin would bow under an apple)
                        continue
                    stem = rng.uniform(0.022, 0.032)
                    r = rng.uniform(*APPLE_R)
                    spur = c - np.array([0, 0, r_br * 0.8])
                    ac = spur - np.array([0, 0, stem + r])
                    cands.append((s.idx, f, spur, stem, r, ac))
        rng.shuffle(cands)
        out = []
        for cand in cands:
            idx, f, spur, stem, r, ac = cand
            rad = math.hypot(ac[0], ac[1])
            if not (0.30 < rad < 1.20 and 0.75 < ac[2] < 1.65):
                continue
            if any(np.linalg.norm(ac - o[5]) < 0.13 for o in out):
                continue
            u_out = unit(np.array([ac[0], ac[1], 0.0]))
            if not self.clear(ac, r, idx) or not any(self.corridor(ac, rot_axis((0, 0, 1), tr) @ u_out, idx) for tr in TURNS):
                continue
            out.append(cand)
            if len(out) >= n:
                break
        self.apples = [c[:5] for c in out]
        return self.apples

    def seg_dist(self, p, s):
        """the distance from p to s's surface"""
        a, b = s.p0, s.p1()
        t = np.clip(np.dot(p - a, b - a) / max(1e-9, np.dot(b - a, b - a)), 0, 1)
        return float(np.linalg.norm(p - (a + t * (b - a)))) - s.radius(t)

    def clear(self, ac, r, own):
        return all(self.seg_dist(ac, s) > r + (0.005 if s.idx == own else 0.02) for s in self.segs if s.kind != "twig")

    def corridor(self, ac, u_out, own):
        """room for the open hand coming in level along -u_out to the apple: no wood within its width (13 cm to each
        side, the fingers open), its height (7 cm above and below) and its length (from just past the apple to 45 cm
        out); the apple's own lateral passes above it, clear of the palm"""
        lat = np.array([-u_out[1], u_out[0], 0.0])
        for s in self.segs:
            if s.kind == "twig" or (s.idx != own and s.r0 < THIN_PUSH):
                continue
            for f in np.linspace(0, 1, max(3, int(s.L / 0.02))):
                p = s.at(f) - ac
                a, h, v = float(np.dot(p, u_out)), float(np.dot(p, lat)), float(p[2])
                r = s.radius(f)
                if (-0.09 if s.idx != own else -0.05) < a < 0.45 and abs(h) < 0.13 + r:      # (the fingertips reach past the apple)
                    lim = (0.05 if v > 0 else 0.07) if s.idx == own else 0.075
                    if abs(v) < lim + r:
                        return False
        return True

    def bodies(self):
        return [s for s in self.segs if s.body]


class MeshTree(Tree):
    """the tree of a 3D model (apple_tree_source.npz, made from an artist's tree): its branches as segments (found
    along the model's wood: the trunk fixed, the thick limbs welded, the branches and the thin laterals jointed), the
    model's own wood mesh skinned to them, its leaf cards on the branches that hold them, its bark and leaf pictures"""

    KINDS = ("trunk", "limb", "branch", "lateral")

    def __init__(self, path):
        z = np.load(path)
        self.rng = np.random.default_rng(1)
        self.segs, self.apples, self.twigs = [], [], []
        sg = z["segs"].astype(float)
        for i, row in enumerate(sg):
            p0, p1, r0, r1, par, kind = row[0:3], row[3:6], row[6], row[7], int(row[8]), int(row[9])
            k = self.KINDS[kind]
            s = Seg(par, p0, frame_z(p1 - p0), float(np.linalg.norm(p1 - p0)), r0, r1, k, joint=kind >= 2, body=True)
            s.idx = i
            self.segs.append(s)
        # the laterals: runs of thin jointed segments, parent to child
        self.laterals = []
        for s in self.segs:
            if s.kind == "lateral" and (s.parent < 0 or self.segs[s.parent].kind != "lateral"):
                run, x = [s], s
                while True:
                    nxt = [t for t in self.segs if t.parent == x.idx and t.kind == "lateral"]
                    if not nxt:
                        break
                    x = nxt[0]
                    run.append(x)
                self.laterals.append(run)
        # the wood mesh, in metres
        lo, hi = z["vlo"].astype(float), z["vhi"].astype(float)
        self.vpos = lo + z["vpos"].astype(float) / 65535.0 * (hi - lo)
        self.vuv = (z["vuv"].astype(float) - 16384) / 16384.0
        self.vseg = z["vseg"].astype(int)
        self.faces = z["faces"].astype(int)
        # the leaf cards: place, orientation (x y z w), size, branch; each also a leaf for the camera and the wind
        self.lpos = z["lpos"].astype(float)
        q = z["lquat"].astype(float) / 127.0
        self.lquat = q / np.linalg.norm(q, axis=1, keepdims=True)
        self.lsize = z["lsize"].astype(float)
        self.lseg = z["lseg"].astype(int)
        for c, qq, sz, k in zip(self.lpos, self.lquat, self.lsize, self.lseg):
            Rq = quat_rot(qq)
            self.segs[k].leaves.append((c, Rq[:, 2], sz))
        self.bark_jpg, self.bark_nrm_jpg, self.leaf_png = bytes(z["bark_jpg"]), bytes(z["bark_nrm_jpg"]), bytes(z["leaf_png"])
        self.leaf1_png = bytes(z["leaf1_png"]) if "leaf1_png" in z.files else None      # (one leaf, cut from the model's picture)
        self.leader, self.scaff, self.upper, self.trunk = [], [], [], [s for s in self.segs if s.kind == "trunk"]


def quat_rot(q):
    """the rotation matrix of a quaternion x y z w"""
    x, y, z_, w = q
    return np.array([[1 - 2 * (y * y + z_ * z_), 2 * (x * y - z_ * w), 2 * (x * z_ + y * w)],
                     [2 * (x * y + z_ * w), 1 - 2 * (x * x + z_ * z_), 2 * (y * z_ - x * w)],
                     [2 * (x * z_ - y * w), 2 * (y * z_ + x * w), 1 - 2 * (x * x + y * y)]])


def make_tree(ctx_or_path=None, seed=1):
    """the tree to use: the 3D model's (apple_tree_source.npz among the block's inputs, or a path), else one grown
    from the seed"""
    path = None
    if isinstance(ctx_or_path, str):
        path = ctx_or_path
    elif ctx_or_path is not None:
        try:
            got = [f for f in (ctx_or_path.inputs.get("policy") or []) if str(f.name).lower().endswith("apple_tree_source.npz")]
            path = str(got[0].path) if got else None
        except Exception:      # noqa: BLE001
            path = None
    return MeshTree(path) if path else Tree(seed)


def choose_apples(tree, n=N_APPLES, seed=0, log=None):
    """hang candidates, then keep those the robot can reach: a rover station from where the arm holds the hand level
    in front of the apple, clear of itself, the tree and the other apples"""
    tree.hang_apples(n=5 * n, seed=seed)
    cands = list(tree.apples)
    probe = Orchard(tree)
    d = probe.d
    rest = [(sg, sg.p0.copy(), sg.R.copy()) for sg in tree.segs]
    for _ in range(300):            # (the tree settles under the apples)
        probe.step()
    probe.sync_wood()
    keep = []
    for k, a in enumerate(cands):
        c = d.xpos[probe.ab[k]].copy()
        probe.current = k
        ok = False
        for tr in TURNS:
            u = rot_axis((0, 0, 1), tr) @ unit(np.array([-c[0], -c[1], 0.0]))
            if not tree.corridor(c, -u, a[0]):
                continue
            for dth in (0.0, 0.1, -0.1, 0.2, -0.2):
                probe.set_rover(probe.station(c, u, dth))
                probe.mj.mj_forward(probe.m, d)
                if all(probe.posture(p, R_point(u), near=Q_STOW)[2] for p in (c - u * STANDOFF + u * DEEP, c + u * DEEP)):
                    ok = True
                    break
            if ok:
                break
        if ok:
            keep.append(a)
        if len(keep) >= n:
            break
    tree.apples = keep
    for sg, p0, R in rest:          # (the model is built from the tree at rest)
        sg.p0, sg.R = p0, R
    return keep


def seg_stiffness(s):
    """the joint stiffness (N m/rad) of a segment's two axes: the wood's bending stiffness EI over its length, at its
    base's radius; damping a few percent of critical"""
    r = s.r0
    EI = (WOOD_E_YOUNG if s.kind == "lateral" else WOOD_E) * math.pi * r ** 4 / 4.0
    return EI / s.L


def seg_mass(s):
    return WOOD_RHO * math.pi * ((s.r0 + s.r1) / 2) ** 2 * s.L


def body_of(tree, s):
    """the body a (drawn-only) segment belongs to"""
    while not s.body:
        s = tree.segs[s.parent]
    return s


# ── the physics model ───────────────────────────────────────────────────────────────────────────────────────────────
def tree_xml(tree):
    """the tree's bodies (nested as its segments are), its apples, the ring, the ground"""
    segs = tree.segs
    kids = {}
    for s in segs:
        if s.body:
            kids.setdefault(s.parent, []).append(s)
    wood = 'contype="1" conaffinity="2" condim="3" friction="0.9 0.01 0.001" rgba="0.36 0.27 0.19 1" group="0"'
    leaf = 'contype="0" conaffinity="0" group="1" density="0" rgba="0.24 0.42 0.16 1"'
    out = []
    apples_on = {}
    for k, (idx, f, spur, stem, r) in enumerate(tree.apples):
        apples_on.setdefault(idx, []).append(k)

    def emit(s, parent_R, parent_p):
        pos = parent_R.T @ (s.p0 - parent_p)
        q = mat_quat(parent_R.T @ s.R)
        out.append('<body name="seg%d" pos="%s" quat="%s">' % (s.idx, _f(pos), _f(q)))
        m = seg_mass(s)
        out.append('<inertial pos="0 0 %g" mass="%g" diaginertia="%g %g %g"/>' % (s.L / 2, m, m * s.L ** 2 / 12 + 1e-6, m * s.L ** 2 / 12 + 1e-6, m * s.r0 ** 2 / 2 + 1e-7))
        if s.joint:
            k = seg_stiffness(s)
            I = m * s.L ** 2 / 3
            arm = max(2e-4, 0.02 * k * (S.TIMESTEP * 6) ** 2)          # (keeps the stiffest joints stable at this step)
            c = 2 * 0.20 * math.sqrt(k * (I + arm))
            for ax, nm in (((1, 0, 0), "x"), ((0, 1, 0), "y")):
                out.append('<joint name="seg%d_%s" type="hinge" axis="%s" stiffness="%g" damping="%g" armature="%g" limited="false"/>' % (s.idx, nm, _f(ax), k, c, arm))
        out.append('<geom name="wood%d" type="capsule" fromto="0 0 0 0 0 %g" size="%g" %s/>' % (s.idx, s.L, (s.r0 + s.r1) / 2, wood))
        # the leaves, for the robot's camera: a few clumps
        lv = [l for t in [s] + [t for t in segs if not t.body and body_of(tree, t) is s] for l in t.leaves]
        for j in range(0, len(lv), 5):
            grp = lv[j:j + 5]
            c = np.mean([g[0] for g in grp], 0)
            out.append('<geom type="ellipsoid" size="0.05 0.045 0.03" pos="%s" %s/>' % (_f(s.R.T @ (c - s.p0)), leaf))
        for k in apples_on.get(s.idx, []):
            idx, f, spur, stem, r = tree.apples[k]
            sp = s.R.T @ (spur - s.p0)
            out.append('<body name="stem%d" pos="%s" quat="%s"><joint name="stem%d" type="ball" stiffness="0.02" damping="0.002" armature="1e-5"/>' % (k, _f(sp), _f(mat_quat(s.R.T)), k))
            out.append('<geom name="stem%d" type="capsule" fromto="0 0 0 0 0 %g" size="0.0018" mass="0.002" contype="0" conaffinity="0" rgba="0.35 0.28 0.15 1"/>' % (k, -stem))
            out.append('<site name="stem_tip%d" pos="0 0 %g" size="0.002"/></body>' % (k, -stem))
        for c in kids.get(s.idx, []):
            emit(c, s.R, s.p0)
        out.append('</body>')

    for s in kids.get(-1, []):
        emit(s, np.eye(3), np.zeros(3))
    return "\n".join(out)


def apples_xml(tree):
    out, eq = [], []
    for k, (idx, f, spur, stem, r) in enumerate(tree.apples):
        c = spur - np.array([0, 0, stem + r])
        out.append('<body name="apple%d" pos="%s"><freejoint name="apple%d"/>' % (k, _f(c), k))
        out.append('<geom name="apple%d" type="sphere" size="%g" density="%g" contype="1" conaffinity="3" condim="6" friction="0.8 0.01 0.002" solref="%s" rgba="0.75 0.12 0.08 1"/>' % (k, r, APPLE_RHO, S.OBJ_SOLREF))
        out.append('<site name="apple_top%d" pos="0 0 %g" size="0.002"/></body>' % (k, r))
        eq.append('<weld name="abscission%d" site1="stem_tip%d" site2="apple_top%d" solref="0.004 1"/>' % (k, k, k))
    return out, eq


def wall_blocks(seed=7):
    """the blocks of the low dry-stone wall round the bed: (centre, half sizes (along, across, up), yaw), course by
    course: two courses of rough-hewn blocks, their joints staggered, and a course of flatter cap stones"""
    rng = np.random.default_rng(seed)
    out = []
    z = 0.0
    for course, (hh, t, lo, hi) in enumerate(((0.088, WALL_T, 0.20, 0.30), (0.082, WALL_T * 0.96, 0.18, 0.28), (0.05, WALL_T * 1.08, 0.24, 0.34))):
        circ = 2 * math.pi * RING_R
        lens = []
        while sum(lens) < circ - lo:
            lens.append(rng.uniform(lo, hi))
        k = circ / sum(lens)                     # (the course closes on itself)
        lens = [L * k for L in lens]
        a = rng.uniform(0, 2 * math.pi)
        for L in lens:
            am = a + L / 2 / RING_R
            gap = 0.007
            h = hh * rng.uniform(0.92, 1.0)
            out.append((np.array([RING_R * math.cos(am), RING_R * math.sin(am), z + h / 2]),
                        np.array([L / 2 - gap, t / 2 * rng.uniform(0.94, 1.0), h / 2]), am + math.pi / 2 + rng.uniform(-0.03, 0.03), course))
            a += L / RING_R
        z += hh
    return out


def rover_xml():
    """the rover (a mocap body: its motion is set), its deck, wheels, lift column, mast with the camera, the crate"""
    g = 'contype="1" conaffinity="2" group="0"'
    v = 'contype="0" conaffinity="0" group="1" density="0"'
    cx, cy, cz = CRATE_LOCAL
    hx, hy = CRATE_HALF
    x = ['<body name="rover" mocap="true" pos="0 -1.4 0">',
         '<geom name="chassis" type="box" size="0.48 0.25 0.11" pos="0 0 0.25" rgba="0.95 0.72 0.06 1" %s/>' % g,
         '<geom name="deck" type="box" size="0.48 0.31 0.02" pos="0 0 0.38" rgba="0.25 0.27 0.3 1" %s/>' % g]
    for sx in (-1, 1):
        for sy in (-1, 1):
            x.append('<geom type="cylinder" size="%g %g" pos="%g %g %g" euler="1.5708 0 0" rgba="0.08 0.08 0.08 1" %s/>' % (WHEEL_R, WHEEL_W / 2, sx * WHEEL_X, sy * WHEEL_Y, WHEEL_R, v))
    x += ['<geom name="column" type="box" size="0.07 0.07 %g" pos="%s" rgba="0.85 0.86 0.88 1" %s/>' % ((ARM_LOCAL[2] - 0.40) / 2, _f((ARM_LOCAL[0], ARM_LOCAL[1], (ARM_LOCAL[2] + 0.40) / 2)), g),
          '<geom name="mast" type="cylinder" size="0.02 %g" pos="%s" rgba="0.2 0.2 0.22 1" %s/>' % ((CAM_LOCAL[2] - 0.40) / 2, _f((CAM_LOCAL[0], CAM_LOCAL[1] - 0.04, (CAM_LOCAL[2] + 0.40) / 2)), v),
          '<geom type="box" size="0.03 0.07 0.03" pos="%s" rgba="0.1 0.1 0.12 1" %s/>' % (_f(CAM_LOCAL), v),
          '<camera name="rover_cam" pos="%s" xyaxes="%s"/>' % (_f(CAM_LOCAL), _f(cam_xyaxes())),
          # the crate: its floor and walls
          '<geom name="crate_floor" type="box" size="%g %g 0.008" pos="%s" rgba="0.16 0.36 0.6 1" %s/>' % (hx, hy, _f((cx, cy, cz + 0.008)), g)]
    for p, s in (((hx, 0, CRATE_H / 2), (0.008, hy, CRATE_H / 2)), ((-hx, 0, CRATE_H / 2), (0.008, hy, CRATE_H / 2)),
                 ((0, hy, CRATE_H / 2), (hx, 0.008, CRATE_H / 2)), ((0, -hy, CRATE_H / 2), (hx, 0.008, CRATE_H / 2))):
        x.append('<geom type="box" size="%s" pos="%s" rgba="0.16 0.36 0.6 1" %s/>' % (_f(s), _f(np.array(p) + CRATE_LOCAL), g))
    x += ['<body name="arm_mount" pos="%s" euler="0 0 %g">' % (_f(ARM_LOCAL), ARM_YAW),
          '<geom name="arm_base" type="cylinder" size="0.076 0.02" pos="0 0 0.02" %s/>' % g,
          S.hand_xml(), '</body>', '</body>']
    return x


def cam_xyaxes():
    """the rover's camera looks across at the tree (its +y side), a little down"""
    look = unit(np.array([0.10, 1.0, -0.22]))
    xa = unit(np.cross(look, (0, 0, 1)))
    ya = np.cross(xa, look)
    return np.concatenate([xa, ya])


def model_xml(tree):
    segs_xml = tree_xml(tree)
    ap, eq = apples_xml(tree)
    st = wall_blocks()
    x = ['<mujoco model="apple_tree">', '<compiler angle="radian" autolimits="true"/>',
         '<option timestep="%g" integrator="implicitfast" cone="elliptic" impratio="%g"/>' % (S.TIMESTEP, S.IMPRATIO),
         '<visual><global offwidth="1280" offheight="720"/></visual>',
         '<default><geom solimp="0.95 0.99 0.001 0.5 2"/></default>', '<asset>', S.arm_meshes_xml(), '</asset>', '<worldbody>',
         '<geom name="ground" type="plane" size="8 8 0.1" rgba="0.17 0.2 0.25 1" contype="1" conaffinity="1"/>',
         '<geom name="soil" type="cylinder" size="%g %g" pos="0 0 %g" rgba="0.30 0.38 0.18 1" contype="1" conaffinity="1"/>' % (SOIL_R, SOIL_Z / 2, SOIL_Z / 2)]
    for k, (c, hs, yaw, course) in enumerate(st):
        x.append('<geom name="stone%d" type="box" size="%s" pos="%s" euler="0 0 %g" rgba="%s" contype="1" conaffinity="2"/>' % (
            k, _f(hs), _f(c), yaw, "0.62 0.6 0.55 1" if course < 2 else "0.7 0.68 0.63 1"))
    x.append(segs_xml)
    x += ap
    x += rover_xml()
    acts = "\n".join(l for l in S.actuators_xml().splitlines() if "a_belt" not in l)
    x += ['</worldbody>', '<contact>', S.gripper_contact_xml(),
          '<exclude body1="rover" body2="link1"/>', '<exclude body1="rover" body2="link2"/>', '</contact>',
          '<equality>', S.gripper_equality_xml()] + eq + ['</equality>', '<actuator>', acts, '</actuator>',
          '<sensor>'] + ['<touch name="t_%s" site="%s"/>' % (n, n) for n in S.TOUCH_SITES] + ['</sensor>', '</mujoco>']
    return "\n".join(x)


# ── the robot's motions ─────────────────────────────────────────────────────────────────────────────────────────────
SEEDS = list(itertools.product((0.0, 1.57, 3.14, -1.57), (-0.6, -1.2, -2.0), (-1.6, 1.6), (-1.5, 0.0, 1.5), (1.57, -1.57)))
Q_STOW = np.array([0.0, -2.2, 2.3, -1.65, -1.5708, 0.0])     # (the arm folded over the rover while it drives)


def R_point(u):
    """the hand level, its fingers pointing along u (horizontal): columns are the hand's x, y, z in the world (its z
    away from the fingers; its x horizontal: the finger pairs close level, side to side)"""
    z = -unit(np.array([u[0], u[1], 0.0]))
    y = np.array([0.0, 0.0, 1.0])
    return np.stack([np.cross(y, z), y, z], 1)


R_DOWN = np.eye(3)


class Orchard:
    """the tree, its apples, the rover and the arm in MuJoCo (CPU)"""

    def __init__(self, tree, log=print):
        import mujoco
        self.mj = mujoco
        self.tree = tree
        self.log = log
        self.m = mujoco.MjModel.from_xml_string(model_xml(tree))
        self.d = mujoco.MjData(self.m)
        m = self.m
        na = len(tree.apples)
        self.eq = [m.equality("abscission%d" % k).id for k in range(na)]
        self.stem_q = [m.joint("stem%d" % k).qposadr[0] for k in range(na)]
        self.ab = [m.body("apple%d" % k).id for k in range(na)]
        self.ag = [m.geom("apple%d" % k).id for k in range(na)]
        self.J = [m.joint("j%d" % (i + 1)).qposadr[0] for i in range(6)]
        self.Dv = [m.joint("j%d" % (i + 1)).dofadr[0] for i in range(6)]
        self.gs = m.site("grasp").id
        self.A = {m.actuator(i).name: i for i in range(m.nu)}
        self.lo = np.array([m.jnt_range[m.joint("j%d" % (i + 1)).id][0] for i in range(6)])
        self.hi = np.array([m.jnt_range[m.joint("j%d" % (i + 1)).id][1] for i in range(6)])
        self.touch_adr = [m.sensor("t_" + n).adr[0] for n in S.TOUCH_SITES]
        self.rover_b = m.body("rover").id
        self.mocap = m.body_mocapid[self.rover_b]
        self.cam = m.camera("rover_cam").id
        self.jseg = [s for s in tree.bodies() if s.joint]
        self.seg_b = [m.body("seg%d" % s.idx).id for s in self.jseg]
        self.seg_par = [m.body_parentid[b] for b in self.seg_b]
        # the breeze: drag on each jointed body's leaves (its own and its twigs'), 1/2 rho Cd A v^2, in gusts that travel
        # across the tree with the wind
        area = []
        for sg in self.jseg:
            nl = len(sg.leaves) + sum(len(t.leaves) for t in tree.segs if not t.body and body_of(tree, t) is sg)
            area.append(nl * 2 * 0.0022)
        self.wind_A = np.array(area)
        self.wind_dir = np.array([math.cos(BREEZE[2]), math.sin(BREEZE[2]), 0.0])
        self.wind_ph = np.array([float(np.dot(sg.at(0.5), self.wind_dir)) / 3.0 for sg in self.jseg])
        root = m.body("arm_mount").id
        hb = m.body("hand").id
        palm_b = [m.body("gripper_base").id] + [m.body("%s_base" % f).id for f in S.FINGER_NAMES]
        self.palm_geoms = set(g for g in range(m.ngeom) if m.geom_bodyid[g] in palm_b)
        # the 3D view's robot (ur_intelliman.robot.json.gz): the arm's six joints, the hand fixed, then one value per body
        # under the hand (its joint's angle; 0 for a body fixed on its parent), in the model's body order
        self.fq = []
        for b in range(m.nbody):
            par, top = b, False
            while par > 0:
                par = m.body_parentid[par]
                if par == hb:
                    top = True
                    break
            if b != hb and top:
                self.fq.append(int(m.jnt_qposadr[m.body_jntadr[b]]) if m.body_jntnum[b] > 0 else -1)
        self._armb = set(b for b in range(m.nbody) if self._under(b, root))
        self._handb = set(b for b in range(m.nbody) if self._under(b, hb))
        self.wood_g = set(m.geom("wood%d" % sg.idx).id for sg in tree.bodies() if sg.r0 >= THIN_PUSH)    # (stiff wood: the hand backs off it)
        self._appleb = set(self.ab)
        self._wood_b = [(sg, m.body("seg%d" % sg.idx).id) for sg in tree.bodies()]
        self.soft_wood = set(m.geom("wood%d" % sg.idx).id for sg in tree.bodies() if sg.joint and sg.r0 < 0.010)
        self.attached = [True] * na
        self.stored = {}            # apples in the crate: their place in it (crate frame)
        self.fill = CRATE_PRE       # apples already in the crate (from before, and the rounds before), drawn only
        self.aq_adr = [m.jnt_qposadr[m.body_jntadr[b]] for b in self.ab]
        self.av_adr = [m.jnt_dofadr[m.body_jntadr[b]] for b in self.ab]
        self.peak = [0.0] * na
        self.fstem = [0.0] * na
        self.detach = [None] * na
        self.q = Q_STOW.copy()
        self.arm_act = [self.A["a_j%d" % (i + 1)] for i in range(6)]
        self.jid = [int(np.flatnonzero(m.jnt_qposadr == a)[0]) for a in self.J]
        self.rv = np.array([R_PATH, 0.0, math.pi / 2])        # the rover: x, y, yaw
        self.wheel = 0.0
        self.track = 0.0
        self.current = None
        self.flex = S.FLEX_OPEN
        self.set_rover(self.rv)
        self.d.qpos[self.J] = self.q
        self.d.ctrl[[self.A["a_j%d" % (i + 1)] for i in range(6)]] = self.q
        for fn in S.FINGER_NAMES:
            self.d.ctrl[self.A["a_%s_flex" % fn]] = S.FLEX_OPEN
        mujoco.mj_forward(m, self.d)
        self._dd = mujoco.MjData(m)
        # (for the sounds: where each leaf spray sits on its branch's body, the arm's bodies, the last impacts)
        self.leaf_b, self.leaf_loc = np.zeros(0, int), np.zeros((0, 3))
        if getattr(tree, "lpos", None) is not None and len(tree.lpos):
            lb = np.array([m.body("seg%d" % body_of(tree, tree.segs[k]).idx).id for k in tree.lseg])
            self.leaf_b = lb
            self.leaf_loc = np.einsum("nji,nj->ni", self.d.xmat[lb].reshape(-1, 3, 3), tree.lpos - self.d.xpos[lb])
        self.arm_bodies = np.array(sorted(self._armb))
        self.snd = {"snap": -1.0, "thud": -1.0, "crate": -1.0}
        self.snd_v = 0.0
        self.vz_prev = np.zeros(na)
        self._snd_prev = None

    def _under(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    # ── the rover ───────────────────────────────────────────────────────────────────────────────────────────────────
    def set_rover(self, rv, d=None):
        d = self.d if d is None else d
        d.mocap_pos[self.mocap] = (rv[0], rv[1], 0.0)
        d.mocap_quat[self.mocap] = yaw_quat(rv[2])

    def arm_base(self, rv=None):
        rv = self.rv if rv is None else rv
        c, s = math.cos(rv[2]), math.sin(rv[2])
        return np.array([rv[0] + c * ARM_LOCAL[0] - s * ARM_LOCAL[1], rv[1] + s * ARM_LOCAL[0] + c * ARM_LOCAL[1], ARM_LOCAL[2]])

    def station(self, ac, u=None, dth=0.0, dr=0.0):
        """where the rover stops to pick the apple at ac coming in along u (in, level). The rover only ever runs on one
        circle, R_PATH round the trunk, its side with the arm towards the tree: the stop is the point of that circle
        from where the arm's base sits back along u from the apple (dth swings it along the circle; dr is unused, the
        path being fixed)"""
        if u is None:
            u = unit(np.array([-ac[0], -ac[1], 0.0]))
        ri = R_PATH - ARM_LOCAL[1]
        rb, lead = math.hypot(ri, ARM_LOCAL[0]), math.atan2(ARM_LOCAL[0], ri)   # (the arm base's circle, and its lead)
        a, w = np.array(ac[:2], float), -np.array(u[:2], float)
        w = w / (np.linalg.norm(w) + 1e-12)
        bq, cq = float(a @ w), float(a @ a) - rb * rb          # |a + t w| = rb, the far root (t > 0)
        disc = bq * bq - cq
        base = a + (-bq + math.sqrt(disc)) * w if disc >= 0 else unit(np.array([a[0], a[1], 0.0]))[:2] * rb
        th = math.atan2(base[1], base[0]) - lead + dth
        return np.array([R_PATH * math.cos(th), R_PATH * math.sin(th), th + math.pi / 2])

    # ── the stems ───────────────────────────────────────────────────────────────────────────────────────────────────
    def stem_force(self, k):
        d = self.d
        rows = np.flatnonzero((d.efc_type == self.mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == self.eq[k]))
        return float(np.linalg.norm(d.efc_force[rows[:3]])) if len(rows) else 0.0

    def stem_bend(self, k):
        q = self.d.qpos[self.stem_q[k]:self.stem_q[k] + 4]
        return 2.0 * math.acos(min(1.0, abs(float(q[0]))))

    def store(self, k):
        """apple k is in the crate: from now on it rides there, in the next free place (after the apples already in
        the crate from the rounds before)"""
        self.stored[k] = crate_slot(self.fill + len(self.stored), self.tree.apples[k][4])

    def ride(self):
        d = self.d
        c, s = math.cos(self.rv[2]), math.sin(self.rv[2])
        for k, pl in self.stored.items():
            a = self.aq_adr[k]
            d.qpos[a:a + 3] = (self.rv[0] + c * pl[0] - s * pl[1], self.rv[1] + s * pl[0] + c * pl[1], pl[2])
            d.qpos[a + 3:a + 7] = quat_mul(yaw_quat(self.rv[2]), np.array([math.cos(0.3 * k), 0, math.sin(0.3 * k), 0]))
            d.qvel[self.av_adr[k]:self.av_adr[k] + 6] = 0

    def breeze(self):
        """the wind's push on the leaves now (N per jointed body)"""
        t = float(self.d.time) - self.wind_ph
        v = BREEZE[0] + BREEZE[1] * (0.6 * np.sin(0.53 * t) + 0.4 * np.sin(1.37 * t + 1.1) + 0.25 * np.sin(3.1 * t + 0.4))
        return 0.5 * 1.2 * 0.6 * self.wind_A * v * np.abs(v)

    def arm_tick(self):
        """(once a control step) the arm's joint command follows the goal self.q as a critically damped spring with the
        goal's own speed fed forward (so a smooth motion is followed without lag), its speed held under ARM_VMAX and
        its acceleration under ARM_AMAX (as the UR's controller would): no jerks where a motion starts, stops or turns"""
        dt = CTRL
        q = np.array(self.q, float)
        if not hasattr(self, "qc"):
            self.qc, self.qv, self._qg = q.copy(), np.zeros(6), q.copy()
        vt = np.clip((q - self._qg) / dt, -ARM_VMAX, ARM_VMAX)
        self._qg = q
        w = 2 * math.pi * 2.2
        a = np.clip(w * w * (q - self.qc) + 2 * w * (vt - self.qv), -ARM_AMAX, ARM_AMAX)
        self._qc0 = self.qc.copy()
        self.qv = np.clip(self.qv + a * dt, -ARM_VMAX, ARM_VMAX)
        self.qc = self.qc + self.qv * dt
        self._sub = 0

    def limit_arm(self):
        """(each physics step) the joint command, eased from where it was to where the control step puts it"""
        if not hasattr(self, "qc"):
            self.d.ctrl[self.arm_act] = self.q
            return
        n = max(1, int(round(CTRL / self.m.opt.timestep)))
        self._sub = min(n, getattr(self, "_sub", n) + 1)
        f = self._sub / n
        self.d.ctrl[self.arm_act] = self._qc0 + f * (self.qc - self._qc0) if hasattr(self, "_qc0") else self.qc

    def step(self):
        self.limit_arm()
        if self.stored:
            self.ride()
        self.d.xfrc_applied[self.seg_b, :3] = self.breeze()[:, None] * self.wind_dir
        self.mj.mj_step(self.m, self.d)
        if self.d.time < 0.5:
            return
        for k in range(len(self.tree.apples)):
            if not self.attached[k]:
                continue
            th = self.stem_bend(k)
            a = self.m.opt.timestep / 0.03          # (the stem's pull, low-passed over 30 ms: a knock alone does not break it)
            self.fstem[k] += a * (self.stem_force(k) - self.fstem[k])
            fk = self.fstem[k]
            self.peak[k] = max(self.peak[k], fk)
            if fk > F_STRAIGHT + (F_BENT - F_STRAIGHT) * min(1.0, th / math.radians(60.0)):
                self.d.eq_active[self.eq[k]] = 0
                self.attached[k] = False
                self.detach[k] = (fk, math.degrees(th), float(self.d.time))
                self.snd["snap"] = float(self.d.time)

    def listen(self):
        """(once a control step) an apple that was falling and has just stopped: on the ground or in the crate"""
        d = self.d
        for k, b in enumerate(self.ab):
            if self.attached[k] or k in self.stored:
                self.vz_prev[k] = 0.0
                continue
            vz = float(d.qvel[self.av_adr[k] + 2])
            if self.vz_prev[k] < -0.6 and vz > -0.25:
                p = d.xpos[b]
                loc = crate_local(self.rv, p)
                where = "crate" if abs(loc[0]) < CRATE_HALF[0] + 0.02 and abs(loc[1]) < CRATE_HALF[1] + 0.02 and p[2] > 0.3 else "thud"
                if float(d.time) - self.snd[where] > 0.5:
                    self.snd[where] = float(d.time)
                    self.snd_v = min(1.0, -self.vz_prev[k] / 2.5)
            self.vz_prev[k] = vz

    def sound_item(self):
        """what the 3D view's sounds play from: leaves rubbed by the arm (rub), a stem snapping, an apple landing on
        the ground or in the crate (pulses, with how hard: tv), each joint's speed (jv) and the fingers' (fv)"""
        d = self.d
        t = float(d.time)
        pts = d.xpos[self.arm_bodies]
        if self._snd_prev is None:
            self._snd_prev = (t, pts.copy(), self.flex)
        t0, p0, f0 = self._snd_prev
        dt = max(1e-3, t - t0)
        v = np.linalg.norm(pts - p0, axis=1) / dt
        rub = 0.0
        if len(self.leaf_b):
            L = d.xpos[self.leaf_b] + np.einsum("nij,nj->ni", d.xmat[self.leaf_b].reshape(-1, 3, 3), self.leaf_loc)
            dd = np.linalg.norm(L[None, :, :] - pts[:, None, :], axis=2)          # (arm bodies x leaf sprays)
            near = (dd < 0.13).sum(1)
            rub = float(np.clip((near * np.clip(v / 0.25, 0, 1)).sum() / 6.0, 0, 1))
        k = self.current
        if k is not None and k < len(self.attached) and self.attached[k]:
            rub = min(1.0, rub + 0.6 * float(np.clip((self.fstem[k] - 3.0) / F_STRAIGHT, 0, 1)))     # (the branch shaking)
        jv = np.abs(getattr(self, "qv", np.zeros(6))) / ARM_VMAX
        fv = min(1.0, abs(self.flex - f0) / dt / 2.0)
        self._snd_prev = (t, pts.copy(), self.flex)
        pulse = lambda w: 1 if 0 <= t - self.snd[w] < 0.45 else 0
        return {"rub": round(rub, 2), "snap": pulse("snap"), "thud": pulse("thud"), "crate": pulse("crate"), "tv": round(self.snd_v, 2),
                "jv": [round(float(x), 2) for x in np.clip(jv, 0, 1)], "fv": round(fv, 2)}

    def sync_wood(self):
        """the tree's segments where the physics has them now (bent under the apples and their own weight), for the
        hand's corridor"""
        for sg, b in self._wood_b:
            sg.p0 = self.d.xpos[b].copy()
            sg.R = self.d.xmat[b].reshape(3, 3).copy()

    def rest_spurs(self):
        """where each apple's spur is with the tree at rest (for how far a pull bends its branch)"""
        self.spur0 = [self.d.xpos[self.m.body("stem%d" % k).id].copy() for k in range(len(self.tree.apples))]

    def branch_cm(self, k):
        if k is None or not hasattr(self, "spur0"):
            return 0.0
        return float(np.linalg.norm(self.d.xpos[self.m.body("stem%d" % k).id] - self.spur0[k])) * 100

    def touches(self):
        return np.array([self.d.sensordata[a] for a in self.touch_adr])

    def grip_n(self):
        return float(self.touches().sum())

    def palm_force(self, k):
        """the push (N) between the gripper's palm (its chassis) and apple k"""
        d, m = self.d, self.m
        f = np.zeros(6)
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == self.ag[k] and c.geom2 in self.palm_geoms) or (c.geom2 == self.ag[k] and c.geom1 in self.palm_geoms):
                self.mj.mj_contactForce(m, d, i, f)
                tot += abs(f[0])
        return tot

    # ── the arm ───────────────────────────────────────────────────────────────────────────────────────────────────────
    def ik(self, q, p_t, R_t, iters=30):
        mj, m, d = self.mj, self.m, self.d
        dd = self._dd
        dd.qpos[:] = d.qpos
        dd.mocap_pos[:] = d.mocap_pos
        dd.mocap_quat[:] = d.mocap_quat
        e = np.zeros(6)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            dd.qpos[self.J] = q
            mj.mj_kinematics(m, dd)
            mj.mj_comPos(m, dd)
            mj.mj_jacSite(m, dd, jp, jr, self.gs)
            Jm = np.vstack([jp[:, self.Dv], 0.4 * jr[:, self.Dv]])
            Re = R_t @ dd.site_xmat[self.gs].reshape(3, 3).T
            e = np.concatenate([p_t - dd.site_xpos[self.gs], 0.4 * 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])])
            q = q + np.clip(Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-4 * np.eye(6), e), -0.2, 0.2)
        return q, float(np.linalg.norm(e[:3]))

    def valid(self, qq, err):
        return err < 0.01 and -2.9 < qq[1] < -0.2 and 0.5 < abs(qq[2]) < 2.6 and abs(math.sin(qq[4])) > 0.35

    def posture(self, p_t, R_t, near=None):
        best = None
        for s0 in SEEDS:
            qq, err = self.ik(np.array(s0 + (0.0,)), p_t, R_t, 100)
            qq = np.clip(qq, self.lo, self.hi)
            cost = (err * 100 + 0.05 * float(np.abs(qq[3:5]).sum()) + 0.2 * max(0.0, 0.6 - abs(qq[2])) + 2.0 * max(0.0, abs(qq[2]) - 2.6)
                    + 2.0 * max(0.0, 0.7 - abs(math.sin(qq[4]))) + 0.5 * max(0.0, abs(qq[1] + 1.4) - 0.9))
            if not self.valid(qq, err) or self.clashes(qq):
                cost += 10.0
            if near is not None:
                if np.sign(qq[2]) != np.sign(near[2]):
                    cost += 5.0
                cost += 0.15 * float(np.abs(qq - near).sum())
            if best is None or cost < best[1]:
                best = (qq, cost, err)
        return best[0], best[2], best[1] < 10.0

    def clashes(self, q):
        mj, m = self.mj, self.m
        dd = self._dd
        dd.qpos[:] = self.d.qpos
        dd.mocap_pos[:] = self.d.mocap_pos
        dd.mocap_quat[:] = self.d.mocap_quat
        dd.qpos[self.J] = q
        mj.mj_forward(m, dd)
        n = 0
        for ci in range(dd.ncon):
            c_ = dd.contact[ci]
            b1, b2 = m.geom_bodyid[c_.geom1], m.geom_bodyid[c_.geom2]
            if not (b1 in self._armb or b2 in self._armb):
                continue
            ab = b1 if b1 in self._appleb else (b2 if b2 in self._appleb else None)
            if ab is not None:
                k = self.ab.index(ab)
                if self.attached[k] and k != self.current and c_.dist < 0.0:
                    n += 1          # (an apple still on the tree: the arm keeps off it, it would knock it down)
                continue
            if c_.dist < -0.002:
                g_ = c_.geom2 if b1 in self._armb else c_.geom1
                if g_ in self.soft_wood:
                    continue        # (a thin branch the arm brushes aside)
                n += 1
        return n

    def path_clear(self, q0, q1, k=20):
        return all(self.clashes(q0 + (j / k) * (q1 - q0)) == 0 for j in range(1, k + 1))

    def equiv(self, q, ref):
        """q with each joint turned by whole turns to where it is nearest ref, within the joint's range (the same
        pose of the arm; a goal past a joint's stop would leave the arm short of it)"""
        q = np.array(q, float)
        for i, jid in enumerate(self.jid):
            lo, hi = self.m.jnt_range[jid] if self.m.jnt_limited[jid] else (-1e9, 1e9)
            cands = [q[i] + 2 * math.pi * k for k in range(-2, 3)]
            cands = [c for c in cands if lo - 1e-6 <= c <= hi + 1e-6] or [min(max(q[i], lo), hi)]
            q[i] = min(cands, key=lambda c: abs(c - ref[i]))
        return q

    def plan(self, q0, q1):
        if self.path_clear(q0, q1):
            return [q1]
        for qv in (Q_STOW,):
            if self.path_clear(q0, qv) and self.path_clear(qv, q1):
                return [qv, q1]
        return [q1]

    def ctrl(self, p, R, flex, spread=(0.0, 0.0)):
        q_ik, _ = self.ik(self.q, p, R, 12)
        self.q = self.q + np.clip(q_ik - self.q, -0.05, 0.05)
        self.servo(flex, spread)

    def servo(self, flex, spread=(0.0, 0.0)):
        """the arm's goal (self.q, reached through the joints' speed and acceleration limits, step() by step()) and
        the fingers'"""
        d, A = self.d, self.A
        for fn in S.FINGER_NAMES:
            d.ctrl[A["a_%s_flex" % fn]] = flex
        d.ctrl[A["a_f1_spread"]], d.ctrl[A["a_f3_spread"]] = spread
        self.flex = flex

    # ── what the 3D view draws ────────────────────────────────────────────────────────────────────────────────
    def item(self):
        d = self.d
        arm = [round(float(a), 4) for a in d.qpos[self.J]] + [0.0] + [0.0 if s < 0 else round(float(d.qpos[s]), 4) for s in self.fq]
        tq = []
        for b, p in zip(self.seg_b, self.seg_par):
            q = quat_mul(quat_conj(d.xquat[p]), d.xquat[b]) if p > 0 else d.xquat[b]
            tq += [round(float(q[1]), 4), round(float(q[2]), 4), round(float(q[3]), 4), round(float(q[0]), 4)]
        ap, aq = [], []
        for b in self.ab:
            ap += [round(float(v), 4) for v in d.xpos[b]]
            q = d.xquat[b]
            aq += [round(float(q[1]), 4), round(float(q[2]), 4), round(float(q[3]), 4), round(float(q[0]), 4)]
        wd = round(math.degrees(self.wheel), 1)          # (not wrapped: the view would turn the wheels back a turn)
        yd = math.degrees(self.rv[2])
        if hasattr(self, "_yd"):
            yd = self._yd + ((yd - self._yd + 180.0) % 360.0 - 180.0)     # (no jump of 360 degrees: the view would spin it round)
        self._yd = yd
        rv = [round(float(self.rv[0]), 4), round(float(self.rv[1]), 4), round(yd, 2), wd, -wd]
        sc = [round(a[4] / 0.04, 3) for a in self.tree.apples]
        while len(sc) < N_APPLES:          # (the apples a round has not: out of sight)
            ap += [0.0, 0.0, -2.0]
            aq += [0.0, 0.0, 0.0, 1.0]
            sc.append(0.01)
        hp = [round(float(v), 4) for v in d.site_xpos[self.gs]]
        hq = mat_quat(d.site_xmat[self.gs].reshape(3, 3))
        out = self.sound_item()
        out.update({"arm": arm, "tq": tq, "ap": ap, "aq": aq, "as": sc, "rv": rv, "cf": int(self.fill),
                "hp": hp, "hq": [round(float(hq[1]), 4), round(float(hq[2]), 4), round(float(hq[3]), 4), round(float(hq[0]), 4)]})
        return out


def pick_all(o, pace=1.0, stream=None, stop=None, on_pick=None, on_event=None, spread=(0.0, 0.0)):
    """the rover goes round the tree and picks every apple still on it; per apple: drive, reach, deep grasp, pull,
    drop it in the crate (spread: the finger pairs; 0, parallel: the fingers close level, side to side)"""
    m, d = o.m, o.d
    st = {"wall0": time.time(), "t0": float(d.time), "n": 0}
    say = on_event or (lambda s: None)

    def tick():
        st["n"] += 1
        if stream is not None:
            stream(o, st["n"])
        if pace > 0:
            lag = st["wall0"] + (float(d.time) - st["t0"]) / pace - time.time()
            if lag > 0:
                time.sleep(lag)

    def run(n=1):
        for _ in range(n):
            o.arm_tick()
            for _ in range(int(round(CTRL / m.opt.timestep))):
                o.step()
            o.listen()
            tick()

    def settle(tmax=4.0):
        """until the arm's joints have caught up with their goal (the speed limits make them lag a little)"""
        for _ in range(int(tmax / CTRL)):
            if not hasattr(o, "qc") or (np.abs(o.q - o.qc).max() < 0.004 and np.abs(o.qv).max() < 0.05):
                return
            run()

    def move(p0, p1, Tm, flex0, flex1, R0, R1=None, until=None):
        R1 = R0 if R1 is None else R1
        n = max(1, int(Tm / CTRL))
        for kk in range(n):
            a = (kk + 1) / n
            a = a * a * (3 - 2 * a)          # (eased in and out)
            p = np.asarray(p0) + a * (np.asarray(p1) - np.asarray(p0))
            Rd = R1 @ R0.T
            ang = math.acos(max(-1.0, min(1.0, (np.trace(Rd) - 1) / 2)))
            R = rot_axis(np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]]), a * ang) @ R0 if ang > 1e-6 else R0
            o.ctrl(p, R, flex0 + a * (flex1 - flex0), spread)
            run()
            o.track = max(o.track, float(np.linalg.norm(d.site_xpos[o.gs] - p)))
            if until is not None and until():
                return kk + 1
        return n

    def jmove(q_goal, T, flex):
        q_goal = o.equiv(q_goal, o.q)
        for qg in o.plan(o.q.copy(), q_goal):
            qg = o.equiv(qg, o.q)
            q0 = o.q.copy()
            nq = max(1, int(T / CTRL))
            for kk in range(nq):
                a = (kk + 1) / nq
                a = a * a * (3 - 2 * a)
                o.q = q0 + a * (qg - q0)
                o.servo(flex, spread)
                run()
        settle()

    def drive(rv1, speed=0.35):
        """along the one circle round the tree, R_PATH from the trunk, the shorter way: a purely geometric path, its
        heading always the circle's tangent (arm side to the tree), forwards or backwards as a skid-steer rover runs,
        never turning on the spot; the arm folded"""
        wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
        a0, a1 = math.atan2(o.rv[1], o.rv[0]), math.atan2(rv1[1], rv1[0])
        da = wrap(a1 - a0)
        y0 = o.rv[2] + wrap((a0 + math.pi / 2) - o.rv[2])      # (continuous yaw for the wheels and the view)
        n = max(1, int(abs(da) * R_PATH / speed / CTRL) + 1)
        for kk in range(n):
            a = (kk + 1) / n
            s = a * a * (3 - 2 * a)
            new = np.array([R_PATH * math.cos(a0 + s * da), R_PATH * math.sin(a0 + s * da), y0 + s * da])
            step = new[:2] - o.rv[:2]
            o.wheel += float(np.dot(step, [math.cos(new[2]), math.sin(new[2])])) / WHEEL_R
            o.rv = new
            o.set_rover(o.rv)
            o.servo(S.FLEX_OPEN, spread)
            run()
        o.rv = np.array([R_PATH * math.cos(a1), R_PATH * math.sin(a1), y0 + da])
        o.set_rover(o.rv)

    def wood_touch():
        """the hand on stiff wood (a branch in the way), other than the apple's own branch, which it nudges"""
        own = o.own_wood
        for i in range(d.ncon):
            c_ = d.contact[i]
            b1, b2 = m.geom_bodyid[c_.geom1], m.geom_bodyid[c_.geom2]
            if (b1 in o._handb and c_.geom2 in o.wood_g and c_.geom2 != own) or (b2 in o._handb and c_.geom1 in o.wood_g and c_.geom1 != own):
                return True
        return False

    def in_hand(k):
        """where apple k is in the hand: (along the fingers: + deeper than the palm target, across)"""
        Rh = d.site_xmat[o.gs].reshape(3, 3)
        p = d.xpos[o.ab[k]] - (d.site_xpos[o.gs] + Rh[:, 2] * DEEP)
        return float(-np.dot(p, Rh[:, 2])), float(np.linalg.norm(p - np.dot(p, Rh[:, 2]) * Rh[:, 2]))

    def back_out(u, R):
        p = d.site_xpos[o.gs].copy()
        move(p, p - u * 0.14, 1.2, S.FLEX_OPEN, S.FLEX_OPEN, R)

    results = []
    order = sorted([k for k in range(len(o.tree.apples)) if o.attached[k]],
                   key=lambda k: math.atan2(d.xpos[o.ab[k]][1], d.xpos[o.ab[k]][0]) % (2 * math.pi))
    for k in order:
        if stop is not None and stop():
            break
        if not o.attached[k]:
            continue
        ab = o.ab[k]
        o.current = k
        o.own_wood = m.geom("wood%d" % o.tree.apples[k][0]).id
        t_start = float(d.time)
        r = o.tree.apples[k][4]
        c = d.xpos[ab].copy()
        say("Apple %d (%d mm, %.2f m up): driving round the tree to it" % (k + 1, round(r * 2000), c[2]))
        if np.linalg.norm(o.q - Q_STOW) > 0.05:
            jmove(Q_STOW, 1.6, S.FLEX_OPEN)
        # the approach: level and in towards the trunk, or turned a little either way if a branch is in the way; the
        # rover stops where the arm can take the apple so
        got, tries, palm, depth, how = False, 0, 0.0, None, "pull"
        o.sync_wood()
        c = d.xpos[ab].copy()
        clear_t = [tr for tr in TURNS if o.tree.corridor(c, -(rot_axis((0, 0, 1), tr) @ unit(np.array([-c[0], -c[1], 0.0]))), o.tree.apples[k][0])]
        # (the clear ways in first; if the branches have moved so none is, it still tries straight in and the two
        # nearest turns, feeling for wood as it goes)
        for turn in (clear_t or list(TURNS[:3])):
            c = d.xpos[ab].copy()
            u = rot_axis((0, 0, 1), turn) @ unit(np.array([-c[0], -c[1], 0.0]))
            R = R_point(u)
            st_ = None
            for dth, dr in ((0, 0), (0.1, 0), (-0.1, 0), (0.2, 0), (-0.2, 0), (0.3, 0), (-0.3, 0)):
                cand = o.station(c, u, dth, dr)
                o_rv = o.rv.copy()
                o.set_rover(cand)
                o.mj.mj_forward(m, d)
                q_pre, err, ok = o.posture(c - u * STANDOFF + u * DEEP, R, near=Q_STOW)
                o.set_rover(o_rv)
                o.mj.mj_forward(m, d)
                if ok:
                    st_, q_found = cand, q_pre.copy()
                    break
            if st_ is None:
                continue
            if tries >= 3:            # (three ways in at most: then it is left on the tree)
                break
            tries += 1
            if np.linalg.norm(o.q - Q_STOW) > 0.05:
                jmove(Q_STOW, 1.4, S.FLEX_OPEN)
            drive(st_)
            c = d.xpos[ab].copy()
            pre = c - u * STANDOFF + u * DEEP
            q_pre, err, ok = o.posture(pre, R, near=q_found)
            if not ok:
                # (the branches have shifted a little since: the posture found from the station, refined where it is)
                q_pre, err = o.ik(q_found, pre, R, 60)
                ok = o.valid(q_pre, err) and o.clashes(q_pre) == 0
            if not ok:
                continue
            jmove(q_pre, 2.0, S.FLEX_OPEN)
            move(pre, pre, 0.3, S.FLEX_OPEN, S.FLEX_OPEN, R)
            # in: level along u until the apple is at the palm (it gives way a little, its branch bending)
            c_in = d.xpos[ab].copy()
            deep = c_in + u * DEEP
            o.track = 0.0
            move(pre, deep + u * 0.045, max(0.6, (STANDOFF + 0.045) / 0.08), S.FLEX_OPEN, S.FLEX_OPEN, R,
                 until=lambda: o.palm_force(k) > 3.0 or float(np.dot(d.xpos[ab] - c_in, u)) > 0.035 or wood_touch())
            depth, off = in_hand(k)
            if wood_touch() or off > 0.025 or depth < -0.035:
                wood = wood_touch()
                say("Apple %d: %s; backing out" % (k + 1, "a branch in the way" if wood else "not centred in the gripper"))
                back_out(u, R)
                continue          # (another way in, if there is one)
            palm = o.palm_force(k)
            got = True
            break
        if not got:
            say("Apple %d: no clear way in for the hand; left on the tree" % (k + 1))
            continue
        say("Apple %d: deep in the gripper, %d mm from its palm; closing" % (k + 1, max(0, round(-depth * 1000))))
        hold = d.site_xpos[o.gs].copy()
        move(hold, hold, 0.9, S.FLEX_OPEN, 0.9, R)
        grip_close = float(o.grip_n())
        # off the tree: a straight pull, out from the trunk; if the stem holds, a turn of the wrist as it pulls
        p0 = d.site_xpos[o.gs].copy()
        move(p0, p0 - u * 0.22, 2.2, 0.9, 0.9, R, until=lambda: not o.attached[k])
        R_end = R
        if o.attached[k]:
            p1 = d.site_xpos[o.gs].copy()
            R_end = rot_axis(u, math.radians(85)) @ R
            move(p1, p1 - u * 0.04, 1.2, 0.9, 0.9, R, R_end, until=lambda: not o.attached[k])
            how = "pull and turn"
        detached = not o.attached[k]
        held = bool(np.linalg.norm(d.xpos[ab] - d.site_xpos[o.gs]) < 0.09)
        det = o.detach[k]
        if detached:
            say("Apple %d: off its spur at %.1f N (%s)%s" % (k + 1, det[0], how, "" if held else ", but it slipped"))
        else:
            say("Apple %d: its stem held; left on the tree" % (k + 1))
        p_now = d.site_xpos[o.gs].copy()
        cur_R = d.site_xmat[o.gs].reshape(3, 3).copy()
        move(p_now, p_now - u * 0.06 + np.array([0, 0, 0.05]), 0.6, 0.9, 0.9 if detached else S.FLEX_OPEN, cur_R)
        in_crate = False
        if detached and held:
            cr = crate_world(o.rv)
            # (over the crate with the wrist kept forward: folded back, the apple in the hand would knock the upper arm)
            q_drop, _, okd = o.posture(cr + np.array([0, 0, CRATE_H + 0.05]), R_DOWN, near=np.array([o.q[0], -0.9, 1.7, 0.8, 1.57, o.q[5]]))
            jmove(q_drop, 2.4, 0.9)
            p_d = d.site_xpos[o.gs].copy()
            move(p_d, p_d, 0.7, 0.9, S.FLEX_OPEN, R_DOWN)
            move(p_d, p_d + np.array([0, 0, 0.10]), 0.6, S.FLEX_OPEN, S.FLEX_OPEN, R_DOWN)
            run(15)
            pa = d.xpos[ab]
            loc = crate_local(o.rv, pa)
            in_crate = abs(loc[0]) < CRATE_HALF[0] and abs(loc[1]) < CRATE_HALF[1] and pa[2] < CRATE_LOCAL[2] + CRATE_H + 0.02
            if in_crate:
                say("Apple %d: in the crate" % (k + 1))
                o.store(k)
            else:
                say("Apple %d: missed the crate" % (k + 1))
        res = {"apple": k, "diameter_mm": round(r * 2000), "height_cm": round(float(c[2]) * 100), "approaches": tries, "palm_N": round(palm, 1),
               "depth_mm": round(-depth * 1000) if depth is not None else None, "detached": detached, "how": how, "held_after_detach": held,
               "in_crate": bool(in_crate), "detach_force_N": round(det[0], 1) if det else None, "stem_bend_deg": round(det[1], 0) if det else None,
               "peak_stem_pull_N": round(o.peak[k], 1), "grip_at_close_N": round(grip_close, 1),
               "seconds": round(float(d.time) - t_start, 1), "max_tracking_mm": round(o.track * 1000)}
        results.append(res)
        if on_pick is not None:
            on_pick(res)
    jmove(Q_STOW, 1.6, S.FLEX_OPEN)
    o.current = None
    return results


def crate_slot(n, r=0.04):
    """the n-th place in the crate (rover frame): 4 x 5 apples a layer, each layer set in the hollows of the one below,
    a little irregular as apples poured in lie"""
    lz, m = divmod(n, CRATE_ROW * 5)
    ix, iy = m % CRATE_ROW, m // CRATE_ROW
    h = (n * 2654435761) % 1000 / 1000.0
    jx, jy = 0.008 * math.sin(7.1 * n + 1.3), 0.008 * math.cos(5.3 * n + 0.4)
    sx = 0.018 if lz % 2 else 0.0
    return np.array([CRATE_LOCAL[0] - CRATE_HALF[0] + 0.048 + ix * 0.078 + sx + jx,
                     CRATE_LOCAL[1] - CRATE_HALF[1] + 0.048 + iy * 0.088 + (0.02 if lz % 2 else 0.0) + jy,
                     CRATE_LOCAL[2] + 0.016 + r + lz * 0.072 + 0.006 * h])


def crate_world(rv):
    c, s = math.cos(rv[2]), math.sin(rv[2])
    x, y, z = CRATE_LOCAL
    return np.array([rv[0] + c * x - s * y, rv[1] + s * x + c * y, z])


def crate_local(rv, p):
    c, s = math.cos(rv[2]), math.sin(rv[2])
    dx, dy = p[0] - rv[0], p[1] - rv[1]
    return np.array([c * dx + s * dy - CRATE_LOCAL[0], -s * dx + c * dy - CRATE_LOCAL[1]])


# ── pictures (PNG) and textures, made here (numpy only) ─────────────────────────────────────────────────────────────
def png(a):
    """PNG bytes of an image (h, w, 3 or 4), uint8"""
    import struct
    import zlib
    a = np.ascontiguousarray(a, np.uint8)
    h, w, c = a.shape
    raw = b"".join(b"\0" + a[i].tobytes() for i in range(h))

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6 if c == 4 else 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def noise(h, w, beta=2.0, seed=0, sx=1.0, sy=1.0, lo=1.0):
    """tileable fractal noise (0..1): white noise shaped as 1/f^beta in its spectrum; sx, sy stretch its features
    along x and y; lo drops the largest features"""
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(h, w)))
    fy = np.fft.fftfreq(h)[:, None] * h / sy
    fx = np.fft.fftfreq(w)[None, :] * w / sx
    r = np.sqrt(fx ** 2 + fy ** 2)
    r[0, 0] = 1.0
    amp = 1.0 / np.maximum(r, lo) ** (beta / 2)
    amp[0, 0] = 0
    n = np.real(np.fft.ifft2(f * amp))
    n -= n.min()
    return n / max(1e-9, n.max())


def normal_map(hgt, strength=4.0):
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * strength
    gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * strength
    n = np.stack([-gx, gy, np.ones_like(hgt)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def tex_bark(seed=1):
    """an old apple tree's bark: grey-brown, in long ridges split by deep fissures, the ridges cracked across into
    scaly plates that flake at their edges, a little lichen; its colour, relief (normal map), ambient occlusion (the
    fissures dark) and roughness"""
    h, w = 1024, 512
    base = noise(h, w, 2.2, seed, sx=1.0, sy=6.0)
    fine = noise(h, w, 1.4, seed + 1, sx=1.0, sy=3.0)
    ridges = 1.0 - np.abs(noise(h, w, 2.0, seed + 2, sx=1.3, sy=8.0) - 0.5) * 2         # (the long ridges)
    fiss = np.clip((ridges - 0.70) * 4.5, 0, 1) ** 1.3                                    # (the fissures between them)
    across = 1.0 - np.abs(noise(h, w, 2.2, seed + 5, sx=5.0, sy=0.8) - 0.5) * 2           # (cracks across the ridges)
    cross = np.clip((across - 0.86) * 7, 0, 1) * (1 - fiss)
    plate = noise(h, w, 2.6, seed + 6, sx=1.0, sy=2.0)
    flake = np.clip((plate - 0.62) * 5, 0, 1) * (1 - fiss)                                # (lifted plates)
    hgt = 0.45 * base + 0.18 * fine + 0.25 * flake - 0.85 * fiss - 0.4 * cross
    col = mix((118, 104, 88), (82, 68, 56), base)
    col = mix(col, (156, 148, 134), np.clip(fine - 0.5, 0, 1) * 1.4)                     # (grey, weathered)
    col = mix(col, (150, 112, 78), flake * 0.45)                                          # (fresh bark under a lifted plate)
    col = mix(col, (30, 23, 18), np.clip(fiss * 0.9 + cross * 0.7, 0, 1))
    lich = np.clip((noise(h, w, 2.6, seed + 3) - 0.70) * 5, 0, 1) * np.clip(noise(h, w, 1.0, seed + 4) * 1.6 - 0.4, 0, 1)
    col = mix(col, (128, 142, 104), lich * 0.55 * (1 - fiss))                             # (a little lichen)
    ao = np.clip(1.0 - 0.75 * fiss - 0.45 * cross + 0.1 * (base - 0.5), 0.15, 1.0)
    rough = np.clip(0.80 + 0.18 * fiss + 0.08 * (fine - 0.5) - 0.12 * lich, 0, 1)
    occ = np.dstack([ao, ao, ao]) * 255
    mr = np.dstack([np.zeros_like(rough), rough, np.zeros_like(rough)]) * 255
    return png(np.clip(col, 0, 255)), png(normal_map(hgt, 9.0)), png(np.clip(occ, 0, 255)), png(np.clip(mr, 0, 255))


def tex_leaf(seed=2):
    h, w = 512, 256
    y, x = np.mgrid[0:h, 0:w]
    v = 1.0 - (y + 0.5) / h                 # (0 at the petiole, 1 at the tip)
    xx = (x + 0.5) / w * 2 - 1
    t = np.clip((v - 0.06) / 0.94, 0, 1)
    width = 0.86 * np.sin(np.pi * t) ** 0.75 * (1 - 0.25 * t) * (1 + 0.035 * np.sin(t * 95))   # (an apple leaf: oval, pointed, serrate)
    inside = (np.abs(xx) < width) & (v > 0.06)
    petiole = (np.abs(xx) < 0.035) & (v <= 0.08)
    a = np.where(inside | petiole, 255, 0).astype(np.uint8)
    n = noise(h, w, 2.0, seed)
    col = mix((52, 92, 30), (86, 128, 46), np.clip(0.35 + 0.5 * n + 0.15 * np.abs(xx), 0, 1))
    rib = np.exp(-(xx / 0.035) ** 2)
    veins = np.zeros_like(xx)
    for k in range(1, 9):
        y0 = 0.1 + k * 0.1
        line = np.abs((v - y0) - np.abs(xx) * 0.55)
        veins = np.maximum(veins, np.exp(-(line / 0.012) ** 2) * (np.abs(xx) < width * 0.92))
    col = mix(col, (150, 176, 96), np.clip(rib * 0.8 + veins * 0.45, 0, 1))
    col = mix(col, (40, 70, 24), np.clip((np.abs(xx) / np.maximum(width, 1e-3) - 0.82) * 4, 0, 1) * inside)   # (darker edge)
    col = np.where(petiole[..., None], np.array([110, 120, 60]), col)
    return png(np.dstack([np.clip(col, 0, 255), a]))


def tex_apple(seed=3):
    h, w = 256, 512
    y, x = np.mgrid[0:h, 0:w]
    lat = (y + 0.5) / h                      # (0 the stem's end, 1 the calyx)
    lon = (x + 0.5) / w
    blush = np.clip(0.55 + 0.45 * np.cos(2 * np.pi * (lon - 0.15)) * 0.8 + (noise(h, w, 2.4, seed) - 0.5) * 0.9, 0, 1)
    streak = noise(h, w, 1.8, seed + 1, sx=1.0, sy=12.0)
    red = np.clip(blush * 0.85 + (streak - 0.5) * 0.6, 0, 1)
    col = mix((196, 178, 62), (170, 30, 26), red)
    col = mix(col, (120, 14, 18), np.clip(red - 0.75, 0, 1) * 2)
    rng = np.random.default_rng(seed)
    dots = np.zeros((h, w))
    for _ in range(900):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        dots[cy, cx] = 1
    dots = np.maximum(dots, np.roll(dots, 1, 1))
    col = mix(col, (225, 205, 150), dots * 0.7)                                             # (lenticels)
    pole = np.exp(-(lat / 0.08) ** 2) + np.exp(-((1 - lat) / 0.07) ** 2)
    col = mix(col, (120, 128, 52), np.clip(pole, 0, 1) * 0.8)
    return png(np.clip(col, 0, 255))


def tex_soil(seed=5):
    h = w = 512
    n = noise(h, w, 2.0, seed)
    col = mix((38, 28, 20), (64, 48, 34), n)
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    chips = np.zeros((h, w))
    for _ in range(420):                     # (bark mulch chips)
        cy, cx, a = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(0, np.pi)
        L, W = rng.uniform(6, 16), rng.uniform(2, 5)
        dy, dx = (y - cy + h / 2) % h - h / 2, (x - cx + w / 2) % w - w / 2
        u = dx * np.cos(a) + dy * np.sin(a)
        v = -dx * np.sin(a) + dy * np.cos(a)
        chips = np.maximum(chips, ((u / L) ** 2 + (v / W) ** 2 < 1) * rng.uniform(0.5, 1.0))
    col = mix(col, (92, 68, 46), chips * 0.7)
    return png(np.clip(col, 0, 255)), png(normal_map(n * 0.5 + chips * 0.6, 4.0))


def tex_stone(seed=6):
    """weathered limestone for the wall's blocks: a fine grain, darker veins, pits, a little moss and soil in the
    hollows; colour, relief and ambient occlusion"""
    h = w = 512
    n = noise(h, w, 2.4, seed)
    grain = noise(h, w, 0.9, seed + 1)
    vein = 1.0 - np.abs(noise(h, w, 2.2, seed + 2, sx=1.0, sy=3.5) - 0.5) * 2
    vein = np.clip((vein - 0.88) * 8, 0, 1)
    pits = np.clip((noise(h, w, 0.6, seed + 3) - 0.78) * 6, 0, 1)
    col = mix((150, 144, 132), (196, 188, 172), n)
    col = mix(col, (120, 114, 104), np.clip(grain - 0.55, 0, 1) * 1.2)
    col = mix(col, (104, 98, 90), vein * 0.6)
    col = mix(col, (70, 66, 60), pits * 0.8)
    moss = np.clip((noise(h, w, 2.8, seed + 4) - 0.72) * 3.5, 0, 1)
    col = mix(col, (92, 104, 62), moss * 0.55)
    hgt = 0.55 * n + 0.25 * grain - 0.5 * pits - 0.3 * vein
    ao = np.clip(1.0 - 0.6 * pits - 0.25 * vein, 0.3, 1.0)
    return png(np.clip(col, 0, 255)), png(normal_map(hgt, 6.0)), png(np.clip(np.dstack([ao] * 3) * 255, 0, 255))


def tex_grass_blade():
    """the grass blades' colours: four kinds side by side (u), from the base (v = 1) to the tip (v = 0)"""
    h, w = 128, 64
    v = 1.0 - (np.arange(h)[:, None] + 0.5) / h * np.ones((1, w))
    kind = (np.arange(w)[None, :] * 4 // w) * np.ones((h, 1))
    bases = np.array([(38, 72, 24), (46, 84, 28), (54, 88, 30), (60, 80, 34)], float)
    tips = np.array([(110, 158, 60), (128, 170, 70), (148, 172, 78), (176, 168, 96)], float)
    k = kind.astype(int)
    t = np.clip(v, 0, 1) ** 0.8
    col = bases[k] * (1 - t[..., None]) + tips[k] * t[..., None]
    return png(np.clip(col, 0, 255))


# ── 3D files (glTF binary: nodes, meshes, materials with their pictures) ────────────────────────────────────────────
class GLB:
    def __init__(self):
        self.nodes, self.meshes, self.materials, self.images, self.textures = [], [], [], [], []
        self.blobs, self.views, self.accs, self.off = [], [], [], 0

    def _blob(self, b, target=None):
        v = {"buffer": 0, "byteOffset": self.off, "byteLength": len(b)}
        if target:
            v["target"] = target
        self.views.append(v)
        b = b + b"\0" * (-len(b) % 4)
        self.blobs.append(b)
        self.off += len(b)
        return len(self.views) - 1

    def image(self, png_bytes, mime="image/png"):
        self.images.append({"bufferView": self._blob(bytes(png_bytes)), "mimeType": mime})
        self.textures.append({"source": len(self.images) - 1, "sampler": 0})
        return len(self.textures) - 1

    def material(self, name, color=(1, 1, 1), rough=0.8, metal=0.0, base=None, normal=None, alpha=False, double=False, nscale=1.0,
                 occlusion=None, mr=None, emissive=None, ext=None):
        """occlusion: a picture whose red is the ambient occlusion; mr: one whose green is the roughness and blue the
        metalness (glTF's metallicRoughness), each multiplied by rough and metal"""
        pbr = {"baseColorFactor": [float(c) ** 2.2 for c in color] + [1.0], "metallicFactor": metal, "roughnessFactor": rough}
        if base is not None:
            pbr["baseColorTexture"] = {"index": base}
        if mr is not None:
            pbr["metallicRoughnessTexture"] = {"index": mr}
        m = {"name": name, "pbrMetallicRoughness": pbr}
        if normal is not None:
            m["normalTexture"] = {"index": normal, "scale": nscale}
        if occlusion is not None:
            m["occlusionTexture"] = {"index": occlusion, "strength": 1.0}
        if emissive is not None:
            m["emissiveFactor"] = [float(c) ** 2.2 for c in emissive]
        if ext:
            m["extensions"] = ext
        if alpha:
            m["alphaMode"], m["alphaCutoff"] = "MASK", 0.5
        if double:
            m["doubleSided"] = True
        self.materials.append(m)
        return len(self.materials) - 1

    def mesh(self, prims):
        """prims: [(material, pos (n,3), nrm (n,3), uv (n,2), faces (m,3))]"""
        out = []
        for mat, pos, nrm, uv, f in prims:
            if len(f) == 0:
                continue
            pos, nrm, uv = (np.asarray(a, np.float32) for a in (pos, nrm, uv))
            f = np.asarray(f, np.uint32).reshape(-1)
            a = len(self.accs)
            for arr, typ in ((pos, "VEC3"), (nrm, "VEC3"), (uv, "VEC2")):
                self.accs.append({"bufferView": self._blob(arr.tobytes(), 34962), "componentType": 5126, "count": len(arr), "type": typ})
            self.accs[a]["min"], self.accs[a]["max"] = pos.min(0).tolist(), pos.max(0).tolist()
            self.accs.append({"bufferView": self._blob(f.tobytes(), 34963), "componentType": 5125, "count": len(f), "type": "SCALAR"})
            out.append({"attributes": {"POSITION": a, "NORMAL": a + 1, "TEXCOORD_0": a + 2}, "indices": a + 3, "material": mat})
        if not out:
            return None
        self.meshes.append({"primitives": out})
        return len(self.meshes) - 1

    def node(self, name, parent=-1, t=(0, 0, 0), q=(0, 0, 0, 1), mesh=None):
        n = {"name": name, "translation": [float(x) for x in t], "rotation": [float(x) for x in q]}
        if mesh is not None:
            n["mesh"] = mesh
        self.nodes.append(n)
        i = len(self.nodes) - 1
        if parent >= 0:
            self.nodes[parent].setdefault("children", []).append(i)
        return i

    def bytes(self):
        import struct
        roots = [i for i in range(len(self.nodes)) if not any(i in n.get("children", []) for n in self.nodes)]
        js = {"asset": {"version": "2.0", "generator": "IntelliMan picking"}, "scene": 0, "scenes": [{"nodes": roots}],
              "nodes": self.nodes, "meshes": self.meshes, "materials": self.materials, "accessors": self.accs,
              "bufferViews": self.views, "buffers": [{"byteLength": self.off}]}
        used = sorted({k for m in self.materials for k in m.get("extensions", {})})
        if used:
            js["extensionsUsed"] = used
        if self.images:
            js.update(images=self.images, textures=self.textures, samplers=[{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}])
        j = json.dumps(js, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        b = b"".join(self.blobs)
        return (struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(b)) + struct.pack("<I", len(j)) + b"JSON" + j
                + struct.pack("<I", len(b)) + b"BIN\0" + b)


def xyzw(q):
    return [q[1], q[2], q[3], q[0]]


class MeshBuf:
    """triangles gathered for one material"""

    def __init__(self):
        self.p, self.n, self.uv, self.f, self.k = [], [], [], [], 0

    def add(self, p, n, uv, f):
        self.p.append(np.asarray(p, float))
        self.n.append(np.asarray(n, float))
        self.uv.append(np.asarray(uv, float))
        self.f.append(np.asarray(f, int) + self.k)
        self.k += len(p)

    def prim(self, mat):
        if not self.p:
            return (mat, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), [])
        return (mat, np.concatenate(self.p), np.concatenate(self.n), np.concatenate(self.uv), np.concatenate(self.f))


def tube(R, p0, L, r0, r1, sides, rings, ufreq=1.0, bump=0.0, rng=None, flare=0.0, ext=0.0):
    """a tapered tube along R's z from p0 (in the frame its points are given in), its texture wrapped round it"""
    zs = np.linspace(-ext, L, rings + 1)
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    P, N, UV = [], [], []
    for z in zs:
        f = np.clip(z / L, 0, 1)
        r = r0 + (r1 - r0) * f + flare * max(0.0, 1 - z / (0.25 * L)) ** 2 * r0
        for a in ang:
            rr = r * (1 + (bump * math.sin(3 * a + 7 * z) if bump else 0.0))
            loc = np.array([rr * math.cos(a), rr * math.sin(a), z])
            P.append(p0 + R @ loc)
            N.append(R @ np.array([math.cos(a), math.sin(a), (r0 - r1) / max(L, 1e-6)]))
            UV.append((a / (2 * np.pi) * ufreq, z / 0.6))
    F = []
    for i in range(rings):
        for j in range(sides):
            a, b = i * (sides + 1) + j, (i + 1) * (sides + 1) + j
            F += [(a, a + 1, b), (b, a + 1, b + 1)]
    N = np.array(N)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    # (a cap on its end)
    c = len(P)
    P.append(p0 + R @ np.array([0, 0, L + 0.002]))
    N = np.vstack([N, R[:, 2]])
    UV.append((0.5, L / 0.6))
    top = rings * (sides + 1)
    F += [(top + j, top + j + 1, c) for j in range(sides)]
    return np.array(P), N, np.array(UV), np.array(F)


def leaf_quad(c, out, s, rng):
    """one leaf: a card 7.5 cm long hanging from c, turned out and up, a little curled"""
    L, W = 0.075 * s, 0.042 * s
    d = unit(out * 0.7 + rng.normal(0, 0.35, 3) + np.array([0, 0, -0.1]))
    side = unit(np.cross(d, rng.normal(0, 1, 3)))
    nrm = unit(np.cross(side, d))
    if nrm[2] < 0:
        nrm = -nrm
    curl = nrm * 0.008 * s
    p = [c, c + d * L * 0.5 - side * W / 2 + curl, c + d * L * 0.5 + side * W / 2 + curl, c + d * L]
    uv = [(0.5, 1.0), (0.0, 0.5), (1.0, 0.5), (0.5, 0.0)]
    return np.array(p), np.array([nrm] * 4), np.array(uv), np.array([(0, 1, 2), (1, 3, 2)])


def tree_glb(tree):
    """models/apple_tree.glb: a node per body of the tree (named seg<i>, its frame the body's; the 3D view turns it as
    the physics does) holding a node fol<i> with its wood, its twigs and its leaves (the 3D view stirs it in the wind)"""
    rng = np.random.default_rng(11)
    g = GLB()
    bark_c, bark_n, bark_o, bark_r = tex_bark()
    leaf_c = tex_leaf()
    m_bark = g.material("bark", (1, 1, 1), 1.0, 0.0, g.image(bark_c), g.image(bark_n), nscale=1.6, occlusion=g.image(bark_o), mr=g.image(bark_r))
    m_leaf = g.material("leaf", (1, 1, 1), 0.62, 0.0, g.image(leaf_c), alpha=True, double=True)
    idx_node = {}
    owned = {}
    for t in tree.segs:
        if not t.body:
            owned.setdefault(body_of(tree, t).idx, []).append(t)
    for s in tree.segs:
        if not s.body:
            continue
        bark, leaves = MeshBuf(), MeshBuf()
        for t in [s] + owned.get(s.idx, []):
            Rl = s.R.T @ t.R
            pl = s.R.T @ (t.p0 - s.p0)
            if t.kind == "trunk":
                sides, rings = 22, 10
            elif t.kind in ("scaffold", "leader"):
                sides, rings = 12, 5
            elif t.kind == "lateral":
                sides, rings = 8, 3
            else:
                sides, rings = 5, 1
            ext = t.r0 * 1.2 if t.parent >= 0 else 0.0
            P, N, UV, F = tube(Rl, pl, t.L, t.r0, t.r1, sides, rings, ufreq=max(1.0, round(2 * math.pi * t.r0 / 0.12)),
                               bump=0.06 if t.kind == "trunk" else 0.0, flare=0.6 if (t.kind == "trunk" and t.parent < 0) else 0.0, ext=ext)
            bark.add(P, N, UV, F)
            for (c, out, sz) in t.leaves:
                P, N, UV, F = leaf_quad(s.R.T @ (c - s.p0), s.R.T @ out, sz, rng)
                leaves.add(P, N, UV, F)
                # (a second leaf beside it: apple leaves come in small clusters)
                P2, N2, UV2, F2 = leaf_quad(s.R.T @ (c - s.p0), s.R.T @ unit(out + rng.normal(0, 0.6, 3)), sz * 0.85, rng)
                leaves.add(P2, N2, UV2, F2)
        mesh = g.mesh([bark.prim(m_bark), leaves.prim(m_leaf)])
        par = s.parent
        while par >= 0 and not tree.segs[par].body:
            par = tree.segs[par].parent
        if par < 0:
            t_, q_ = s.p0, mat_quat(s.R)
            pn = -1
        else:
            ps = tree.segs[par]
            t_, q_ = ps.R.T @ (s.p0 - ps.p0), mat_quat(ps.R.T @ s.R)
            pn = idx_node[par]
        idx_node[s.idx] = g.node("seg%d" % s.idx, pn, t_, xyzw(q_))
        g.node("fol%d" % s.idx, idx_node[s.idx], mesh=mesh)
    return g.bytes()


def mesh_tree_glb(tree):
    """models/apple_tree.glb from the 3D model's tree: a node seg<i> per branch segment (its frame the body's, turned
    as the physics turns it), holding fol<i> with that segment's share of the model's wood (smooth, its own UVs, its
    bark with the relief made from the bark picture) and its leaf cards (the 3D view stirs it in the wind)"""
    g = GLB()
    # (the bark made here: colour, relief, ambient occlusion in its fissures, roughness; on the model's own UVs)
    bc, bn, bo, bmr = tex_bark()
    m_bark = g.material("bark", (0.92, 0.9, 0.88), 1.0, 0.0, g.image(bc), g.image(bn), nscale=1.4, occlusion=g.image(bo), mr=g.image(bmr))
    single = tree.leaf1_png is not None
    m_leaf = g.material("leaves", (1, 1, 1), 0.6, 0.0, g.image(tree.leaf1_png if single else tree.leaf_png), alpha=True, double=True)
    rng = np.random.default_rng(5)
    P, F, UVv = tree.vpos, tree.faces, tree.vuv
    # smooth normals: shared by the corners at the same place (UV seams split the vertices)
    key = np.round(P * 1e4).astype(np.int64)
    _, grp = np.unique(key, axis=0, return_inverse=True)
    grp = grp.reshape(-1)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    Ng = np.zeros((grp.max() + 1, 3))
    for k in range(3):
        np.add.at(Ng, grp[F[:, k]], fn)
    N = Ng[grp]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    # each face to the segment most of its corners belong to
    fseg = np.array([np.bincount(tree.vseg[f], minlength=1).argmax() for f in F])
    card = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    idx_node = {}
    for s in tree.segs:
        fl = F[fseg == s.idx]
        prims = []
        if len(fl):
            used, inv = np.unique(fl.reshape(-1), return_inverse=True)
            prims.append((m_bark, (P[used] - s.p0) @ s.R, N[used] @ s.R, np.column_stack([UVv[used, 0], 1 - UVv[used, 1]]), inv.reshape(-1, 3)))
        lb, tb = MeshBuf(), MeshBuf()
        for c, q, sz in zip(tree.lpos[tree.lseg == s.idx], tree.lquat[tree.lseg == s.idx], tree.lsize[tree.lseg == s.idx]):
            Rq = quat_rot(q)
            if not single:
                pts = c + (card * sz) @ Rq.T
                lb.add((pts - s.p0) @ s.R, np.tile(Rq[:, 2] @ s.R, (4, 1)), np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.array([(0, 1, 2), (0, 2, 3)]))
                continue
            for kind, P_, N_, U_, F_ in leaf_spray(c, Rq, sz, rng):
                (tb if kind == "twig" else lb).add((P_ - s.p0) @ s.R, N_ @ s.R, U_, F_)
        prims.append(tb.prim(m_bark))
        prims.append(lb.prim(m_leaf))
        mesh = g.mesh(prims)
        if s.parent < 0:
            t_, q_, pn = s.p0, mat_quat(s.R), -1
        else:
            ps = tree.segs[s.parent]
            t_, q_, pn = ps.R.T @ (s.p0 - ps.p0), mat_quat(ps.R.T @ s.R), idx_node[s.parent]
        idx_node[s.idx] = g.node("seg%d" % s.idx, pn, t_, xyzw(q_))
        if mesh is not None:
            g.node("fol%d" % s.idx, idx_node[s.idx], mesh=mesh)
    return g.bytes()


def leaf_spray(c, Rq, sz, rng):
    """the leaves where the model has a leaf card (centre c, orientation Rq, half size sz): a thin twig up the card's
    middle and single leaves along it, alternately to each side, turned every way out of the card's plane, each
    folded a little along its midrib and drooping at its tip; [(kind, points, normals, uvs, faces)]"""
    ex, ey, ez = Rq[:, 0], Rq[:, 1], Rq[:, 2]
    up = np.array([0.0, 0.0, 1.0])
    a0 = c - ey * 0.7 * sz
    a1 = c + ey * 0.8 * sz + ex * rng.uniform(-0.15, 0.15) * sz + ez * rng.uniform(-0.2, 0.2) * sz
    out = []
    L = float(np.linalg.norm(a1 - a0))
    if L < 1e-4:
        return out
    td = (a1 - a0) / L
    P, N, U, F = tube(frame_z(td), a0, L, 0.0022, 0.0009, 5, 1)
    out.append(("twig", P, N, U, F))
    n = int(rng.integers(13, 19))
    for i in range(n):
        f = 0.12 + 0.88 * (i + rng.uniform(0, 0.6)) / n
        base = a0 + td * L * min(1.0, f)
        side = ex * (1 if i % 2 else -1)
        phi = rng.uniform(-1.2, 1.2)                      # (out of the card's plane, either way)
        d = unit(td * rng.uniform(0.35, 0.7) + side * math.cos(phi) + ez * math.sin(phi) + up * rng.uniform(0.0, 0.35))
        if i == n - 1:
            d = unit(td + up * 0.2 + rng.normal(0, 0.2, 3))   # (the last leaf at the twig's tip)
        Ll = rng.uniform(0.07, 0.10)
        W = Ll * 0.5
        sx = np.cross(d, up)
        sx = unit(sx if np.linalg.norm(sx) > 1e-3 else np.cross(d, ex))
        roll = rng.uniform(-0.6, 0.6)
        sx = rot_axis(d, roll) @ sx
        nv = unit(np.cross(sx, d))
        if nv[2] < 0:
            nv, sx = -nv, -sx
        fold, droop = rng.uniform(0.15, 0.4), rng.uniform(0.05, 0.3)
        P, N, Uv = [], [], []
        for j in range(3):                                  # (along: petiole to tip)
            v = j / 2
            for k in range(3):                              # (across: edge, midrib, edge)
                u = k / 2
                w = (u - 0.5) * W
                p = base + d * Ll * v + sx * w + nv * (fold * abs(w)) - up * (droop * v * v * Ll)
                P.append(p)
                N.append(unit(nv - sx * fold * np.sign(w) * 0.6 + d * droop * v * 0.5))
                Uv.append((u, 1.0 - v))
        Fl = []
        for j in range(2):
            for k in range(2):
                a_ = j * 3 + k
                Fl += [(a_, a_ + 1, a_ + 4), (a_, a_ + 4, a_ + 3)]
        out.append(("leaf", np.array(P), np.array(N), np.array(Uv), np.array(Fl)))
    return out


def tree_wind(tree):
    """how the 3D view stirs each body's twigs and leaves in the breeze (fol<i>: turned a few degrees about the branch
    and across it, relative to where the physics holds the branch): small twists and nods at the gusts' pace, a
    quicker flutter on top, the gusts reaching each branch as they cross the tree with the wind"""
    rng = np.random.default_rng(23)
    wd = np.array([math.cos(BREEZE[2]), math.sin(BREEZE[2]), 0.0])
    out = {}
    for s in tree.bodies():
        if s.kind == "trunk":
            continue
        if s.kind == "lateral" or s.r0 < 0.012:
            tw, bd = 4.0, 1.3
        elif s.r0 < 0.03:
            tw, bd = 1.8, 0.6
        else:
            tw, bd = 0.8, 0.25
        ph = float(np.dot(s.at(0.5), wd)) / 3.0
        a = rng.uniform(0, 2 * math.pi, 6)
        T = "(@t - %.3f)" % ph
        out["fol%d" % s.idx] = {"rotation": [
            {"expr": "%.2f * (0.6 * sin(1.9 * %s + %.2f) + 0.4 * sin(4.3 * @t + %.2f))" % (bd, T, a[0], a[1])},
            {"expr": "%.2f * (0.6 * sin(2.3 * %s + %.2f) + 0.4 * sin(3.7 * @t + %.2f))" % (bd, T, a[2], a[3])},
            {"expr": "%.2f * (0.7 * sin(1.6 * %s + %.2f) + 0.3 * sin(5.1 * @t + %.2f))" % (tw, T, a[4], a[5])}]}
    return out


def apple_glb():
    """models/apple.glb: an apple 80 mm across (scaled to each), its stem up (+z), a leaf on it"""
    g = GLB()
    m_skin = g.material("apple", (1, 1, 1), 0.38, 0.0, g.image(tex_apple()))
    m_stem = g.material("stem", (0.33, 0.24, 0.14), 0.8)
    m_leaf = g.material("leaf", (1, 1, 1), 0.62, 0.0, g.image(tex_leaf()), alpha=True, double=True)
    nl, na = 28, 40
    P, N, UV, F = [], [], [], []
    for i in range(nl + 1):
        th = math.pi * i / nl
        for j in range(na + 1):
            ph = 2 * math.pi * j / na
            # (an apple: a little flat, a dimple at the stem and at the calyx, five soft lobes below)
            r = 0.040 * (1 - 0.10 * math.exp(-(th / 0.32) ** 2) - 0.07 * math.exp(-((math.pi - th) / 0.30) ** 2)
                         + 0.012 * math.cos(5 * ph) * max(0.0, math.sin(th - 1.2)))
            z = r * math.cos(th) * 0.92
            p = np.array([r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph), z])
            P.append(p)
            N.append(unit(p / np.array([1, 1, 0.85]) + 1e-9))
            UV.append((j / na, i / nl))
    for i in range(nl):
        for j in range(na):
            a, b = i * (na + 1) + j, (i + 1) * (na + 1) + j
            F += [(a, b, a + 1), (a + 1, b, b + 1)]
    body = g.mesh([(m_skin, np.array(P), np.array(N), np.array(UV), np.array(F))])
    sp, sn, su, sf = tube(frame_z((0.1, 0.05, 1.0)), np.array([0, 0, 0.026]), 0.024, 0.0022, 0.0016, 6, 2)
    lp, ln, lu, lf = leaf_quad(np.array([0.002, 0, 0.044]), np.array([0.8, 0.3, 0.5]), 0.9, np.random.default_rng(4))
    stem = g.mesh([(m_stem, sp, sn, su, sf), (m_leaf, lp, ln, lu, lf)])
    root = g.node("apple", -1, mesh=body)
    g.node("stem", root, mesh=stem)
    return g.bytes()


def box_mesh(c, hs, R=np.eye(3), uvs=1.0):
    """a box (centre, half sizes) as 6 flat faces"""
    P, N, UV, F = [], [], [], []
    for ax in range(3):
        for sg in (-1, 1):
            n = np.zeros(3)
            n[ax] = sg
            u_ax, v_ax = [a for a in range(3) if a != ax]
            base = len(P)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[ax], p[u_ax], p[v_ax] = sg * hs[ax], du * hs[u_ax], dv * hs[v_ax]
                P.append(c + R @ p)
                N.append(R @ n)
                UV.append(((du + 1) / 2 * uvs, (dv + 1) / 2 * uvs))
            F += [(base, base + 1, base + 2), (base, base + 2, base + 3)] if sg > 0 else [(base, base + 2, base + 1), (base, base + 3, base + 2)]
    # (faces wound so their normals point out: fix by the normal)
    P, N, F = np.array(P), np.array(N), np.array(F)
    for i, f in enumerate(F):
        n = np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]])
        if np.dot(n, N[f[0]]) < 0:
            F[i] = (f[0], f[2], f[1])
    return P, N, np.array(UV), F


def cyl_mesh(c, R, r, h, sides=24, caps=True):
    """a cylinder along R's z, centred at c"""
    P, N, UV, F = [], [], [], []
    for k, z in enumerate((-h / 2, h / 2)):
        for j in range(sides + 1):
            a = 2 * math.pi * j / sides
            P.append(c + R @ np.array([r * math.cos(a), r * math.sin(a), z]))
            N.append(R @ np.array([math.cos(a), math.sin(a), 0]))
            UV.append((j / sides, k))
    for j in range(sides):
        F += [(j, j + 1, sides + 1 + j), (sides + 1 + j, j + 1, sides + 2 + j)]
    if caps:
        for sg in (-1, 1):
            base = len(P)
            P.append(c + R @ np.array([0, 0, sg * h / 2]))
            N.append(R @ np.array([0, 0, sg]))
            UV.append((0.5, 0.5))
            for j in range(sides + 1):
                a = 2 * math.pi * j / sides
                P.append(c + R @ np.array([r * math.cos(a), r * math.sin(a), sg * h / 2]))
                N.append(R @ np.array([0, 0, sg]))
                UV.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
            for j in range(sides):
                F.append((base, base + 1 + j, base + 2 + j) if sg > 0 else (base, base + 2 + j, base + 1 + j))
    return np.array(P), np.array(N), np.array(UV), np.array(F)


def tex_hazard():
    """black and yellow hazard stripes at 45 degrees, for a band 80 x 8 cm (u along it, v across), a thin black
    edge top and bottom"""
    h, w = 128, 1024
    y, x = np.mgrid[0:h, 0:w]
    band = ((x + (h - y) * 1.25) // 64) % 2 == 0
    col = np.where(band[..., None], np.array([238, 182, 16]), np.array([18, 18, 20]))
    edge = (y < 6) | (y >= h - 6)
    col = np.where(edge[..., None], np.array([18, 18, 20]), col)
    return png(col.astype(np.uint8))


def tex_tread():
    """aluminium tread plate for the deck: raised diagonal lozenges; its relief (normal map), the dark rings round each
    lozenge (ambient occlusion) and a brushed, scuffed finish (roughness, glTF's green; metal, blue)"""
    h = w = 512
    y, x = np.mgrid[0:h, 0:w] / float(h)
    hgt = np.zeros((h, w))
    for (cx, cy, a) in ((0.25, 0.25, 0.785), (0.75, 0.75, 0.785), (0.75, 0.25, -0.785), (0.25, 0.75, -0.785)):
        dx = (x - cx + 0.5) % 1 - 0.5
        dy = (y - cy + 0.5) % 1 - 0.5
        u = dx * math.cos(a) + dy * math.sin(a)
        v = -dx * math.sin(a) + dy * math.cos(a)
        hgt = np.maximum(hgt, np.clip(1 - ((u / 0.16) ** 2 + (v / 0.035) ** 2), 0, 1) ** 0.5)
    brush = noise(h, w, 0.5, 41, sx=8.0, sy=0.25)          # (fine streaks, one way)
    scuff = np.clip((noise(h, w, 3.0, 42) - 0.55) * 3, 0, 1)
    edge = np.clip(np.abs(np.gradient(hgt)[0]) + np.abs(np.gradient(hgt)[1]), 0, 0.2) * 5
    ao = np.clip(1.0 - 0.45 * edge - 0.15 * (hgt == 0) * scuff, 0.4, 1.0)
    rough = np.clip(0.55 + 0.35 * brush + 0.4 * scuff - 0.35 * hgt, 0.2, 1.0)     # (the lozenges' tops worn smooth)
    mr = np.dstack([np.zeros((h, w)), rough, np.ones((h, w))])
    return (png(normal_map(hgt + 0.03 * brush, 3.0)), png(np.clip(np.dstack([ao] * 3) * 255, 0, 255).astype(np.uint8)),
            png(np.clip(mr * 255, 0, 255).astype(np.uint8)))


def rover_glb():
    """models/rover.glb: the rover (origin on the ground under its centre, x forward, y to its arm's side): a yellow
    body with rounded edges, hazard stripes along its sides, black bumpers, lights, a lidar, e-stops, a tread-plate
    deck, its four big wheels (named wheel0..3, turning about y) clear of the body under black fenders, its lift
    column, mast and camera, and an industrial plastic crate on its deck"""
    g = GLB()
    rng = np.random.default_rng(31)
    m_yel = g.material("rover_yellow", (0.86, 0.62, 0.05), 0.52, 0.0)
    m_haz = g.material("hazard", (1, 1, 1), 0.45, 0.0, g.image(tex_hazard()))
    m_black = g.material("rubber_black", (0.06, 0.06, 0.065), 0.8, 0.0)
    m_dark = g.material("dark_grey", (0.2, 0.21, 0.23), 0.45, 0.4)
    tn, ta, tmr = tex_tread()
    tn, ta, tmr = g.image(tn), g.image(ta), g.image(tmr)
    # (the deck and the column's top plate: bare aluminium tread plate, polished on the lozenges, reflecting the room)
    m_deck = g.material("tread_plate", (0.86, 0.87, 0.89), 0.45, 1.0, normal=tn, nscale=1.2, occlusion=ta, mr=tmr)
    m_plate = g.material("arm_plate", (0.9, 0.91, 0.93), 0.32, 1.0, normal=tn, nscale=0.6, occlusion=ta, mr=tmr)
    m_panel = g.material("rover_panel", (0.74, 0.75, 0.78), 0.3, 1.0)
    m_alu = g.material("aluminium", (0.82, 0.83, 0.85), 0.22, 1.0)
    m_tire = g.material("tyre", (0.045, 0.045, 0.05), 0.88)
    m_rim = g.material("rim", (0.28, 0.29, 0.31), 0.35, 0.7)
    m_hub = g.material("hub", (0.72, 0.73, 0.75), 0.25, 0.9)
    m_crate = g.material("crate", (0.1, 0.28, 0.56), 0.22, 0.0,
                         ext={"KHR_materials_clearcoat": {"clearcoatFactor": 0.8, "clearcoatRoughnessFactor": 0.08}})
    m_glass = g.material("lens", (0.02, 0.03, 0.05), 0.05, 0.2)
    m_led = g.material("led", (0.2, 0.75, 1.0), 0.3, emissive=(0.1, 0.5, 0.8))
    m_white = g.material("headlight", (0.95, 0.95, 0.9), 0.2, emissive=(0.9, 0.9, 0.85))
    m_red = g.material("taillight", (0.8, 0.05, 0.04), 0.3, emissive=(0.6, 0.02, 0.02))
    m_stop = g.material("e_stop", (0.85, 0.06, 0.05), 0.35)
    B = {k: MeshBuf() for k in ("yel", "haz", "black", "dark", "deck", "plate", "panel", "alu", "crate", "glass", "led", "white", "red", "stop")}
    # the body: a yellow box with rounded edges, under the deck
    P, N, UV, F = block_mesh(np.array([0.47, 0.25, 0.115]), rng, n=5, rr=0.035, rough=0.0)
    B["yel"].add(P + np.array([0, 0, 0.245]), N, UV, F)
    # the deck: a tread plate a little wider than the body, over the wheels' inner halves
    B["deck"].add(*box_mesh(np.array([0, 0, 0.38]), (0.49, 0.31, 0.02), uvs=6.0))
    B["dark"].add(*box_mesh(np.array([0, 0, 0.358]), (0.485, 0.305, 0.004)))
    # hazard stripes along both sides, between the wheels, and on the ends
    for sy in (-1, 1):
        B["haz"].add(*box_mesh(np.array([0, sy * 0.2515, 0.26]), (0.13, 0.002, 0.04)))
        for sx in (-1, 1):
            B["black"].add(*box_mesh(np.array([sx * WHEEL_X, sy * 0.258, WHEEL_R]), (0.06, 0.008, 0.06)))      # (the motor's housing)
            B["dark"].add(*cyl_mesh(np.array([sx * WHEEL_X, sy * 0.29, WHEEL_R]), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float), 0.04, 0.06, 16))
    for sx in (-1, 1):
        B["haz"].add(*box_mesh(np.array([sx * 0.4715, 0, 0.30]), (0.002, 0.2, 0.025)))
    # the bumpers, black rubber, front and back, and the fenders over the wheels
    for sx in (-1, 1):
        P, N, UV, F = block_mesh(np.array([0.03, 0.24, 0.05]), rng, n=3, rr=0.015, rough=0.0)
        B["black"].add(P + np.array([sx * 0.485, 0, 0.19]), N, UV, F)
        for sy in (-1, 1):
            # (a fender: a curved black shell over the wheel's top, clear of the tyre)
            ang = np.linspace(math.radians(20), math.radians(160), 9)
            rf = WHEEL_R + 0.035
            for k in range(len(ang) - 1):
                a0, a1 = ang[k], ang[k + 1]
                am = (a0 + a1) / 2
                c = np.array([sx * WHEEL_X + rf * math.cos(am), sy * WHEEL_Y, WHEEL_R + rf * math.sin(am)])
                Rf = np.stack([np.array([-math.sin(am), 0, math.cos(am)]), np.array([0, 1.0, 0]), np.array([math.cos(am), 0, math.sin(am)])], 1)
                B["black"].add(*box_mesh(c, (rf * (a1 - a0) / 2 + 0.002, WHEEL_W / 2 + 0.018, 0.006), Rf))
    # lights: white strips at the front, red at the back, a 2D lidar in the front, e-stops at the back corners
    for sy in (-1, 1):
        B["white"].add(*box_mesh(np.array([0.4715, sy * 0.17, 0.33]), (0.003, 0.05, 0.012)))
        B["red"].add(*box_mesh(np.array([-0.4715, sy * 0.17, 0.33]), (0.003, 0.05, 0.012)))
        B["yel"].add(*cyl_mesh(np.array([-0.44, sy * 0.27, 0.41]), np.eye(3), 0.028, 0.02, 20))
        B["stop"].add(*cyl_mesh(np.array([-0.44, sy * 0.27, 0.432]), np.eye(3), 0.022, 0.024, 20))
    B["dark"].add(*box_mesh(np.array([0.465, 0, 0.255]), (0.012, 0.09, 0.03)))
    B["glass"].add(*cyl_mesh(np.array([0.475, 0, 0.255]), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float), 0.028, 0.012, 20))
    for k in range(5):                              # (a vent grille on each side)
        for sy in (-1, 1):
            B["dark"].add(*box_mesh(np.array([0.30 + k * 0.022, sy * 0.2515, 0.20]), (0.006, 0.002, 0.03)))
    # the lift column, its rails and top plate
    cx, cy = ARM_LOCAL[0], ARM_LOCAL[1]
    B["panel"].add(*box_mesh(np.array([cx, cy, (ARM_LOCAL[2] + 0.40) / 2]), (0.07, 0.07, (ARM_LOCAL[2] - 0.40) / 2)))
    B["plate"].add(*box_mesh(np.array([cx, cy, ARM_LOCAL[2] - 0.008]), (0.11, 0.11, 0.008), uvs=1.5))
    B["yel"].add(*box_mesh(np.array([cx, cy, 0.42]), (0.09, 0.09, 0.02)))
    for sx in (-1, 1):
        B["dark"].add(*box_mesh(np.array([cx + sx * 0.074, cy, (ARM_LOCAL[2] + 0.40) / 2]), (0.006, 0.05, (ARM_LOCAL[2] - 0.40) / 2)))
    # the mast, the camera on it, the lidar and the status light on top
    mx, my = CAM_LOCAL[0], CAM_LOCAL[1] - 0.04
    B["alu"].add(*cyl_mesh(np.array([mx, my, (CAM_LOCAL[2] + 0.40) / 2]), np.eye(3), 0.02, CAM_LOCAL[2] - 0.40))
    Rc = np.stack([cam_xyaxes()[:3], cam_xyaxes()[3:], np.cross(cam_xyaxes()[:3], cam_xyaxes()[3:])], 1)
    B["dark"].add(*box_mesh(CAM_LOCAL, (0.075, 0.025, 0.03), Rc))
    for sx in (-0.04, 0.04):
        B["glass"].add(*cyl_mesh(CAM_LOCAL + Rc @ np.array([sx, 0, 0.03]), Rc, 0.012, 0.006))
    B["dark"].add(*cyl_mesh(np.array([mx, my, CAM_LOCAL[2] + 0.07]), np.eye(3), 0.045, 0.06))
    B["led"].add(*cyl_mesh(np.array([mx, my, CAM_LOCAL[2] + 0.07]), np.eye(3), 0.046, 0.012))
    # the crate: an industrial stacking crate, ribbed outside, a rolled rim, a hand hole in each short end
    kx, ky, kz = CRATE_LOCAL
    hx, hy = CRATE_HALF
    t = 0.011
    cb = B["crate"]
    cb.add(*box_mesh(np.array([kx, ky, kz + 0.008]), (hx, hy, 0.008)))
    for p_, s_ in (((0, 0), (hx - 0.03, 0.004)), ((0, 0), (0.004, hy - 0.03))):            # (the floor's ribs)
        cb.add(*box_mesh(np.array([kx + p_[0], ky + p_[1], kz + 0.02]), (s_[0], s_[1], 0.004)))
    for sx in (-1, 1):                              # (long walls, facing x)
        cb.add(*box_mesh(np.array([kx + sx * (hx - t / 2), ky, kz + CRATE_H / 2]), (t / 2, hy, CRATE_H / 2)))
        for yy in np.linspace(-hy + 0.05, hy - 0.05, 7):
            cb.add(*box_mesh(np.array([kx + sx * (hx + 0.006), ky + yy, kz + CRATE_H / 2 - 0.01]), (0.006, 0.006, CRATE_H / 2 - 0.03)))
    hole_w, hole_h, hole_z = 0.065, 0.02, CRATE_H - 0.05
    for sy in (-1, 1):                              # (short ends, facing y, each with its hand hole)
        y0 = ky + sy * (hy - t / 2)
        cb.add(*box_mesh(np.array([kx, y0, kz + (hole_z - hole_h) / 2]), (hx, t / 2, (hole_z - hole_h) / 2)))
        cb.add(*box_mesh(np.array([kx, y0, kz + (hole_z + hole_h + CRATE_H) / 2]), (hx, t / 2, (CRATE_H - hole_z - hole_h) / 2)))
        for sx in (-1, 1):
            cb.add(*box_mesh(np.array([kx + sx * (hx + hole_w) / 2, y0, kz + hole_z]), ((hx - hole_w) / 2, t / 2, hole_h)))
        for xx in np.linspace(-hx + 0.05, hx - 0.05, 5):
            if abs(xx) > hole_w + 0.01:
                cb.add(*box_mesh(np.array([kx + xx, ky + sy * (hy + 0.006), kz + (hole_z - hole_h) / 2]), (0.006, 0.006, (hole_z - hole_h) / 2 - 0.02)))
    cb.add(*box_mesh(np.array([kx, ky + hy + 0.008, kz + CRATE_H - 0.012]), (hx + 0.014, 0.008, 0.012)))   # (the rim)
    cb.add(*box_mesh(np.array([kx, ky - hy - 0.008, kz + CRATE_H - 0.012]), (hx + 0.014, 0.008, 0.012)))
    cb.add(*box_mesh(np.array([kx + hx + 0.008, ky, kz + CRATE_H - 0.012]), (0.008, hy, 0.012)))
    cb.add(*box_mesh(np.array([kx - hx - 0.008, ky, kz + CRATE_H - 0.012]), (0.008, hy, 0.012)))
    cb.add(*box_mesh(np.array([kx, ky, kz + 0.012]), (hx + 0.008, hy + 0.008, 0.012)))      # (the foot band)
    mats = dict(yel=m_yel, haz=m_haz, black=m_black, dark=m_dark, deck=m_deck, plate=m_plate, panel=m_panel, alu=m_alu, crate=m_crate, glass=m_glass,
                led=m_led, white=m_white, red=m_red, stop=m_stop)
    chassis = g.mesh([B[k].prim(mats[k]) for k in B])
    root = g.node("rover", -1, mesh=chassis)
    # the wheels: chunky tyres with lugs, dark rims with spokes, a bright hub
    Ry = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)       # (a cylinder's axis along y)
    tire, rim, hub = MeshBuf(), MeshBuf(), MeshBuf()
    tire.add(*cyl_mesh(np.zeros(3), Ry, WHEEL_R - 0.008, WHEEL_W, 40))
    for j in range(24):
        a = 2 * math.pi * j / 24
        Rl = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        off = 0.022 if j % 2 else -0.022
        tire.add(*box_mesh(Rl @ np.array([0, off, WHEEL_R - 0.004]), (0.016, 0.03, 0.009), Rl))
    rim.add(*cyl_mesh(np.array([0, WHEEL_W / 2 + 0.001, 0]), Ry, WHEEL_R * 0.62, 0.006, 32))
    for j in range(5):
        a = 2 * math.pi * j / 5
        Rl = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        rim.add(*box_mesh(Rl @ np.array([0, WHEEL_W / 2 + 0.006, WHEEL_R * 0.33]), (0.014, 0.006, WHEEL_R * 0.26), Rl))
    hub.add(*cyl_mesh(np.array([0, WHEEL_W / 2 + 0.01, 0]), Ry, 0.035, 0.012, 20))
    wm = g.mesh([tire.prim(m_tire), rim.prim(m_rim), hub.prim(m_hub)])
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        # (a node to hold its place, then the wheel itself, which turns; the outer face out)
        q = [0, 0, 0, 1] if sy > 0 else [0, 0, 1, 0]
        h = g.node("wheel%d_at" % i, root, (sx * WHEEL_X, sy * WHEEL_Y, WHEEL_R), q)
        g.node("wheel%d" % i, h, mesh=wm)
    return g.bytes()


def vertex_normals(P, F):
    N = np.zeros_like(P)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def block_mesh(hs, rng, n=6, rr=0.012, rough=0.004):
    """a rough-hewn stone block (half sizes hs): a box with rounded, knocked edges and an uneven face, its texture laid
    on each face at 1 m = 2.5 repeats"""
    P, UV, F = [], [], []
    ph = rng.uniform(0, 6.28, 6)
    for ax in range(3):
        for sg in (-1, 1):
            u_ax, v_ax = [a_ for a_ in range(3) if a_ != ax]
            base = len(P)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.zeros(3)
                    p[ax], p[u_ax], p[v_ax] = sg, -1 + 2 * i / n, -1 + 2 * j / n
                    q = p * hs
                    core = np.clip(q, -(hs - rr), hs - rr)
                    d = q - core
                    dn = np.linalg.norm(d)
                    q = core + (d / dn * rr if dn > 1e-9 else 0)
                    bump = rough * (math.sin(q[0] * 41 + ph[0]) * math.sin(q[1] * 37 + ph[1]) + 0.6 * math.sin(q[2] * 53 + ph[2] + q[0] * 23))
                    nn = unit(q / np.maximum(hs, 1e-6) ** 2)
                    P.append(q + nn * bump)
                    UV.append((q[u_ax] * 2.5 + ph[3], q[v_ax] * 2.5 + ph[4]))
            for i in range(n):
                for j in range(n):
                    a_, b_ = base + i * (n + 1) + j, base + (i + 1) * (n + 1) + j
                    F += [(a_, b_, a_ + 1), (a_ + 1, b_, b_ + 1)]
    P, F = np.array(P), np.array(F)
    for i, f in enumerate(F):              # (wound outwards)
        if np.dot(np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]]), P[f[0]]) < 0:
            F[i] = (f[0], f[2], f[1])
    return P, vertex_normals(P, F), np.array(UV), F


def bed_z(r):
    """the soil's height in the bed at radius r: a low mound round the trunk"""
    return SOIL_Z + 0.03 * max(0.0, 1 - (r / SOIL_R) ** 2)


def grass_patches(seed=12):
    """the grass in the bed: tufts of blades between the trunk and the wall, gathered in patches (each a node the
    3D view stirs in the wind): [(patch centre (x, y), [(blade base (x, y), height, lean direction, lean, width, kind)])]"""
    rng = np.random.default_rng(seed)
    cell = 0.2
    patches = {}
    area = math.pi * ((SOIL_R - 0.03) ** 2 - 0.17 ** 2)
    ntuft = int(area * 380)
    for _ in range(ntuft):
        r = math.sqrt(rng.uniform(0.17 ** 2, (SOIL_R - 0.04) ** 2))
        a = rng.uniform(0, 2 * math.pi)
        c = np.array([r * math.cos(a), r * math.sin(a)])
        key = (int(math.floor(c[0] / cell)), int(math.floor(c[1] / cell)))
        tall = rng.uniform(0.6, 1.0)
        kind = int(rng.integers(0, 4))
        for _ in range(int(rng.integers(10, 22))):
            off = rng.normal(0, 0.018, 2)
            p = c + off
            if not (0.15 < np.hypot(*p) < SOIL_R - 0.025):
                continue
            ld = unit(np.array([off[0], off[1], 0.0]) + rng.normal(0, 0.01, 3) * np.array([1, 1, 0]) + 1e-6)
            patches.setdefault(key, []).append((p, 0.14 * tall * rng.uniform(0.45, 1.0), ld, rng.uniform(0.15, 0.6),
                                                rng.uniform(0.0028, 0.0048), kind if rng.uniform() < 0.8 else int(rng.integers(0, 4))))
    out = []
    for key, blades in sorted(patches.items()):
        cxy = np.mean([b[0] for b in blades], 0)
        out.append((cxy, blades))
    return out


def grass_mesh(cxy, blades, rng):
    """a patch's blades (each 4 rows of two points, narrowing to its tip, bending over as it rises), in the patch
    node's frame (origin on the soil at the patch's centre)"""
    z0 = bed_z(float(np.hypot(*cxy)))
    P, N, UV, F = [], [], [], []
    for (p, hgt, ld, lean, wd, kind) in blades:
        base = np.array([p[0] - cxy[0], p[1] - cxy[1], bed_z(float(np.hypot(*p))) - z0 - 0.008])
        side = unit(np.cross(ld, (0, 0, 1)) + rng.normal(0, 0.3, 3) * np.array([1, 1, 0]))
        k0 = len(P)
        u0 = (kind + 0.5) / 4
        for i in range(4):
            f = i / 3
            pt = base + np.array([0, 0, hgt * f]) + ld * (lean * hgt * f * f)
            w = wd * (1 - f) ** 0.9 + 0.0004
            tangent = unit(np.array([0, 0, 1.0]) + ld * 2 * lean * f)
            nrm = unit(np.cross(side, tangent))
            for sgn in (-1, 1):
                P.append(pt + side * w / 2 * sgn)
                N.append(nrm)
                UV.append((u0 + 0.06 * sgn, 1 - f))
        for i in range(3):
            a_ = k0 + 2 * i
            F += [(a_, a_ + 1, a_ + 2), (a_ + 1, a_ + 3, a_ + 2)]
    return np.array(P), np.array(N), np.array(UV), np.array(F)


def ground_glb():
    """models/orchard_ground.glb: the raised bed round the trunk (mulched soil, real grass blades in patches named
    grass<i> the 3D view stirs in the wind) and the low dry-stone wall that holds it; the floor round it is the
    3D view's own (the lab floor)"""
    g = GLB()
    sc, sn = tex_soil()
    tc, tn, to = tex_stone()
    m_soil = g.material("soil", (0.85, 0.85, 0.85), 0.98, 0.0, g.image(sc), g.image(sn), nscale=1.5)
    it, inn, io = g.image(tc), g.image(tn), g.image(to)
    # (darker than the limestone's picture, and a little glossy: the stone's worn faces catch the light)
    m_stone = [g.material("stone%d" % k, c, rgh, 0.0, it, inn, nscale=1.3, occlusion=io) for k, (c, rgh) in
               enumerate((((0.66, 0.66, 0.65), 0.5), ((0.6, 0.59, 0.56), 0.56), ((0.68, 0.65, 0.6), 0.48), ((0.56, 0.56, 0.55), 0.6)))]
    m_grass = g.material("grass", (1, 1, 1), 0.7, 0.0, g.image(tex_grass_blade()), double=True)
    # the soil: a low mound, its edge under the wall's inner face
    P, N, UV, F = [], [], [], []
    nr, na = 12, 72
    R0 = SOIL_R + 0.02
    for i in range(nr + 1):
        rr = R0 * i / nr
        for j in range(na + 1):
            a = 2 * math.pi * j / na
            P.append((rr * math.cos(a), rr * math.sin(a), bed_z(min(rr, SOIL_R))))
            N.append(unit(np.array([0.12 * rr / SOIL_R * math.cos(a), 0.12 * rr / SOIL_R * math.sin(a), 1.0])))
            UV.append((rr * math.cos(a) * 2.2, rr * math.sin(a) * 2.2))
    for i in range(nr):
        for j in range(na):
            a, b = i * (na + 1) + j, (i + 1) * (na + 1) + j
            F += [(a, b, a + 1), (a + 1, b, b + 1)]
    soil = (m_soil, np.array(P), np.array(N), np.array(UV), np.array(F))
    stones = [MeshBuf() for _ in m_stone]
    rng = np.random.default_rng(8)
    for c, hs, yaw, course in wall_blocks():
        P, N, UV, F = block_mesh(hs, rng, rr=0.014 if course < 2 else 0.01, rough=0.004 if course < 2 else 0.0025)
        Rz = rot_axis((0, 0, 1), yaw)
        stones[int(rng.integers(0, len(stones)))].add(P @ Rz.T + c, N @ Rz.T, UV, F)
    root = g.node("ground", -1, mesh=g.mesh([soil] + [st.prim(m) for st, m in zip(stones, m_stone)]))
    rng = np.random.default_rng(13)
    for i, (cxy, blades) in enumerate(grass_patches()):
        gm = g.mesh([(m_grass,) + grass_mesh(cxy, blades, rng)])
        g.node("grass%d" % i, root, (cxy[0], cxy[1], bed_z(float(np.hypot(*cxy)))), mesh=gm)
    return g.bytes()


def grass_wind():
    """the grass patches nodding in the gusts (a few degrees, the gusts crossing the bed with the wind)"""
    rng = np.random.default_rng(29)
    wd = np.array([math.cos(BREEZE[2]), math.sin(BREEZE[2])])
    out = {}
    for i, (cxy, blades) in enumerate(grass_patches()):
        ph = float(np.dot(cxy, wd)) / 2.5
        a = rng.uniform(0, 2 * math.pi, 4)
        T = "(@t - %.3f)" % ph
        # (leaning with the wind, x and y in the wind's direction)
        amp = 3.5
        lx, ly = -wd[1] * amp, wd[0] * amp
        out["grass%d" % i] = {"rotation": [
            {"expr": "%.2f * (0.55 + 0.45 * sin(1.7 * %s + %.2f)) + 0.8 * sin(4.1 * @t + %.2f)" % (lx, T, a[0], a[1])},
            {"expr": "%.2f * (0.55 + 0.45 * sin(1.7 * %s + %.2f)) + 0.8 * sin(3.6 * @t + %.2f)" % (ly, T, a[0], a[2])}, 0]}
    return out


# ── the rover's camera: what it sees (cast rays, coloured by what they hit), with the apple it is after boxed ──────
def camera_dirs(w=CAM_W, h=CAM_H, fovy=CAM_FOVY):
    fy = 0.5 * h / math.tan(math.radians(fovy) / 2)
    xs = (np.arange(w) + 0.5 - w / 2) / fy
    ys = -(np.arange(h) + 0.5 - h / 2) / fy
    X, Y = np.meshgrid(xs, ys)
    d = np.stack([X, Y, -np.ones_like(X)], -1)
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)


class RoverCamera:
    def __init__(self, o):
        self.o = o
        self.dirs = camera_dirs()
        self.n = len(self.dirs)
        m = o.m
        self.rgba = m.geom_rgba[:, :3].copy()
        self.groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
        rover = o.rover_b
        self.skip = np.array([m.geom_bodyid[g] == rover for g in range(m.ngeom)])   # (its own mast and crate: not seen)

    def picture(self):
        o = self.o
        m, d = o.m, o.d
        mj = o.mj
        pnt = d.cam_xpos[o.cam].copy()
        R = d.cam_xmat[o.cam].reshape(3, 3)
        vec = (self.dirs @ R.T).reshape(-1).copy()
        dist = np.zeros(self.n)
        gid = np.zeros(self.n, np.int32)
        mj.mj_multiRay(m, d, pnt, vec, self.groups, 1, o.rover_b, gid, dist, None, self.n, 20.0)
        hit = gid >= 0
        P = pnt + self.dirs @ R.T * np.where(hit, dist, 20.0)[:, None]
        P = P.reshape(CAM_H, CAM_W, 3)
        # normals from the points' neighbours, a sun, a sky
        dx = np.roll(P, -1, 1) - np.roll(P, 1, 1)
        dy = np.roll(P, -1, 0) - np.roll(P, 1, 0)
        nrm = np.cross(dx, dy)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
        view = -(self.dirs @ R.T).reshape(CAM_H, CAM_W, 3)
        nrm = np.where((np.sum(nrm * view, -1) < 0)[..., None], -nrm, nrm)
        sun = unit(np.array([0.4, -0.3, 0.85]))
        lam = np.clip(np.sum(nrm * sun, -1), 0, 1)
        col = self.rgba[np.maximum(gid, 0)].reshape(CAM_H, CAM_W, 3)
        img = col * (0.35 + 0.75 * lam)[..., None]
        dd = dist.reshape(CAM_H, CAM_W)
        fog = np.clip((dd - 3.0) / 10.0, 0, 0.6)[..., None]
        img = img * (1 - fog) + np.array([0.75, 0.82, 0.9]) * fog
        sky = mix((150, 190, 235), (215, 230, 245), np.linspace(0, 1, CAM_H)[:, None].repeat(CAM_W, 1)) / 255.0
        img = np.where(hit.reshape(CAM_H, CAM_W)[..., None], img, sky)
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        # the apple it is after: a box round it, and every apple it sees marked
        for k, b in enumerate(o.ab):
            if not o.attached[k]:
                continue
            p = R.T @ (d.xpos[b] - pnt)
            if p[2] > -0.1:
                continue
            fy = 0.5 * CAM_H / math.tan(math.radians(CAM_FOVY) / 2)
            u = int(CAM_W / 2 + p[0] / -p[2] * fy)
            v = int(CAM_H / 2 - p[1] / -p[2] * fy)
            rad = int(o.tree.apples[k][4] / -p[2] * fy * 1.35) + 2
            seen = (gid.reshape(CAM_H, CAM_W)[np.clip(v, 0, CAM_H - 1), np.clip(u, 0, CAM_W - 1)] == o.ag[k])
            colr = (255, 214, 0) if k == o.current else ((80, 255, 120) if seen else (120, 160, 140))
            th = 2 if k == o.current else 1
            for t in range(th):
                for (a0, a1, b0, b1, horiz) in ((u - rad, u + rad, v - rad - t, v - rad - t, True), (u - rad, u + rad, v + rad + t, v + rad + t, True),
                                                (v - rad, v + rad, u - rad - t, u - rad - t, False), (v - rad, v + rad, u + rad + t, u + rad + t, False)):
                    if horiz and 0 <= b0 < CAM_H:
                        img[b0, max(0, a0):max(0, min(CAM_W, a1 + 1))] = colr
                    if not horiz and 0 <= b0 < CAM_W:
                        img[max(0, a0):max(0, min(CAM_H, a1 + 1)), b0] = colr
        import base64
        return "data:image/png;base64," + base64.b64encode(png(img)).decode()


# ── the block's modes ─────────────────────────────────────────────────────────────────────────────────────────────
def scene_sounds():
    """the 3D view's sounds (all made by models_run): the birds and a faint breeze always; the rover's motors as it
    drives; each of the arm's joints and the fingers, barely there, as they turn; the leaves the arm brushes; a stem
    snapping; an apple landing on the ground, or in the crate"""
    ss = [{"id": "birds", "sound": "models/birds.wav", "volume": 0.2},
          {"id": "breeze", "sound": "models/breeze.wav", "volume": 0.08},
          {"id": "drive", "sound": "models/rover_motor.wav", "volume": {"expr": "0.32 * clamp(@tree.drive or 0, 0, 1)"}},
          {"id": "leaves", "sound": "models/leaves_rustle.wav", "volume": {"expr": "0.55 * clamp(@tree.rub or 0, 0, 1)"}},
          {"id": "fingers", "sound": "models/arm_joint.wav", "pitch": 1.7, "volume": {"expr": "0.04 * clamp(@tree.fv or 0, 0, 1)"}},
          {"id": "snap", "sound": "models/apple_snap.wav", "on": {"expr": "(@tree.snap or 0) > 0.5"}, "volume": 0.85},
          {"id": "thud", "sound": "models/apple_thud.wav", "on": {"expr": "(@tree.thud or 0) > 0.5"}, "volume": {"expr": "0.35 + 0.6 * (@tree.tv or 0.5)"}},
          {"id": "crate", "sound": "models/apple_crate.wav", "on": {"expr": "(@tree.crate or 0) > 0.5"}, "volume": {"expr": "0.3 + 0.6 * (@tree.tv or 0.5)"}}]
    for i in range(6):            # (each joint its own pitch: the big base and shoulder low, the wrists high)
        ss.append({"id": "joint%d" % (i + 1), "sound": "models/arm_joint.wav", "pitch": round(0.7 + 0.12 * i, 2),
                   "volume": {"expr": "0.035 * clamp(@tree.jv[%d] or 0, 0, 1)" % i}})
    return ss


def scene_file(tree):
    """models/orchard.scene.json: the 3D scene view's orchard: the lawn and the ring, the tree (each of its jointed
    nodes turned as the physics turns it, from the live channel tree), the apples, the rover with the arm on it"""
    jseg = [s for s in tree.bodies() if s.joint]
    def rest_q(s):
        par = s.parent
        while par >= 0 and not tree.segs[par].body:
            par = tree.segs[par].parent
        return xyzw(mat_quat(s.R if par < 0 else tree.segs[par].R.T @ s.R))

    # (each branch at rest until the live data comes, then as the physics turns it)
    parts = {"seg%d" % s.idx: {"quat": [{"expr": "@tree.tq[%d] == null ? %.5f : @tree.tq[%d]" % (4 * i + j, rq[j], 4 * i + j)} for j in range(4)]}
             for i, (s, rq) in enumerate((s, rest_q(s)) for s in jseg)}
    parts.update(tree_wind(tree))
    models = [{"id": "ground", "model": "models/orchard_ground.glb", "up": "z", "position": [0, 0, 0], "parts": grass_wind()},
              {"id": "tree", "model": "models/apple_tree.glb", "up": "z", "position": [0, 0, 0], "parts": parts},
              # (before the run's data comes: where the rover starts, on its path)
              {"id": "rover", "model": "models/rover.glb", "up": "z",
               "position": [{"expr": "@tree.rv[0] == null ? %.3f : @tree.rv[0]" % R_PATH}, {"expr": "@tree.rv[1] == null ? 0 : @tree.rv[1]"}, 0.0],
               "rotation": [0, 0, {"expr": "@tree.rv[2] == null ? 90 : @tree.rv[2]"}],
               "parts": {"wheel%d" % i: {"rotation": [0, "@tree.rv[%d]" % (3 if i in (0, 2) else 4), 0]} for i in range(4)}},
              {"id": "arm", "model": "models/ur_intelliman.robot.json.gz", "parent": "rover", "position": [float(x) for x in ARM_LOCAL],
               "rotation": [0, 0, math.degrees(ARM_YAW)], "joints": "@tree.arm", "angle_units": "rad"}]
    # the apples already in the crate (from before, and from the rounds before this one): drawn on the rover, as many
    # as the run says (cf)
    for i in range(CRATE_MAX):
        pl = crate_slot(i, 0.04)
        a_ = 0.9 * i
        qa = np.array([math.cos(a_ / 2), 0.3 * math.sin(a_ / 2), 0.5 * math.sin(a_ / 2), 0.81 * math.sin(a_ / 2)])
        models.append({"id": "crated%d" % i, "model": "models/apple.glb", "up": "z", "parent": "rover", "position": [round(float(v), 4) for v in pl],
                       "quat": [round(float(v), 4) for v in xyzw(qa / np.linalg.norm(qa))],
                       "scale": round(0.92 + 0.12 * ((i * 37) % 10) / 10, 3),
                       "visible": {"expr": "(@tree.cf == null ? %d : @tree.cf) > %d" % (CRATE_PRE, i)}})
    # the gripper's grasp point and frame (unseen): what the gripper cameras look at and ride with
    models.append({"id": "hand", "model": "models/apple.glb", "up": "z", "visible": False,
                   "position": [{"expr": "@tree.hp[%d] == null ? %.3f : @tree.hp[%d]" % (j, v, j)} for j, v in enumerate((R_PATH - 0.5, 0.0, 1.2))],
                   "quat": [{"expr": "@tree.hq[%d] == null ? %d : @tree.hq[%d]" % (j, 1 if j == 3 else 0, j)} for j in range(4)]})
    for k in range(N_APPLES):
        models.append({"id": "apple%d" % k, "model": "models/apple.glb", "up": "z",
                       "position": ["@tree.ap[%d]" % (3 * k + j) for j in range(3)], "quat": ["@tree.aq[%d]" % (4 * k + j) for j in range(4)],
                       "scale": "@tree.as[%d]" % k})
    return {"format": "esasim.scene/2", "title": "Apples from the tree", "units": "m", "up": "z",
            "renderer": {"bloom": {"strength": 0.15, "radius": 0.4, "threshold": 0.95}},
            "data": {"delay": 3.0, "smooth": 0.1, "events": "events"},
            # (the floor of the Robot Lab project's scenes: the studio, its slate floor with glowing lines, reflecting a little)
            # (the fill light from everywhere turned down, so the sun's shadows read: the backs of the stones, the
            # rover's sides, the arm under the canopy)
            "environment": {"sky": "studio", "ambient": 0.42, "ground": {"type": "checker", "size": 80, "tile": 0.5, "reflect": 0.3}},
            "lights": [{"type": "sun", "intensity": 3.4, "color": "#fff6e8", "elevation": 52, "azimuth": 135, "bias": -0.0004, "normal_bias": 0.004, "extent": 4.0}],
            "models": models,
            "sounds": scene_sounds(),
            "cameras": [{"id": "orchard", "label": "Whole tree", "type": "orbit", "position": [3.9, -3.6, 2.6], "look_at": [0.0, 0.0, 1.05]},
                        {"id": "rover", "label": "Around the rover", "type": "orbit", "target": "arm", "distance": 3.0},
                        {"id": "follow", "label": "Behind the rover", "type": "attached", "parent": "rover", "position": [-1.5, -1.6, 1.9], "look": [1.0, 1.75, -0.62]},
                        # (the gripper: orbiting the grasp point as it moves, and riding on the wrist, over the fingers)
                        {"id": "gripper", "label": "Gripper", "type": "orbit", "target": "hand", "distance": 0.55, "fov": 40},
                        {"id": "wrist", "label": "Over the fingers", "type": "attached", "parent": "hand", "position": [0.0, 0.17, 0.2], "look": [0.0, -0.19, -0.24], "up": [0, 1, 0], "fov": 55},
                        {"id": "rovercam", "label": "Rover's camera", "type": "attached", "parent": "rover", "position": [float(v) for v in CAM_LOCAL], "look": [0.10, 1.0, -0.22], "fov": CAM_FOVY},
                        {"id": "canopy", "label": "Canopy", "type": "orbit", "position": [1.8, -1.6, 1.7], "look_at": [0.0, 0.0, 1.3]}],
            "start": "orchard", "overlay": [{"type": "events", "at": "top-right", "count": 4}]}


# ── the sounds, made here (numpy only) ──────────────────────────────────────────────────────────────────────────
def rover_motor_wav(seconds=3.0, sr=22050):
    """the rover's drive, a seamless loop: its four hub motors' electric whine (with the inverter's tone over it), the
    gearboxes, and the lugged tyres on the ground (a soft crunch, pulsing as the lugs come round); 16-bit mono"""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(3)
    f = lambda hz: round(hz * seconds) / seconds          # (whole cycles in the loop: no click where it repeats)
    x = np.zeros(n)
    for hz, a in ((f(118), 0.30), (f(236), 0.20), (f(354), 0.10), (f(472), 0.06)):       # (the motors)
        x += a * np.sin(2 * np.pi * hz * t + rng.uniform(0, 6.28))
    x += 0.07 * np.sin(2 * np.pi * f(1240) * t) + 0.04 * np.sin(2 * np.pi * f(2480) * t)  # (the inverter)
    x += 0.10 * np.sin(2 * np.pi * f(610) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * f(7) * t))   # (the gears)
    spec = np.fft.rfft(rng.normal(0, 1, n))               # (the ground: noise shaped round 300 to 2500 Hz, looped)
    fr = np.fft.rfftfreq(n, 1 / sr)
    spec *= np.exp(-((np.log(fr + 1) - np.log(900)) ** 2) / 1.2)
    crunch = np.fft.irfft(spec, n)
    crunch /= np.abs(crunch).max()
    lugs = 0.55 + 0.45 * np.clip(np.sin(2 * np.pi * f(11) * t), 0, 1) ** 2
    x += 0.35 * crunch * lugs
    x *= 0.92 + 0.08 * np.sin(2 * np.pi * f(1.0 / seconds * 2) * t)
    return _wav(0.85 * x / np.abs(x).max(), sr)


def _wav(x, sr):
    """16-bit mono WAV bytes of x (-1..1)"""
    import wave, io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _band(x, sr, lo, hi):
    """x band-passed between lo and hi Hz (smooth edges), by its spectrum (circular: a loop stays seamless)"""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    g = 1.0 / (1 + (lo / np.maximum(f, 1e-3)) ** 4) / (1 + (f / hi) ** 4)
    return np.fft.irfft(X * g, len(x))


def _norm(x, peak=0.9):
    return peak * x / (np.abs(x).max() + 1e-12)


def _reverb(x, sr, t60=0.35, mix=0.25, seed=0):
    """a little room (or open air) round x: convolved with decaying noise, circularly (loops stay seamless)"""
    rng = np.random.default_rng(seed)
    n = int(t60 * sr)
    ir = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
    ir = _band(ir, sr, 300, 6000)
    ir /= np.sqrt((ir ** 2).sum()) + 1e-12
    L = len(x)
    wet = np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ir, L), L)
    return (1 - mix) * x + mix * wet * np.abs(x).max() / (np.abs(wet).max() + 1e-12)


def snd_leaves(seconds=4.0, sr=22050, seed=1):
    """leaves brushing past the arm: a dry, crisp rustle of many small rubs and ticks, a seamless loop"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    x = np.zeros(n)
    for _ in range(int(seconds * 260)):           # (each leaf's rub: a short burst of hiss)
        L = int(rng.uniform(0.004, 0.035) * sr)
        s = int(rng.integers(0, n))
        b = rng.normal(0, 1, L) * np.hanning(L) ** rng.uniform(0.5, 2.0) * rng.uniform(0.1, 1.0) ** 2
        x[(s + np.arange(L)) % n] += b
    for _ in range(int(seconds * 40)):            # (ticks: a leaf's edge, a twig)
        L = int(0.002 * sr)
        s = int(rng.integers(0, n))
        x[(s + np.arange(L)) % n] += rng.normal(0, 1, L) * np.exp(-np.arange(L) / (0.0004 * sr)) * rng.uniform(0.5, 2.0)
    x = _band(x, sr, 1400, 7500)
    t = np.arange(n) / sr
    x *= 0.7 + 0.3 * np.sin(2 * np.pi * 1.0 / seconds * 3 * t) ** 2
    return _wav(_norm(x, 0.8), sr)


def snd_snap(sr=22050, seed=2):
    """the apple's stem giving way: a fibrous crack, a woody pop, then the branch springing back through its leaves"""
    rng = np.random.default_rng(seed)
    n = int(0.9 * sr)
    t = np.arange(n) / sr
    x = np.zeros(n)
    for k in range(6):                            # (the fibres tearing: a quick ragged burst of clicks)
        s = int((0.004 + 0.006 * k + rng.uniform(0, 0.004)) * sr)
        L = int(0.006 * sr)
        x[s:s + L] += rng.normal(0, 1, L) * np.exp(-np.arange(L) / (0.0012 * sr)) * (1.0 - 0.1 * k)
    x = _band(x, sr, 900, 9000) * 1.4
    pop = np.sin(2 * np.pi * (240 * t - 60 * t ** 2)) * np.exp(-t / 0.028) * (t > 0.01)
    x += 0.8 * pop                                # (the apple jerking free)
    sw = _band(rng.normal(0, 1, n), sr, 1800, 7000) * np.exp(-np.maximum(t - 0.05, 0) / 0.11) * (t > 0.04)
    sw *= 0.6 + 0.4 * np.sin(2 * np.pi * 9 * t) ** 2
    x += 0.45 * sw                                # (the branch whipping back, its leaves shaking)
    return _wav(_norm(_reverb(x, sr, 0.3, 0.15)), sr)


def snd_thud(sr=22050, seed=3):
    """an apple landing on the mulch or the floor: a soft, low, dull thump, a little scatter of mulch"""
    rng = np.random.default_rng(seed)
    n = int(0.5 * sr)
    t = np.arange(n) / sr
    f = 95 * np.exp(-t / 0.08) + 55
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.05)
    knock = _band(rng.normal(0, 1, n), sr, 80, 700) * np.exp(-t / 0.012)
    grit = _band(rng.normal(0, 1, n), sr, 1500, 6000) * np.exp(-t / 0.04) * 0.15
    roll = np.zeros(n)                            # (a short bounce)
    s = int(0.11 * sr)
    roll[s:] = body[:n - s] * 0.25
    return _wav(_norm(body + 0.7 * knock + grit + roll), sr)


def snd_crate(sr=22050, seed=4):
    """an apple dropped into the plastic crate: a hollow plastic knock (the crate's panels ringing briefly), the
    apple's own dull thump, a small knock against the apples already there"""
    rng = np.random.default_rng(seed)
    n = int(0.6 * sr)
    t = np.arange(n) / sr
    x = np.zeros(n)
    for f, a, tau in ((182, 1.0, 0.07), (347, 0.7, 0.05), (611, 0.5, 0.035), (987, 0.35, 0.025), (1530, 0.2, 0.015)):
        x += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3)) * np.exp(-t / tau)
    x += 0.9 * _band(rng.normal(0, 1, n), sr, 100, 1200) * np.exp(-t / 0.008)
    x += 0.8 * np.sin(2 * np.pi * np.cumsum(110 * np.exp(-t / 0.05) + 70) / sr) * np.exp(-t / 0.04)
    s = int(0.07 * sr)                            # (rolling against the others)
    x[s:] += (np.sin(2 * np.pi * 260 * t) * np.exp(-t / 0.02) * 0.35)[:n - s]
    return _wav(_norm(_reverb(x, sr, 0.25, 0.12, seed)), sr)


def snd_joint(seconds=2.0, sr=22050, seed=5):
    """one of the arm's joints turning: the servo motor's soft whine and its harmonic drive's hum (played very quietly,
    at a pitch of its own for each joint), a seamless loop"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f = lambda hz: round(hz * seconds) / seconds
    x = np.zeros(n)
    for hz, a in ((f(410), 0.5), (f(820), 0.3), (f(1230), 0.12), (f(2460), 0.08), (f(205), 0.2)):
        x += a * np.sin(2 * np.pi * hz * t + rng.uniform(0, 6.3))
    x *= 0.85 + 0.15 * np.sin(2 * np.pi * f(13) * t)
    x += 0.25 * _band(rng.normal(0, 1, n), sr, 900, 5000)
    return _wav(_norm(x, 0.7), sr)


def _chirp(sr, dur, f0, f1, shape=1.0, harm=0.15, vib=0.0, vr=30.0):
    n = int(dur * sr)
    u = np.linspace(0, 1, n)
    f = f0 + (f1 - f0) * u ** shape + vib * np.sin(2 * np.pi * vr * u * dur)
    ph = 2 * np.pi * np.cumsum(f) / sr
    return np.sin(np.pi * u) ** 1.5 * (np.sin(ph) + harm * np.sin(2 * ph))


def snd_birds(seconds=24.0, sr=32000, seed=6):
    """songbirds near and far, happy: a warbler's quick rising trills, a blackbird's fluting phrases, a finch's
    sweet chirps, a tit's two-note call; scattered over a seamless loop, a little open-air echo"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    x = np.zeros(n)

    def put(sig, t0, amp):
        s = int(t0 * sr) % n
        x[(s + np.arange(len(sig))) % n] += amp * sig

    def warbler(amp):
        t0 = rng.uniform(0, seconds)
        base = rng.uniform(3600, 4600)
        for k in range(int(rng.integers(6, 12))):
            put(_chirp(sr, 0.045, base - 900, base + 700, 0.7, 0.1), t0 + k * 0.065, amp * (0.8 + 0.2 * math.sin(k)))

    def blackbird(amp):
        tt = rng.uniform(0, seconds)
        for k in range(int(rng.integers(4, 7))):
            f0 = rng.uniform(1700, 2900)
            d = rng.uniform(0.12, 0.3)
            put(_chirp(sr, d, f0, f0 * rng.uniform(0.85, 1.25), 1.0, 0.25, vib=rng.uniform(20, 80), vr=rng.uniform(15, 35)), tt, amp)
            tt += d + rng.uniform(0.03, 0.1)

    def finch(amp):
        t0 = rng.uniform(0, seconds)
        for k in range(int(rng.integers(3, 6))):
            f0 = rng.uniform(4200, 5600)
            put(_chirp(sr, 0.07, f0, f0 - 1800, 0.5, 0.05), t0 + k * rng.uniform(0.11, 0.16), amp)
        put(_chirp(sr, 0.25, 3200, 5200, 2.0, 0.05, vib=150, vr=40), t0 + 0.75, amp * 0.8)

    def tit(amp):
        t0 = rng.uniform(0, seconds)
        for k in range(int(rng.integers(2, 4))):
            put(_chirp(sr, 0.11, 5200, 5000, 1, 0.05), t0 + k * 0.32, amp)
            put(_chirp(sr, 0.13, 3600, 3500, 1, 0.05), t0 + k * 0.32 + 0.14, amp)

    for _ in range(5):
        warbler(rng.uniform(0.15, 0.5))
    for _ in range(4):
        blackbird(rng.uniform(0.3, 0.7))
    for _ in range(4):
        finch(rng.uniform(0.15, 0.45))
    for _ in range(3):
        tit(rng.uniform(0.15, 0.4))
    x = _band(x, sr, 1200, 9000)
    return _wav(_norm(_reverb(x, sr, 0.9, 0.3, seed)), sr)


def snd_breeze(seconds=12.0, sr=22050, seed=7):
    """a very light breeze: soft air, swelling and easing in gusts, the faintest hiss of leaves in it; a seamless loop"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f = lambda hz: round(hz * seconds) / seconds
    air = _band(rng.normal(0, 1, n), sr, 60, 520)
    hush = _band(rng.normal(0, 1, n), sr, 1500, 5000)
    g = 0.55 + 0.3 * np.sin(2 * np.pi * f(0.17) * t + 0.4) + 0.15 * np.sin(2 * np.pi * f(0.41) * t + 1.9)
    return _wav(_norm(_norm(air) * g + 0.12 * _norm(hush) * g ** 2, 0.8), sr)


def orchard_sounds():
    """the orchard's sounds, made here: name -> WAV bytes"""
    return {"leaves_rustle.wav": snd_leaves(), "apple_snap.wav": snd_snap(), "apple_thud.wav": snd_thud(),
            "apple_crate.wav": snd_crate(), "arm_joint.wav": snd_joint(), "birds.wav": snd_birds(),
            "breeze.wav": snd_breeze(), "rover_motor.wav": rover_motor_wav()}


def models_run(ctx):
    """Apples: make the 3D models: the tree, the apple, the rover, the ground, and models/orchard.scene.json, for the
    project's assets (the arm's model and the sounds are those Make the 3D models wrote)"""
    seed = int(ctx.params.get("seed") or 1)
    tree = make_tree(ctx, seed)
    files = {"apple_tree.glb": mesh_tree_glb(tree) if isinstance(tree, MeshTree) else tree_glb(tree), "apple.glb": apple_glb(), "rover.glb": rover_glb(), "orchard_ground.glb": ground_glb()}
    files.update(orchard_sounds())
    for name, b in files.items():
        with open(ctx.output("models", name), "wb") as fh:
            fh.write(b)
    with open(ctx.output("models", "orchard.scene.json"), "w", encoding="utf-8") as fh:
        json.dump(scene_file(tree), fh, indent=1)
    nj = len([s for s in tree.bodies() if s.joint])
    if isinstance(tree, MeshTree):
        ctx.log("The apple tree from your 3D model: %d branch segments found along its wood (%d jointed, bending in the physics), "
                "%d leaf cards, its bark and leaf pictures; the rover, the apple, the raised bed with its stone wall and grass; "
                "orchard.scene.json." % (len(tree.segs), nj, len(tree.lpos)))
    else:
        ctx.log("The apple tree (seed %d, grown here: no apple_tree_source.npz among the inputs): %d laterals, %d twigs; %d jointed "
                "segments. The rover, the apple, the raised bed with its stone wall and grass; orchard.scene.json." % (
                    seed, len(tree.laterals), len(tree.twigs), nj))
    return {"segments": len(tree.bodies())}


def pick_run(ctx):
    """Apples: pick from the tree: round after round, the tree is hung with apples (a new layout each round) and the
    rover picks them all, in real time for the 3D view; each apple is a row of apples.csv"""
    p = ctx.params
    seed = int(p.get("seed") or 1)
    minutes = float(p.get("minutes") or 15)
    pace = float(p.get("pace") if p.get("pace") not in (None, "") else 1.0)
    ch_ctl = p.get("control_channel") or "control"
    t0 = time.time()
    out = open(ctx.output("curve", "apples.csv"), "w", newline="", encoding="utf-8")
    cols = ["round", "apple", "diameter_mm", "height_cm", "approaches", "depth_mm", "detached", "how", "held_after_detach", "in_crate",
            "detach_force_N", "stem_bend_deg", "peak_stem_pull_N", "grip_at_close_N", "branch_cm", "seconds"]
    cw = csv.writer(out)
    cw.writerow(cols)
    rows = []
    stop = {"asked": False}

    def asked():
        try:
            for msg in ctx.messages(ch_ctl):
                d_ = msg.get("data") if isinstance(msg, dict) else None
                if isinstance(d_, dict) and str(d_.get("control", "")).strip().lower() in ("finish now", "finish"):
                    stop["asked"] = True
        except Exception:      # noqa: BLE001
            pass
        return stop["asked"] or time.time() - t0 > minutes * 60

    prev = {"q": None, "rv": None, "bend": 0.0}

    def stream(o, n):
        if n % 4:
            return
        it = o.item()
        q = np.array(it["arm"][:6])
        it["servo"] = 0.0 if prev["q"] is None else round(min(1.0, float(np.linalg.norm(q - prev["q"])) / (4 * CTRL) / 1.2), 2)
        it["drive"] = 0.0 if prev["rv"] is None else round(min(1.0, float(np.linalg.norm(o.rv[:2] - prev["rv"][:2])) / (4 * CTRL) / 0.3), 2)
        prev["q"], prev["rv"] = q, o.rv.copy()
        k = o.current
        it["stem_n"] = round(o.fstem[k], 1) if k is not None and o.attached[k] else 0.0
        it["grip_n"] = round(o.grip_n(), 1)
        b = o.branch_cm(k) if k is not None else 0.0
        prev["bend"] = max(prev["bend"], b)
        it["branch_cm"] = round(b, 1)
        ctx.telemetry("tree", it)
        if n % 25 == 0:
            ctx.telemetry("camera_picture", {"image": cam.picture()})

    rnd, fill = 0, CRATE_PRE
    # (a new layout of apples every round, and a different series every run: the seed setting fixes it, for a
    # repeatable run, when it is not 1)
    layout = int(time.time() * 1000) % 1000003 if seed == 1 else 7919 * seed
    ctx.log("Apples from the tree: a UR5e with the IntelliMan gripper on a rover; for each apple it drives round the tree, "
            "comes in level, takes the apple deep into the gripper, closes and pulls; %d apples a round, for up to %.0f minutes." % (N_APPLES, minutes))
    while not asked():
        rnd += 1
        tree = make_tree(ctx, seed)
        choose_apples(tree, seed=layout + rnd)
        o = Orchard(tree, log=ctx.log)
        if fill + len(tree.apples) > CRATE_MAX:          # (full: a fresh crate, with a few apples in it)
            fill = CRATE_PRE
            ctx.telemetry("events", {"text": "The crate is full: a fresh one on the rover"})
        o.fill = fill
        cam = RoverCamera(o)
        for _ in range(250):
            o.step()
        o.rest_spurs()
        ctx.telemetry("events", {"text": "Round %d: %d apples on the tree" % (rnd, len(tree.apples))})

        def on_pick(r):
            r = dict(r, round=rnd, branch_cm=round(prev["bend"], 1))
            prev["bend"] = 0.0
            rows.append(r)
            cw.writerow([r.get(c) for c in cols])
            out.flush()
            n = len(rows)
            got = sum(x["in_crate"] for x in rows)
            ctx.telemetry("apples", {"picked": n, "in_crate": got, "detached": sum(x["detached"] for x in rows),
                                     "in_crate_pct": round(100.0 * got / n, 1),
                                     "mean_detach_N": round(float(np.mean([x["detach_force_N"] for x in rows if x["detach_force_N"]] or [0])), 1),
                                     "seconds_per_apple": round(float(np.mean([x["seconds"] for x in rows])), 1)})
            ctx.progress(min(99, 100 * (time.time() - t0) / (minutes * 60)), "%d apples, %d in the crate" % (n, got))

        pick_all(o, pace=pace, stream=stream, stop=asked, on_pick=on_pick, on_event=lambda s: ctx.telemetry("events", {"text": s}))
        fill += len(o.stored)       # (this round's apples stay in the crate for the next)
        it = o.item()
        it["cf"] = fill
        ctx.telemetry("tree", it)
    out.close()
    n = len(rows)
    got = sum(r["in_crate"] for r in rows)
    forces = [r["detach_force_N"] for r in rows if r["detach_force_N"]]
    ctx.log("Done: %d apples tried in %d rounds, %d in the crate (%.0f%%); they came off at %.1f N on average (%.1f to %.1f N)." % (
        n, rnd, got, 100.0 * got / max(1, n), float(np.mean(forces or [0])), float(np.min(forces or [0])), float(np.max(forces or [0]))))
    return {"apples": n, "in_crate": got, "in_crate_pct": round(100.0 * got / max(1, n), 1)}
'''


def _load():
    for name in ['scene', 'cell', 'sims', 'grasp_env', 'viz', 'ppo_part', 'orchard', 'train']:
        if name in _sys.modules and getattr(_sys.modules[name], "_grasp_block", False):
            continue
        mod = _types.ModuleType(name)
        mod.__file__ = "<grasp:%s>" % name
        mod._grasp_block = True
        _sys.modules[name] = mod
        exec(compile(_SOURCES[name], mod.__file__, "exec"), mod.__dict__)



def _overrides(ctx):
    """a newer version of one part of this block, given as grasp_override_<part>.py among the Policies input (in the
    grasp-networks dataset), replaces that part for the run: a change tried out without saving the block"""
    import os
    for f in (ctx.inputs.get("policy") or []):
        nm = os.path.basename(str(f.name))
        if nm.startswith("grasp_override_") and nm.endswith(".py") and nm[15:-3] in _SOURCES:
            _SOURCES[nm[15:-3]] = open(f.path, encoding="utf-8").read()
            ctx.log("Using %s in place of the block's own %s." % (nm, nm[15:-3]))


def _gpu_torch(ctx):
    """This worker's Python may have PyTorch built for the CPU only, though it has an NVIDIA GPU: then a CUDA build of
    the same PyTorch goes into the worker's data folder once (cache/torch-cuda, about 2.5 GB), used by this block only
    (the worker's own Python is left as it is)."""
    import os
    import shutil
    import subprocess
    want = str(ctx.params.get("accelerator") or "auto").lower()
    if want.startswith("cpu") or "torch" in _sys.modules:
        return
    if not shutil.which("nvidia-smi"):
        return
    here = os.path.abspath(os.getcwd())
    jobs = os.path.dirname(os.path.dirname(here))
    base = os.path.dirname(jobs) if os.path.basename(jobs).lower() == "jobs" else os.path.dirname(here)
    target = os.path.join(base, "cache", "torch-cuda")
    marker = target + ".failed"
    probe = "import torch; x = torch.ones(2, device='cuda') * 2; print(torch.__version__, float(x.sum()))"

    why = [""]

    def works(path):
        env = dict(os.environ)
        if path:
            env["PYTHONPATH"] = path + os.pathsep + env.get("PYTHONPATH", "")
        try:
            r = subprocess.run([_sys.executable, "-c", probe], capture_output=True, text=True, timeout=300, env=env)
            why[0] = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or [""]
            why[0] = why[0][0]
            return r.returncode == 0 and "4.0" in r.stdout
        except Exception as e:      # noqa: BLE001
            why[0] = str(e)
            return False
    if os.path.isdir(os.path.join(target, "torch")) and works(target):
        _sys.path.insert(0, target)
        return
    if works(None):
        return
    try:      # (a GPU this worker's runs cannot reach: nothing to install for)
        smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
        if smi.returncode != 0 or "GPU" not in smi.stdout:
            ctx.log("This worker's runs cannot reach its NVIDIA GPU (nvidia-smi: %s): on the CPU. (Windows: the worker's "
                    "service account needs access to the GPU.)" % (smi.stdout or smi.stderr).strip()[:200])
            return
    except Exception:          # noqa: BLE001
        pass
    try:      # (tried in the last day and the GPU could not be used: not again, the run goes on the CPU)
        import time as _t
        if os.path.exists(marker) and _t.time() - os.path.getmtime(marker) < 86400:
            ctx.log("This worker's NVIDIA GPU cannot be used by its runs (%s): on the CPU." % open(marker).read().strip())
            return
    except Exception:          # noqa: BLE001
        pass
    try:
        ver = subprocess.run([_sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True, timeout=300).stdout.strip()
    except Exception:          # noqa: BLE001
        ver = ""
    ver = ver.split("+")[0]
    ctx.log("This worker's PyTorch (%s) is built for the CPU only: installing its CUDA build once for this block, in %s "
            "(about 2.5 GB; the worker's own Python is left as it is)." % (ver or "?", target))
    tries = [("torch==%s" % ver, cu) for cu in ("cu126", "cu124", "cu128")] if ver else []
    tries.append(("torch", "cu126"))
    for spec, cu in tries:
        cmd = [_sys.executable, "-m", "pip", "install", "--no-deps", "--upgrade", "--target", target, spec,
               "--index-url", "https://download.pytorch.org/whl/%s" % cu]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and works(target):
            ctx.log("CUDA PyTorch ready (%s %s)." % (spec, cu))
            _sys.path.insert(0, target)
            return
        ctx.log("PyTorch %s for %s did not work here: %s" % (spec, cu, why[0] if r.returncode == 0 else (r.stderr or r.stdout or "")[-300:].strip()))
        if r.returncode == 0 and "No CUDA GPUs" in why[0]:
            break       # (installed, but the GPU is not visible to this worker's runs: no other build will see it)
    shutil.rmtree(target, ignore_errors=True)
    try:
        with open(marker, "w") as f:
            f.write(why[0][:300])
    except Exception:          # noqa: BLE001
        pass
    ctx.log("The GPU cannot be used on this worker (%s): this run uses the CPU. (Windows: the worker's service account needs access "
            "to the GPU; nvidia-smi run by that account shows it.)" % why[0])


def run(ctx):
    _gpu_torch(ctx)
    _overrides(ctx)
    _load()
    return _sys.modules["train"].run(ctx)
