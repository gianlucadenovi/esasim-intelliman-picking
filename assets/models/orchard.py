# ── apples from the tree: a mobile UR5e with the IntelliMan gripper picks apples off a free-standing apple tree ────────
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
import threading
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
N_APPLES = 12
LEO_WHEEL_Y = (0.4267, -0.3983, 0.3983, -0.4267)   # the Leo rover's wheels across it (as scaled), wheel0..3: + the left
WEAR_TAU = 70.0                        # the arm's wear: 1 - exp(-rubbing / this) (leaf sprays near x seconds, wood x3)
DEBUG = False
DEBUG_T = False
CTRL = 0.04                            # control step (s)
ARM_LOCAL = np.array([0.16, 0.12, 0.95])   # the arm's base on the rover (its frame: x forward, y to the tree)
ARM_YAW = -math.pi / 2                 # the arm's base turned so that its base joint at 0 faces the tree
WHEEL_R = 0.164                       # the rover: a Leo Rover (models/leo_rover.glb), scaled 1.55 to carry the UR5e
WHEEL_X, WHEEL_Y, WHEEL_W = 0.363, 0.4125, 0.183
LEO_TOP = 0.513                        # its top plate
DECK_Z = 0.571                         # the deck on the frame bolted to it    # the wheels' axle places and the tyres' width: outside the body
CRATE_ROW, CRATE_PRE, CRATE_MAX = 4, 11, 60    # the crate's apples: a row; already in it at the start; it holds
CRATE_SCALE = 0.696                          # the crate's 3D model (models/plastic_crate.glb, 69 x 45 x 38 cm) at this size
CRATE_LOCAL = np.array([-0.30, 0.0, DECK_Z])  # the crate's floor centre on the rover's deck
CRATE_HALF, CRATE_H = (0.152, 0.232), 0.255     # an industrial stacking crate, 36 x 48 cm, 27 cm deep
CAM_LOCAL = np.array([-0.52, -0.255, 1.62])   # the stereo camera, on the mast at the deck's rear corner (clear of the arm)
CAM_W, CAM_H, CAM_FOVY = 224, 168, 62.0
DEEP = 0.060                           # the grasp site (the pads' centre) this far beyond the apple's centre: the apple at the palm
STANDOFF = 0.16                        # the hand stops this far out from the apple before it goes in
REACH_D = 0.78                         # the arm's base this far (horizontally) from the apple it picks
ARM_VMAX, ARM_AMAX = 1.8, 5.0             # the arm's joints: top speed (rad/s), acceleration (rad/s^2)
ROVER_ACC = 0.25                       # the rover's ramps up to and down from its cruising speed (m/s^2)
R_PATH = 1.42                          # the rover's centre runs on this circle round the trunk, always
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
        deco_apples(self)
        deco = self.deco_pts
        out = []
        for cand in cands:
            idx, f, spur, stem, r, ac = cand
            rad = math.hypot(ac[0], ac[1])
            if not (0.30 < rad < 1.20 and 0.75 < ac[2] < 1.65):
                continue
            if any(np.linalg.norm(ac - o[5]) < 0.13 for o in out) or any(np.linalg.norm(ac - q) < 0.14 for q in deco):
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

    def corridor(self, ac, u_out, own, half_w=0.13):
        """room for the open hand coming in level along -u_out to the apple: no wood within its width (13 cm to each
        side, the fingers open), its height (7 cm above and below) and its length (from just past the apple to 45 cm
        out); the apple's own lateral passes above it, clear of the palm"""
        lat = np.array([-u_out[1], u_out[0], 0.0])
        for q in getattr(self, "deco_pts", ()):      # (nor an apple left on the tree)
            p = q - ac
            if -0.08 < float(np.dot(p, u_out)) < 0.8 and abs(float(np.dot(p, lat))) < 0.14 and -0.11 < p[2] < 0.18:
                return False
        for s in self.segs:
            if s.kind == "twig" or (s.idx != own and s.r0 < THIN_PUSH):
                continue
            for f in np.linspace(0, 1, max(3, int(s.L / 0.02))):
                p = s.at(f) - ac
                a, h, v = float(np.dot(p, u_out)), float(np.dot(p, lat)), float(p[2])
                r = s.radius(f)
                if (-0.09 if s.idx != own else -0.05) < a < 0.45 and abs(h) < half_w + r:      # (the fingertips reach past the apple)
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
    for _ in choose_apples_steps(tree, n, seed):
        pass
    return tree.apples


def choose_apples_steps(tree, n=N_APPLES, seed=0):
    """choose_apples a little at a time (it yields between its pieces of work): the next round's apples are chosen
    while this round goes on, in the time the robot's run leaves spare"""
    tree.hang_apples(n=8 * n, seed=seed)
    yield
    cands = list(tree.apples)
    probe = Orchard(tree)
    d = probe.d
    rest = [(sg, sg.p0.copy(), sg.R.copy()) for sg in tree.segs]
    for i_ in range(300):            # (the tree settles under the apples)
        probe.step()
        if i_ % 50 == 49:
            yield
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
                good = True
                for p in (c - u * STANDOFF + u * DEEP, c + u * DEEP):
                    good = probe.posture(p, R_point(u), near=Q_STOW)[2]
                    yield
                    if not good:
                        break
                if good:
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
         '<geom name="chassis" type="box" size="0.45 0.3 %g" pos="0 0 %g" rgba="0.1 0.1 0.1 1" %s/>' % ((LEO_TOP - 0.15) / 2, (LEO_TOP + 0.15) / 2, g),
         '<geom name="deck" type="box" size="0.55 0.36 %g" pos="0 0 %g" rgba="0.25 0.27 0.3 1" %s/>' % ((DECK_Z - LEO_TOP) / 2, (DECK_Z + LEO_TOP) / 2, g)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            x.append('<geom type="cylinder" size="%g %g" pos="%g %g %g" euler="1.5708 0 0" rgba="0.08 0.08 0.08 1" %s/>' % (WHEEL_R, WHEEL_W / 2, sx * WHEEL_X, sy * WHEEL_Y, WHEEL_R, v))
    x += ['<geom name="column" type="cylinder" size="0.065 %g" pos="%s" rgba="0.85 0.86 0.88 1" %s/>' % ((ARM_LOCAL[2] - DECK_Z) / 2, _f((ARM_LOCAL[0], ARM_LOCAL[1], (ARM_LOCAL[2] + DECK_Z) / 2)), g),
          '<geom name="mast" type="box" size="0.02 0.02 %g" pos="%s" rgba="0.2 0.2 0.22 1" %s/>' % ((CAM_LOCAL[2] - DECK_Z) / 2, _f((CAM_LOCAL[0], CAM_LOCAL[1] - 0.075, (CAM_LOCAL[2] + DECK_Z) / 2)), g),
          '<geom type="box" size="0.03 0.07 0.03" pos="%s" rgba="0.1 0.1 0.12 1" %s/>' % (_f(CAM_LOCAL), v),
          '<camera name="rover_cam" pos="%s" xyaxes="%s"/>' % (_f(CAM_LOCAL), _f(cam_xyaxes())),
          # the crate: its floor and walls
          '<geom name="crate_floor" type="box" size="%g %g 0.008" pos="%s" rgba="0.16 0.36 0.6 1" %s/>' % (hx, hy, _f((cx, cy, cz + 0.008)), g)]
    for p, s in (((hx, 0, CRATE_H / 2), (0.008, hy, CRATE_H / 2)), ((-hx, 0, CRATE_H / 2), (0.008, hy, CRATE_H / 2)),
                 ((0, hy, CRATE_H / 2), (hx, 0.008, CRATE_H / 2)), ((0, -hy, CRATE_H / 2), (hx, 0.008, CRATE_H / 2))):
        x.append('<geom type="box" size="%s" pos="%s" rgba="0.16 0.36 0.6 1" %s/>' % (_f(s), _f(np.array(p) + CRATE_LOCAL), g))
    for i in range(CRATE_MAX):           # (the apples already in the crate: the pile; set_pile places and turns them on)
        # (each its own body: moved by its body's place, not its geom's, which the collision culling would not see -
        # the body's bounding volume is made once, where the geoms first are; and colliding as compiled - a geom
        # compiled with no contacts gets no bounding volume and never collides - set_pile turns the unused ones off)
        x.append('<body name="pileb%d" pos="0 0 -3"><geom name="pile%d" type="sphere" size="0.04" contype="1" conaffinity="2" group="1" condim="4" friction="0.8 0.01 0.002"/></body>' % (i, i))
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
# the hand's ways of holding an apple (the two finger pairs' spread, rad: 0 parallel, the pairs closing side to side;
# apart, the four fingers round the fruit), the wider ones only where the branches leave room for them
GRASPS = (("parallel", (0.0, 0.0), "the finger pairs parallel"), ("cupped", (-0.3, -0.3), "the fingers a little apart, cupping it"),
          ("splayed", (-0.55, -0.55), "the fingers splayed round it"), ("round", (-0.785, -0.785), "four fingers round it, a spherical grasp"),
          ("offset", (-0.15, -0.6), "one pair parallel, the other splayed"))
Q_STOW = np.array([1.5708, -2.2, 2.3, -1.65, -1.5708, 0.0])  # (the arm folded over the rover while it drives, towards the crate)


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
        # (the base joint kept within half a turn either way, as a UR's safety limits would: the tree is at 0, the
        # crate at a quarter turn; it never winds round)
        self.lo[0], self.hi[0] = -math.pi, math.pi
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
        self.pile = []              # apples already in the crate (from before, and the rounds before)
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
        gb = lambda names: [g for nm in names for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(nm).id]
        self.hand_g = gb(["gripper_base"] + ["f%d_%s" % (i, sfx) for i in range(1, 5) for sfx in ("base", "phalanx", "tip")])
        self.link_g = gb(["link1", "link2", "link3"])
        self._hg_arr, self._lg_arr = np.array(self.hand_g), np.array(self.link_g)
        # (the wear per part of the arm as the 3D view's robot model names them: base, j1..j6, hand, gripper_base,
        # f<i>_spread for each finger)
        self._arm_idx = {int(b): i for i, b in enumerate(self.arm_bodies)}
        self.wear_acc = np.zeros(len(self.arm_bodies))
        grp = {}
        for i, b in enumerate(self.arm_bodies):
            nm = m.body(int(b)).name
            key = ("base" if nm == "arm_mount" else "j" + nm[4:] if nm.startswith("link") else
                   nm.split("_")[0] + "_spread" if nm[:1] == "f" and nm[1:2].isdigit() else nm)
            grp.setdefault(key, []).append(i)
        self._wear_groups = [(k_, np.array(v_)) for k_, v_ in grp.items()]
        self._hg_rb, self._lg_rb = m.geom_rbound[self._hg_arr], m.geom_rbound[self._lg_arr]
        self.snd = {"snap": -1.0, "thud": -1.0, "crate": -1.0, "pull": -9.0, "hit": -9.0}
        self._touching = False
        self.snd_v = 0.0
        self.vz_prev = np.zeros(na)
        self._snd_prev = None

    def _under(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    # ── the rover ─────────────────────────────────────────────────────────────────────────────────────────────────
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

    # ── the stems ─────────────────────────────────────────────────────────────────────────────────────────────────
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
        d = self.d
        c, s_ = math.cos(self.rv[2]), math.sin(self.rv[2])
        dp = d.xpos[self.ab[k]] - np.array([self.rv[0], self.rv[1], 0.0])
        pl = np.array([c * dp[0] + s_ * dp[1], -s_ * dp[0] + c * dp[1], dp[2]])
        ql = quat_mul(yaw_quat(-self.rv[2]), d.xquat[self.ab[k]])
        self.stored[k] = (pl, ql)          # (where it came to rest, in the crate's frame: it rides there)

    def set_pile(self, pile):
        """the apples already in the crate (rover frame: place, orientation (w x y z), radius): static spheres the
        new ones land on"""
        m = self.m
        self.pile = list(pile)
        for i in range(CRATE_MAX):
            gid = m.geom("pile%d" % i).id
            bid = m.body("pileb%d" % i).id
            if i < len(pile):
                p, q, r = pile[i]
                m.body_pos[bid], m.body_quat[bid], m.geom_size[gid, 0] = p, q, r
                m.geom_rbound[gid] = r
                m.geom_aabb[gid] = (0, 0, 0, r, r, r)
                m.geom_contype[gid], m.geom_conaffinity[gid] = 1, 2
            else:
                m.body_pos[bid] = (0, 0, -3)
                m.geom_contype[gid], m.geom_conaffinity[gid] = 0, 0

    def pile_item(self, extra=()):
        """the pile for the 3D view: n apples, cp: place, orientation (qx qy qz qw) and size of each, 8 numbers"""
        cp = []
        for p, q, r in list(self.pile) + list(extra):
            cp += [round(float(v), 4) for v in p] + [round(float(q[1]), 4), round(float(q[2]), 4), round(float(q[3]), 4), round(float(q[0]), 4), round(r / 0.04, 3)]
        return {"n": len(self.pile) + len(extra), "cp": cp}

    def ride(self):
        d = self.d
        c, s = math.cos(self.rv[2]), math.sin(self.rv[2])
        for k, (pl, ql) in self.stored.items():
            a = self.aq_adr[k]
            d.qpos[a:a + 3] = (self.rv[0] + c * pl[0] - s * pl[1], self.rv[1] + s * pl[0] + c * pl[1], pl[2])
            d.qpos[a + 3:a + 7] = quat_mul(yaw_quat(self.rv[2]), ql)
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
        near = np.zeros(len(pts))
        if len(self.leaf_b):
            L = d.xpos[self.leaf_b] + np.einsum("nij,nj->ni", d.xmat[self.leaf_b].reshape(-1, 3, 3), self.leaf_loc)
            dd = np.linalg.norm(L[None, :, :] - pts[:, None, :], axis=2)          # (arm bodies x leaf sprays)
            near = (dd < 0.13).sum(1)
            rub = float(np.clip((near * np.clip(v / 0.25, 0, 1)).sum() / 6.0, 0, 1))
        # the wear each part gathers: brushing through leaves as it moves, rubbing on wood, a little from any motion
        wood_on = np.zeros(len(pts))
        for ci in range(d.ncon):
            c_ = d.contact[ci]
            b1, b2 = self.m.geom_bodyid[c_.geom1], self.m.geom_bodyid[c_.geom2]
            if b1 in self._armb and c_.geom2 in self.wood_g:
                wood_on[self._arm_idx[b1]] = 1.0
            elif b2 in self._armb and c_.geom1 in self.wood_g:
                wood_on[self._arm_idx[b2]] = 1.0
        self.wear_acc += min(dt, 0.5) * (near * np.clip(v / 0.25, 0, 1) + 3.0 * wood_on * np.clip(v / 0.1, 0.3, 1) + 0.04 * np.clip(v / 0.3, 0, 1))
        k = self.current
        if k is not None and k < len(self.attached) and self.attached[k]:
            hand_v = float(np.clip(v.max() / 0.15, 0, 1))
            rub = min(1.0, rub + 0.6 * hand_v * float(np.clip((self.fstem[k] - 3.0) / F_STRAIGHT, 0, 1)))     # (the branch shaking as it pulls)
        jv = np.abs(getattr(self, "qv", np.zeros(6))) / ARM_VMAX
        fv = min(1.0, abs(self.flex - f0) / dt / 2.0)
        self._snd_prev = (t, pts.copy(), self.flex)
        # (the stem straining as the pull starts; the arm knocking into a branch, as it first touches one)
        if k is not None and k < len(self.attached) and self.attached[k] and self.fstem[k] > 6.0 and t - self.snd["pull"] > 3.0:
            self.snd["pull"] = t
        touching = False
        for ci in range(d.ncon):
            c_ = d.contact[ci]
            b1, b2 = self.m.geom_bodyid[c_.geom1], self.m.geom_bodyid[c_.geom2]
            if (b1 in self._armb and c_.geom2 in self.wood_g) or (b2 in self._armb and c_.geom1 in self.wood_g):
                touching = True
                break
        if touching and not self._touching and t - self.snd["hit"] > 1.2:
            self.snd["hit"] = t
        self._touching = touching
        pulse = lambda w: 1 if 0 <= t - self.snd[w] < 0.45 else 0
        lv = 1.0 - np.exp(-self.wear_acc / WEAR_TAU)
        wear = {}
        for key, idx in self._wear_groups:
            wear[key] = round(float(lv[idx].max()), 3)
        return {"wear": wear, "rub": round(rub, 2), "snap": pulse("snap"), "thud": pulse("thud"), "crate": pulse("crate"), "tv": round(self.snd_v, 2), "pull": pulse("pull"), "hit": pulse("hit"),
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

    # ── the arm ───────────────────────────────────────────────────────────────────────────────────────────────────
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
        """the arm's best pose for the hand at p_t, turned R_t: IK from many seeds, coarse first (their base turned
        the two ways nearest the target), then the most promising refined and checked for collisions"""
        b = self.arm_base()
        q0_dir = math.atan2(p_t[1] - b[1], p_t[0] - b[0]) - self.rv[2] - ARM_YAW - math.pi
        wrapd = lambda x: abs((x + math.pi) % (2 * math.pi) - math.pi)
        bases = sorted({s0[0] for s0 in SEEDS}, key=lambda a: wrapd(a - q0_dir))[:2]

        def cost_of(qq, err):
            cost = (err * 100 + 0.05 * float(np.abs(qq[3:5]).sum()) + 0.2 * max(0.0, 0.6 - abs(qq[2])) + 2.0 * max(0.0, abs(qq[2]) - 2.6)
                    + 2.0 * max(0.0, 0.7 - abs(math.sin(qq[4]))) + 0.5 * max(0.0, abs(qq[1] + 1.4) - 0.9))
            # (the arm as a person would hold it: its base turned towards the target, not reaching back over its
            # shoulder; its wrists within half a turn)
            cost += 1.2 * wrapd(qq[0] - q0_dir) + 0.3 * float(np.clip(np.abs(qq[3:]) - math.pi, 0, None).sum())
            if not self.valid(qq, err):
                cost += 10.0
            if near is not None:
                if np.sign(qq[2]) != np.sign(near[2]):
                    cost += 5.0
                cost += 0.15 * float(np.abs(qq - near).sum())
            return cost

        coarse = []
        for s0 in SEEDS:
            if s0[0] not in bases:
                continue
            qq, err = self.ik(np.array(s0 + (0.0,)), p_t, R_t, 22)
            coarse.append((err * 100 + 0.5 * cost_of(np.clip(qq, self.lo, self.hi), 0.0), qq))
        coarse.sort(key=lambda x: x[0])
        best = None
        for _, q_s in coarse[:7]:
            qq, err = self.ik(q_s, p_t, R_t, 70)
            qq = np.clip(qq, self.lo, self.hi)
            cost = cost_of(qq, err)
            if best is not None and cost >= best[1]:
                continue
            if cost < 10.0 and self.clashes(qq):
                cost += 10.0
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
        mj.mj_kinematics(m, dd)
        mj.mj_collision(m, dd)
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
            if b1 in self._armb and b2 in self._armb:
                continue            # (the hand's own parts: the self check below is for the arm)
            g_ = c_.geom2 if b1 in self._armb else c_.geom1
            if c_.dist < (-0.002 if g_ in self.wood_g or g_ in self.soft_wood else 0.0):
                if g_ in self.soft_wood:
                    continue        # (a thin branch the arm brushes aside)
                n += 1
        if self.self_dist(dd) < 0.012:
            n += 1                  # (the gripper against the arm's own upper arm, forearm or shoulder)
        return n

    def self_dist(self, dd):
        """the gap (m) between the gripper (its base and fingers) and the arm's shoulder, upper arm and forearm, in dd as
        it is (the physics leaves the arm's links free to pass through each other: the plans must not)"""
        ft = np.zeros(6)
        best = 1.0
        hg, lg = self._hg_arr, self._lg_arr
        gap = np.linalg.norm(dd.geom_xpos[hg][:, None, :] - dd.geom_xpos[lg][None, :, :], axis=2) - self._hg_rb[:, None] - self._lg_rb[None, :]
        for i, j in zip(*np.nonzero(gap < 0.05)):      # (only the pairs whose bounding spheres come near)
            best = min(best, self.mj.mj_geomDistance(self.m, dd, int(hg[i]), int(lg[j]), 0.05, ft))
            if best < 0:
                return best
        return best

    def path_clear(self, q0, q1, k=20):
        k = max(k, int(math.ceil(float(np.abs(np.asarray(q1) - np.asarray(q0)).max()) / 0.04)))   # (fine enough not to step over a wall)
        return all(self.clashes(q0 + (j / k) * (q1 - q0)) == 0 for j in range(1, k + 1))

    def equiv(self, q, ref):
        """q with each joint turned by whole turns to where it is nearest ref, within the joint's range (the same
        pose of the arm; a goal past a joint's stop would leave the arm short of it)"""
        q = np.array(q, float)
        for i, jid in enumerate(self.jid):
            lo, hi = self.lo[i], self.hi[i]
            cands = [q[i] + 2 * math.pi * k for k in range(-2, 3)]
            cands = [c for c in cands if lo - 1e-6 <= c <= hi + 1e-6] or [min(max(q[i], lo), hi)]
            q[i] = min(cands, key=lambda c: abs(c - ref[i]))
        return q

    def plan(self, q0, q1):
        """a clear way in joint space from q0 to the pose q1: straight, with the wrists turned whichever way round
        keeps the gripper off the arm, the rover, the crate and the tree (each wrist's goal tried a turn either side),
        or through the stow pose"""
        def direct(qa, qb):
            qb = self.equiv(qb, qa)
            opts = []
            for d3 in (0, -1, 1):
                for d4 in (0, -1, 1):
                    for d5 in (0, -1, 1):
                        qq = qb + 2 * math.pi * np.array([0, 0, 0, d3, d4, d5])
                        if np.all(qq >= self.lo - 1e-6) and np.all(qq <= self.hi + 1e-6):
                            opts.append(qq)
            opts.sort(key=lambda qq: float(np.abs(qq - qa).max()))
            for qq in opts[:12]:
                if self.path_clear(qa, qq):
                    return qq
            return None
        self.plan_ok = True
        q_d = direct(q0, q1)
        if q_d is not None:
            return [q_d]
        # (else through a pose on the way: folded, or the arm raised straight up over its base, turned as it starts
        # or as it ends)
        up = lambda qb: np.array([qb[0], -1.5708, 0.0, -1.5708, -1.5708, qb[5]])
        for vias in ([Q_STOW], [up(q0)], [up(q1)], [up(q0), up(q1)], [Q_STOW, up(q1)], [up(q0), Q_STOW]):
            path, qa = [], np.array(q0, float)
            for v in list(vias) + [q1]:
                nxt = direct(qa, v)
                if nxt is None:
                    break
                path.append(nxt)
                qa = nxt
            else:
                return path
        self.plan_ok = False                # (no clear way found: straight, and the caller told)
        return [self.equiv(q1, q0)]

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

    # ── what the 3D view draws ────────────────────────────────────────────────────────────────────────────────────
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
        out.update({"arm": arm, "tq": tq, "ap": ap, "aq": aq, "as": sc, "rv": rv,
                "hp": hp, "hq": [round(float(hq[1]), 4), round(float(hq[2]), 4), round(float(hq[3]), 4), round(float(hq[0]), 4)]})
        return out


def pick_all(o, pace=1.0, stream=None, stop=None, on_pick=None, on_event=None, spread=(0.0, 0.0), idle=None):
    """the rover goes round the tree and picks every apple still on it; per apple: drive, reach, deep grasp, pull,
    drop it in the crate (spread: the finger pairs; 0, parallel: the fingers close level, side to side)"""
    m, d = o.m, o.d
    st = {"wall0": time.time(), "t0": float(d.time), "n": 0}
    say = on_event or (lambda s: None)
    spread = list(spread)                 # (changed in place: the hand's shape for each apple)
    rng_play = np.random.default_rng(int(time.time()) % 100000)

    def play(t):
        """the fingers stirring while the arm is folded or travelling: a slow curl and back now and then"""
        ph = st.setdefault("play_ph", rng_play.uniform(0, 6.28))
        x = math.sin(0.9 * t + ph) * math.sin(0.37 * t + 2 * ph)
        return S.FLEX_OPEN + 0.55 * max(0.0, x) ** 2

    def tick():
        st["n"] += 1
        if stream is not None:
            stream(o, st["n"])
        if pace > 0 and not st.get("rush"):
            lag = st["wall0"] + (float(d.time) - st["t0"]) / pace - time.time()
            if idle is not None and lag > 0.015 and idle():
                keep_up()                 # (a piece of other work done in the spare time: the world brought up to the clock)
                return
            if lag > 0:
                time.sleep(lag)
            elif lag < -0.1:          # (behind, after some thinking: go on at the real pace from here, no rush to catch up)
                st["wall0"], st["t0"] = time.time(), float(d.time)

    def keep_up():
        """after some thinking (the arm's poses, its ways round the branches): the world goes on meanwhile - the
        physics brought up to the clock, the arm holding still - so the view's data never stops"""
        if pace <= 0:
            return
        target = st["t0"] + (time.time() - st["wall0"]) * pace
        st["rush"] = True
        try:
            while float(d.time) + CTRL <= target:
                run()
        finally:
            st["rush"] = False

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

    def jmove(q_goal, T, flex, to_spread=None, stir=False):
        q_from = o.q.copy()
        sp0 = list(spread)
        path = o.plan(o.q.copy(), q_goal)
        keep_up()
        if DEBUG:
            print("JMOVE from", np.round(q_from, 2), "to", np.round(q_goal, 2), "ok", o.plan_ok, "legs", len(path))
        for qg in path:
            q0 = o.q.copy()
            # (no joint faster than 70% of its limit: they all keep to the straight way checked for collisions)
            Tq = max(T, 1.5 * float(np.abs(qg - q0).max()) / (0.7 * ARM_VMAX), math.sqrt(6.0 * float(np.abs(qg - q0).max()) / (0.7 * ARM_AMAX)))
            nq = max(1, int(Tq / CTRL))
            for kk in range(nq):
                a = (kk + 1) / nq
                a = a * a * (3 - 2 * a)
                o.q = q0 + a * (qg - q0)
                if to_spread is not None:      # (the hand taking its shape for the apple on the way)
                    spread[0], spread[1] = (sp0[j] + a * (to_spread[j] - sp0[j]) for j in range(2))
                f_ = flex
                if stir:                        # (open by the end: stirring early on, still when it arrives)
                    f_ = flex + (play(float(d.time)) - S.FLEX_OPEN) * max(0.0, 1.0 - 1.6 * a)
                o.servo(f_, spread)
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
        # (a steady cruise at speed, with even ramps of ROVER_ACC up and down: the same speed on every leg)
        L = abs(da) * R_PATH
        if L < 1e-3:                              # (already there)
            return
        t_acc = speed / ROVER_ACC
        if L < speed * t_acc * 2:                 # (too short to reach the cruise: it speeds up and slows down only)
            t_acc = math.sqrt(L / ROVER_ACC / 2)
            v_top = ROVER_ACC * t_acc
        else:
            v_top = speed
        t_acc *= 2.0                              # (S-shaped ramps: twice as long, the same mean acceleration)
        T_all = 2 * t_acc + max(0.0, (L - v_top * t_acc) / v_top)
        n = max(1, int(math.ceil(T_all / CTRL)))
        # (the ramps are S-shaped: the speed eases in, v = v_top (1 - cos(pi t / t_acc)) / 2, so the rover pulls away
        # gently and comes to rest gently; ramp length is v_top t_acc / 2 each)
        def ramp(t):
            return v_top * (t / 2 - t_acc / (2 * math.pi) * math.sin(math.pi * t / t_acc))
        def dist(t):
            if t < t_acc:
                return ramp(t)
            if t > T_all - t_acc:
                return L - ramp(T_all - t)
            return ramp(t_acc) + v_top * (t - t_acc)
        for kk in range(n):
            s = min(1.0, dist(min(T_all, (kk + 1) * CTRL)) / max(L, 1e-9))
            new = np.array([R_PATH * math.cos(a0 + s * da), R_PATH * math.sin(a0 + s * da), y0 + s * da])
            step = new[:2] - o.rv[:2]
            o.wheel += float(np.dot(step, [math.cos(new[2]), math.sin(new[2])])) / WHEEL_R
            o.rv = new
            o.set_rover(o.rv)
            o.servo(S.FLEX_OPEN + (play(float(d.time)) - S.FLEX_OPEN) * min(1.0, 4 * s, 4 * (1 - s)), spread)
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
    rng_drop = np.random.default_rng(int(d.time * 1000) + 7 * len(o.tree.apples))
    # (one sweep round the tree from where the rover stands, in the direction whose first apple is nearer: it never
    # drives back and forth)
    a_rv = math.atan2(o.rv[1], o.rv[0])
    rel = {k: (math.atan2(d.xpos[o.ab[k]][1], d.xpos[o.ab[k]][0]) - a_rv) % (2 * math.pi) for k in range(len(o.tree.apples)) if o.attached[k]}
    fwd = sorted(rel, key=lambda k: rel[k])
    order = fwd if not fwd or min(rel.values()) <= 2 * math.pi - max(rel.values()) else fwd[::-1]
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
        if DEBUG_T:
            print("APPLE", k, "t", round(time.time() - st["wall0"], 2), "sim", round(float(d.time) - st["t0"], 2), flush=True)
        if np.linalg.norm(o.q - Q_STOW) > 0.05:
            jmove(Q_STOW, 1.6, S.FLEX_OPEN, to_spread=(0.0, 0.0), stir=True)
        # the approach: level and in towards the trunk, or turned a little either way if a branch is in the way; the
        # rover stops where the arm can take the apple so
        got, tries, palm, depth, how = False, 0, 0.0, None, "pull"
        o.sync_wood()
        c = d.xpos[ab].copy()
        # (the hand's shape for this apple: the wider ones where the branches leave room round it)
        u0 = unit(np.array([-c[0], -c[1], 0.0]))
        roomy = o.tree.corridor(c, -u0, o.tree.apples[k][0], half_w=0.18)
        g_name, g_spread, g_say = GRASPS[int(rng_play.integers(0, len(GRASPS)))] if roomy else GRASPS[int(rng_play.integers(0, 2))]
        clear_t = [tr for tr in TURNS if o.tree.corridor(c, -(rot_axis((0, 0, 1), tr) @ unit(np.array([-c[0], -c[1], 0.0]))), o.tree.apples[k][0])]
        # (the clear ways in first; if the branches have moved so none is, it still tries straight in and the two
        # nearest turns, feeling for wood as it goes)
        for turn in (clear_t or list(TURNS[:3])):
            c = d.xpos[ab].copy()
            u = rot_axis((0, 0, 1), turn) @ unit(np.array([-c[0], -c[1], 0.0]))
            R = R_point(u)
            st_ = None
            for dth, dr in ((None, 0), (0, 0), (0.1, 0), (-0.1, 0), (0.2, 0), (-0.2, 0), (0.3, 0), (-0.3, 0)):
                # (first: from where the rover stands, if the arm reaches the apple from there; it does not move)
                cand = o.rv.copy() if dth is None else o.station(c, u, dth, dr)
                o_rv = o.rv.copy()
                o.set_rover(cand)
                o.mj.mj_forward(m, d)
                q_pre, err, ok = o.posture(c - u * STANDOFF + u * DEEP, R, near=Q_STOW)
                if ok:                       # (and a clear way for the arm to it, before the rover drives there)
                    o.plan(Q_STOW.copy(), q_pre)
                    ok = o.plan_ok
                o.set_rover(o_rv)
                o.mj.mj_forward(m, d)
                if DEBUG_T:
                    print("  cand", turn, dth, "ok", ok, "t", round(time.time() - st["wall0"], 2), "sim", round(float(d.time) - st["t0"], 2), flush=True)
                keep_up()
                if ok:
                    st_, q_found = cand, q_pre.copy()
                    break
            if st_ is None:
                if DEBUG:
                    print("NO STATION apple", k, "turn", turn)
                continue
            if tries >= 2:            # (two ways in at most: then it is left on the tree)
                break
            tries += 1
            if np.linalg.norm(o.q - Q_STOW) > 0.05:
                jmove(Q_STOW, 1.4, S.FLEX_OPEN)
            drive(st_)
            c = d.xpos[ab].copy()
            pre = c - u * STANDOFF + u * DEEP
            q_pre, err, ok = o.posture(pre, R, near=q_found)
            keep_up()
            if not ok:
                # (the branches have shifted a little since: the posture found from the station, refined where it is)
                q_pre, err = o.ik(q_found, pre, R, 60)
                ok = o.valid(q_pre, err) and o.clashes(q_pre) == 0
            if not ok:
                continue
            o.plan(o.q.copy(), q_pre)
            keep_up()
            if not o.plan_ok:            # (no way for the arm to the pose in front of it that keeps off the wood)
                continue
            jmove(q_pre, 2.0, S.FLEX_OPEN, to_spread=g_spread, stir=True)
            move(pre, pre, 0.3, S.FLEX_OPEN, S.FLEX_OPEN, R)
            # in: level along u until the apple is at the palm (it gives way a little, its branch bending)
            c_in = d.xpos[ab].copy()
            deep = c_in + u * DEEP
            o.track = 0.0
            # (the camera keeps the apple in sight: the hand follows it sideways as its branch sways or gives way)
            side = lambda: (lambda dv: dv - float(np.dot(dv, u)) * u)(d.xpos[ab] - c_in)
            n_in = max(1, int(max(0.6, (STANDOFF + 0.045) / 0.08) / CTRL))
            for kk in range(n_in):
                a_ = (kk + 1) / n_in
                a_ = a_ * a_ * (3 - 2 * a_)
                o.ctrl(pre + a_ * (deep + u * 0.045 - pre) + side(), R, S.FLEX_OPEN, spread)
                run()
                if o.palm_force(k) > 3.0 or float(np.dot(d.xpos[ab] - c_in, u)) > 0.035 or wood_touch():
                    break
            depth, off = in_hand(k)
            if wood_touch() or off > 0.03 or depth < -0.035:
                wood = wood_touch()
                say("Apple %d: %s; backing out" % (k + 1, "a branch in the way" if wood else "not centred in the gripper"))
                if DEBUG:
                    print("FAIL depth %.3f off %.3f" % (depth, off), "hand err", round(float(np.linalg.norm(d.site_xpos[o.gs] - (c_in + u * DEEP))), 3))
                    print("   q", np.round(o.q, 2), "qpos", np.round(d.qpos[o.J], 2))
                    for ci in range(d.ncon):
                        c_ = d.contact[ci]; b1, b2 = m.geom_bodyid[c_.geom1], m.geom_bodyid[c_.geom2]
                        if b1 in o._armb or b2 in o._armb:
                            print("   contact", m.geom(c_.geom1).name or m.body(b1).name, m.geom(c_.geom2).name or m.body(b2).name, round(c_.dist, 4))
                back_out(u, R)
                continue          # (another way in, if there is one)
            palm = o.palm_force(k)
            got = True
            break
        if not got:
            say("Apple %d: no clear way in for the hand; left on the tree" % (k + 1))
            continue
        say("Apple %d: deep in the gripper, %d mm from its palm; closing, %s" % (k + 1, max(0, round(-depth * 1000)), g_say))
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
            # (let go somewhere over the crate, not always in its middle: the physics settles it among the others)
            spot = np.array([rng_drop.uniform(-1, 1) * (CRATE_HALF[0] - 0.07), rng_drop.uniform(-1, 1) * (CRATE_HALF[1] - 0.08)])
            cyw, syw = math.cos(o.rv[2]), math.sin(o.rv[2])
            spot = np.array([cyw * spot[0] - syw * spot[1], syw * spot[0] + cyw * spot[1], 0.0])
            jmove(Q_STOW, 1.6, 0.9)              # (in, folded, the apple held, then over the crate)
            q_drop, _, okd = o.posture(cr + spot + np.array([0, 0, CRATE_H + 0.06]), R_DOWN, near=Q_STOW)
            keep_up()
            if not okd:
                q_drop, _, okd = o.posture(cr + np.array([0, 0, CRATE_H + 0.06]), R_DOWN, near=Q_STOW)
                keep_up()
            jmove(q_drop, 1.6, 0.9)
            p_d = d.site_xpos[o.gs].copy()
            move(p_d, p_d, 0.7, 0.9, S.FLEX_OPEN, R_DOWN)
            move(p_d, p_d + np.array([0, 0, 0.22]), 1.0, S.FLEX_OPEN, S.FLEX_OPEN, R_DOWN)     # (well clear of the crate's rim)
            run(15)
            for _ in range(40):              # (until it has come to rest on the others)
                if np.linalg.norm(d.qvel[o.av_adr[k]:o.av_adr[k] + 3]) < 0.02:
                    break
                run()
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
    jmove(Q_STOW, 1.6, S.FLEX_OPEN, to_spread=(0.0, 0.0), stir=True)
    o.current = None
    return results


def pour_pile(n, seed=0):
    """n apples poured into the empty crate, settled by the physics: [(place (rover frame), orientation (w x y z),
    radius)]"""
    import mujoco
    hx, hy = CRATE_HALF
    cx, cy, cz = CRATE_LOCAL
    rng = np.random.default_rng(seed)
    x = ['<mujoco><option timestep="0.002"/><worldbody>',
         '<geom type="box" size="%g %g 0.008" pos="%s"/>' % (hx, hy, _f((cx, cy, cz + 0.008)))]
    for p, sz in (((hx, 0), (0.008, hy)), ((-hx, 0), (0.008, hy)), ((0, hy), (hx, 0.008)), ((0, -hy), (hx, 0.008))):
        x.append('<geom type="box" size="%g %g %g" pos="%g %g %g"/>' % (sz[0], sz[1], CRATE_H, cx + p[0], cy + p[1], cz + CRATE_H))
    rs = rng.uniform(*APPLE_R, n)
    for i in range(n):
        p = (cx + rng.uniform(-1, 1) * (hx - 0.05), cy + rng.uniform(-1, 1) * (hy - 0.05), cz + 0.06 + 0.09 * i)
        q = unit(rng.normal(size=4))
        x.append('<body pos="%s" quat="%s"><freejoint/><geom type="sphere" size="%g" density="840" friction="0.8 0.02 0.002"/></body>' % (_f(p), _f(q), rs[i]))
    x.append('</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string("".join(x))
    d = mujoco.MjData(m)
    for _ in range(int((0.6 + 0.05 * n) / 0.002)):
        mujoco.mj_step(m, d)
    return [(d.xpos[i + 1].copy(), d.xquat[i + 1].copy(), float(rs[i])) for i in range(n)]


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


def tex_grass(seed=4):
    h = w = 1024
    blades = noise(h, w, 1.2, seed, sx=1.0, sy=3.0)
    patches = noise(h, w, 2.6, seed + 1)
    dry = np.clip((noise(h, w, 2.8, seed + 2) - 0.62) * 3, 0, 1)
    col = mix((56, 86, 34), (98, 132, 52), np.clip(0.3 + 0.5 * blades + 0.3 * (patches - 0.5), 0, 1))
    col = mix(col, (140, 136, 78), dry * 0.55)
    col = mix(col, (40, 62, 26), np.clip((0.35 - blades) * 3, 0, 1) * 0.6)
    return png(np.clip(col, 0, 255)), png(normal_map(blades * 0.7 + patches * 0.3, 5.0))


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
        self.nodes, self.meshes, self.materials, self.images, self.textures, self.skins = [], [], [], [], [], []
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
        for pr in prims:
            mat, pos, nrm, uv, f = pr[:5]
            extra = pr[5] if len(pr) > 5 else {}
            if len(f) == 0:
                continue
            pos, nrm, uv = (np.asarray(a, np.float32) for a in (pos, nrm, uv))
            f = np.asarray(f, np.uint32).reshape(-1)
            a = len(self.accs)
            for arr, typ in ((pos, "VEC3"), (nrm, "VEC3"), (uv, "VEC2")):
                self.accs.append({"bufferView": self._blob(arr.tobytes(), 34962), "componentType": 5126, "count": len(arr), "type": typ})
            self.accs[a]["min"], self.accs[a]["max"] = pos.min(0).tolist(), pos.max(0).tolist()
            self.accs.append({"bufferView": self._blob(f.tobytes(), 34963), "componentType": 5125, "count": len(f), "type": "SCALAR"})
            attrs = {"POSITION": a, "NORMAL": a + 1, "TEXCOORD_0": a + 2}
            for nm, arr in extra.items():           # (JOINTS_0 as uint16 x 4, WEIGHTS_0 / COLOR_0 as float x 4)
                arr = np.asarray(arr)
                ct = 5123 if arr.dtype == np.uint16 else 5126
                attrs[nm] = len(self.accs)
                self.accs.append({"bufferView": self._blob(arr.tobytes(), 34962), "componentType": ct, "count": len(arr), "type": "VEC4"})
            out.append({"attributes": attrs, "indices": a + 3, "material": mat})
        if not out:
            return None
        self.meshes.append({"primitives": out})
        return len(self.meshes) - 1

    def skin(self, joints, ibm):
        """a skin over the nodes joints, with their inverse bind matrices ibm (n, 4, 4)"""
        a = len(self.accs)
        m = np.ascontiguousarray(np.transpose(np.asarray(ibm, np.float32), (0, 2, 1)))     # (column-major)
        self.accs.append({"bufferView": self._blob(m.tobytes()), "componentType": 5126, "count": len(joints), "type": "MAT4"})
        self.skins.append({"joints": [int(j) for j in joints], "inverseBindMatrices": a})
        return len(self.skins) - 1

    def node(self, name, parent=-1, t=(0, 0, 0), q=(0, 0, 0, 1), mesh=None, skin=None):
        n = {"name": name, "translation": [float(x) for x in t], "rotation": [float(x) for x in q]}
        if mesh is not None:
            n["mesh"] = mesh
        if skin is not None:
            n["skin"] = skin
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
        if self.skins:
            js["skins"] = self.skins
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


def wood_skin(tree, P, N, F):
    """the model's wood for skinning: UVs wrapped round each branch (a whole number of the bark picture round it, and
    down its length continuously from the root, so the bark's ridges run along the wood), the vertices on the seam
    split; each vertex on its segment, blended with the segment's parent near its base"""
    segs = tree.segs
    cum = np.zeros(len(segs))
    for sg in segs:                               # (the length of wood from the root to each segment's base)
        if sg.parent >= 0:
            pa = segs[sg.parent]
            cum[sg.idx] = cum[pa.idx] + max(0.0, float(np.dot(sg.p0 - pa.p0, pa.R[:, 2])))
    reps = {"trunk": 3, "limb": 2, "branch": 1, "lateral": 1, "twig": 1}
    vs = tree.vseg
    U = np.zeros(len(P))
    V = np.zeros(len(P))
    T = np.zeros(len(P))
    for sg in segs:
        idx = np.flatnonzero(vs == sg.idx)
        if not len(idx):
            continue
        loc = (P[idx] - sg.p0) @ sg.R
        U[idx] = (np.arctan2(loc[:, 1], loc[:, 0]) / (2 * math.pi) % 1.0) * reps.get(sg.kind, 1)
        V[idx] = (cum[sg.idx] + loc[:, 2]) / 0.45          # (the picture 45 cm long down the wood)
        T[idx] = loc[:, 2]
    # the seam: a face whose corners straddle it gets its own copies of the low corners, a turn further round
    P2, N2, U2, V2, T2, S2 = [list(a) for a in (P, N, U, V, T, vs)]
    F2 = F.copy()
    for fi, f in enumerate(F):
        r = reps.get(segs[vs[f[0]]].kind, 1)
        u = U[f]
        if u.max() - u.min() > 0.5 * r:
            for c in range(3):
                if u[c] < 0.5 * r:
                    v = f[c]
                    P2.append(P[v]); N2.append(N[v]); U2.append(U[v] + r); V2.append(V[v]); T2.append(T[v]); S2.append(vs[v])
                    F2[fi, c] = len(P2) - 1
    P2, N2, U2, V2, T2, S2 = (np.array(a) for a in (P2, N2, U2, V2, T2, S2))
    J4 = np.zeros((len(P2), 4), np.uint16)
    W4 = np.zeros((len(P2), 4), np.float32)
    for v in range(len(P2)):
        sg = segs[S2[v]]
        J4[v, 0] = sg.idx
        b = min(0.5 * sg.L, 3.0 * sg.r0)
        if sg.parent >= 0 and T2[v] < b:
            wp = 0.5 * (1.0 - max(0.0, T2[v]) / b)
            J4[v, 1] = sg.parent
            W4[v, :2] = (1 - wp, wp)
        else:
            W4[v, 0] = 1.0
    return P2, N2, np.column_stack([U2, V2]), F2, J4, W4


def apple_mesh(g, tint=(1, 1, 1), rough=0.38, name="apple_deco", img=None):
    """an apple (as apple_glb's, lighter) with its stem, as one mesh of g"""
    m_skin = g.material(name, tint, rough, 0.0, img if img is not None else g.image(tex_apple()))
    m_stem = g.material("stem_" + name, (0.33, 0.24, 0.14), 0.8)
    nl, na = 14, 20
    P, N, UV, F = [], [], [], []
    for i in range(nl + 1):
        th = math.pi * i / nl
        for j in range(na + 1):
            ph = 2 * math.pi * j / na
            r = 0.039 * (1 - 0.10 * math.exp(-(th / 0.32) ** 2) - 0.07 * math.exp(-((math.pi - th) / 0.30) ** 2))
            p = np.array([r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph), r * math.cos(th) * 0.92])
            P.append(p); N.append(unit(p / np.array([1, 1, 0.85]) + 1e-9)); UV.append((j / na, i / nl))
    for i in range(nl):
        for j in range(na):
            a, b = i * (na + 1) + j, (i + 1) * (na + 1) + j
            F += [(a, b, a + 1), (a + 1, b, b + 1)]
    sp, sn, su, sf = tube(frame_z((0.1, 0.05, 1.0)), np.array([0, 0, 0.026]), 0.028, 0.0022, 0.0016, 6, 2)
    return g.mesh([(m_skin, np.array(P), np.array(N), np.array(UV), np.array(F)), (m_stem, sp, sn, su, sf)])


def deco_apples(tree, n=44, seed=99):
    """the apples the robot leaves on the tree: all round the crown and at every height, spread over sectors of
    direction and height; kept clear of the rover's path and its mast. The apples it picks are hung clear of these
    (Tree.hang_apples, Tree.corridor). [(segment, place in its frame, turn)]; cached on the tree"""
    if getattr(tree, "_deco", None) is not None and tree._deco[0] == (n, seed):
        return tree._deco[1]
    rng = np.random.default_rng(seed)
    hosts = [sg for sg in tree.segs if sg.kind in ("lateral", "branch", "limb") and sg.r0 < 0.022]
    bins = {}
    for sg in hosts:
        for f in rng.uniform(0.12, 0.97, 4):
            r_br = sg.radius(f)
            if r_br < 0.0045:
                continue
            c = sg.at(f)
            r = rng.uniform(*APPLE_R)
            ac = c - np.array([0, 0, r_br * 0.8 + rng.uniform(0.022, 0.032) + r])
            rad = math.hypot(ac[0], ac[1])
            # (where the robot picks, 0.75-1.65 m up, the ones left hang further in, behind the ones it picks)
            if ac[2] < 0.55 or rad > (1.1 if ac[2] > 1.9 else 1.0 if ac[2] > 1.72 else 0.85 if ac[2] < 0.72 else 0.6):
                continue
            sec = (int(((math.atan2(ac[1], ac[0]) + math.pi) / (2 * math.pi)) * 8) % 8, min(3, int((ac[2] - 0.55) / 0.5)))
            bins.setdefault(sec, []).append((sg, ac, r))
    for v in bins.values():
        rng.shuffle(v)
    keys = sorted(bins)
    rng.shuffle(keys)
    out, placed = [], []
    while len(out) < n and any(bins[k] for k in keys):
        for k in keys:                         # (one per sector in turn: all round, every height)
            while bins[k]:
                sg, ac, r = bins[k].pop()
                if any(np.linalg.norm(ac - q) < 0.13 for q in placed) or not tree.clear(ac, r, sg.idx):
                    continue
                placed.append(ac)
                out.append((sg, (ac + np.array([0, 0, r * 0.05]) - sg.p0) @ sg.R, rng.uniform(0, 2 * math.pi)))
                break
            if len(out) >= n:
                break
    tree._deco = ((n, seed), out)
    tree.deco_pts = placed
    return out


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
    wood = wood_skin(tree, P, N, F)
    card = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    idx_node = {}
    for s in tree.segs:
        prims = []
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
    # more apples, high in the crown and deep inside it, out of the arm's reach: there all the time, swaying with
    # their branches (the ones it picks hang lower, round the outside)
    am = apple_mesh(g)
    for i, (sg, pl, yaw) in enumerate(deco_apples(tree)):
        q = xyzw(mat_quat(sg.R.T @ rot_axis((0, 0, 1), yaw)))
        g.node("deco%d" % i, idx_node[sg.idx], tuple(pl), q, mesh=am)
    # the wood: one mesh, skinned to the segments' nodes (it bends with them, with no cracks where they meet)
    Pw, Nw, UVw, Fw, J4, W4 = wood
    joints = [idx_node[sg.idx] for sg in tree.segs]
    ibm = []
    for sg in tree.segs:
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = sg.R, sg.p0
        ibm.append(np.linalg.inv(M))
    sk = g.skin(joints, ibm)
    g.node("wood", -1, mesh=g.mesh([(m_bark, Pw, Nw, UVw, Fw, {"JOINTS_0": J4, "WEIGHTS_0": W4})]), skin=sk)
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


def lathe(prof, c=(0, 0, 0), R=np.eye(3), sides=32, a0=0.0, a1=2 * math.pi):
    """a surface of revolution about R's z through c: prof [(radius, z)], smooth round it, its texture u round, v
    along the profile"""
    prof = np.asarray(prof, float)
    c = np.asarray(c, float)
    m = len(prof)
    dr = np.gradient(prof[:, 0]) if m > 1 else np.zeros(1)
    dz = np.gradient(prof[:, 1]) if m > 1 else np.ones(1)
    P, N, UV, F = [], [], [], []
    for j in range(sides + 1):
        a = a0 + (a1 - a0) * j / sides
        ca, sa = math.cos(a), math.sin(a)
        for i, (r, z) in enumerate(prof):
            P.append(c + R @ np.array([r * ca, r * sa, z]))
            nr, nz = dz[i], -dr[i]
            ln = math.hypot(nr, nz) or 1.0
            N.append(R @ np.array([nr / ln * ca, nr / ln * sa, nz / ln]))
            UV.append((j / sides, i / max(1, m - 1)))
    for j in range(sides):
        for i in range(m - 1):
            a_, b_ = j * m + i, (j + 1) * m + i
            F += [(a_, b_, a_ + 1), (a_ + 1, b_, b_ + 1)]
    return np.array(P), np.array(N), np.array(UV), np.array(F)


def hex_bolt(c, R=np.eye(3), s=0.006, h=0.005):
    """a hex bolt head with its washer, on a face whose outward normal is R's z"""
    P1 = lathe([(s * 1.45, 0.0), (s * 1.45, 0.0012), (0.0, 0.0012)], c, R, 18)
    P2 = cyl_mesh(np.asarray(c) + R @ np.array([0, 0, 0.0012 + h / 2]), R, s, h, 6)
    return [P1, P2]


def arc_shell(c, R, r, w, a0, a1, t=0.006, n=18):
    """a curved shell (a fender): part of a cylinder about R's y of radius r, w wide, t thick, from angle a0 to a1"""
    P, N, UV, F = [], [], [], []
    for layer, rr in enumerate((r, r + t)):
        base = len(P)
        for i in range(n + 1):
            a = a0 + (a1 - a0) * i / n
            rad = np.array([math.cos(a), 0, math.sin(a)])
            for y in (-w / 2, w / 2):
                P.append(np.asarray(c) + R @ (rad * rr + np.array([0, y, 0])))
                N.append(R @ (rad * (1 if layer else -1)))
                UV.append((i / n, y))
        for i in range(n):
            a_ = base + 2 * i
            F += [(a_, a_ + 2, a_ + 1), (a_ + 1, a_ + 2, a_ + 3)] if layer else [(a_, a_ + 1, a_ + 2), (a_ + 1, a_ + 3, a_ + 2)]
    for side, y in ((0, -w / 2), (1, w / 2)):     # (the shell's edges)
        base = len(P)
        for i in range(n + 1):
            a = a0 + (a1 - a0) * i / n
            rad = np.array([math.cos(a), 0, math.sin(a)])
            for rr in (r, r + t):
                P.append(np.asarray(c) + R @ (rad * rr + np.array([0, y, 0])))
                N.append(R @ np.array([0, 1 if side else -1, 0]))
                UV.append((i / n, rr))
        for i in range(n):
            a_ = base + 2 * i
            F += [(a_, a_ + 1, a_ + 2), (a_ + 1, a_ + 3, a_ + 2)] if side else [(a_, a_ + 2, a_ + 1), (a_ + 1, a_ + 2, a_ + 3)]
    return np.array(P), np.array(N), np.array(UV), np.array(F)


def tex_paint(seed=21):
    """industrial paint on steel: a fine orange-peel relief, light scratches and scuffs (the roughness map's green),
    ambient occlusion in the scratches; for the rover's body"""
    h = w = 512
    peel = noise(h, w, 1.6, seed)
    rng = np.random.default_rng(seed)
    scr = np.zeros((h, w))
    y, x = np.mgrid[0:h, 0:w]
    for _ in range(90):                           # (scratches: short thin lines)
        x0, y0, a, L = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, np.pi), rng.uniform(8, 60)
        dx, dy = (x - x0 + w / 2) % w - w / 2, (y - y0 + h / 2) % h - h / 2
        u = dx * np.cos(a) + dy * np.sin(a)
        v = -dx * np.sin(a) + dy * np.cos(a)
        scr = np.maximum(scr, (np.abs(v) < 0.7) * (np.abs(u) < L) * rng.uniform(0.3, 1.0))
    scuff = np.clip((noise(h, w, 2.6, seed + 1) - 0.6) * 3, 0, 1)
    rough = np.clip(0.42 + 0.12 * (peel - 0.5) + 0.25 * scuff + 0.3 * scr, 0, 1)
    mr = np.dstack([np.zeros((h, w)), rough, np.zeros((h, w))])
    ao = np.clip(1 - 0.25 * scr - 0.1 * scuff, 0, 1)
    return (png(normal_map(0.6 * peel - 0.4 * scr, 2.0)), png(np.clip(mr * 255, 0, 255).astype(np.uint8)),
            png(np.clip(np.dstack([ao] * 3) * 255, 0, 255).astype(np.uint8)))


def tex_rubber(seed=23):
    """moulded rubber: a fine grain and mould marks (relief), matte"""
    h = w = 256
    n = noise(h, w, 1.2, seed)
    return png(normal_map(0.7 * n, 2.5))


def grime(P, z0=0.13, z1=0.36):
    """dust and grime on a vehicle's paint (vertex colours): darker and browner low down, near the wheels"""
    t = np.clip((P[:, 2] - z0) / (z1 - z0), 0, 1)
    c = np.ones((len(P), 4), np.float32)
    c[:, 0] = 0.62 + 0.38 * t
    c[:, 1] = 0.58 + 0.42 * t
    c[:, 2] = 0.52 + 0.48 * t
    return c


def tslot_profile(B, p0, L, Rz=np.eye(3), s=0.04):
    """an aluminium T-slot extrusion (s x s, a slot down the middle of each face), L long from p0 along Rz's z, its
    end caps black; B: buffers alu (the extrusion), dark (the slots' insides, the caps)"""
    h = s / 2
    lip, slot = 0.011, 0.0082
    c = np.asarray(p0, float) + Rz @ np.array([0, 0, L / 2])
    B["dark"].add(*box_mesh(c, (h - 0.0045, h - 0.0045, L / 2), Rz))       # (the dark slots seen inside)
    for sx in (-1, 1):
        for sy in (-1, 1):                            # (the four corners, each a lip on both faces)
            B["alu"].add(*box_mesh(c + Rz @ np.array([sx * (h - lip / 2), sy * (h - 0.002), 0]), (lip / 2, 0.002, L / 2), Rz))
            B["alu"].add(*box_mesh(c + Rz @ np.array([sx * (h - 0.002), sy * (h - lip / 2), 0]), (0.002, lip / 2, L / 2), Rz))
            B["alu"].add(*box_mesh(c + Rz @ np.array([sx * (h - 0.006), sy * (h - 0.006), 0]), (0.0045, 0.0045, L / 2), Rz))
    B["alu"].add(*box_mesh(c, (0.0075, 0.0075, L / 2), Rz))                 # (the core)
    for z in (0.0, L):
        B["dark"].add(*box_mesh(np.asarray(p0, float) + Rz @ np.array([0, 0, z]), (h + 0.0005, h + 0.0005, 0.0025), Rz))


def rover_glb():
    """models/rover.glb: what is built on the rover (a Leo Rover, models/leo_rover.glb, scaled 1.3; origin on the
    ground under its centre, x forward, y to the arm's side): a frame of T-slot rails on four posts bolted to its top
    plate, a tread-plate deck on it, aluminium angles holding the crate, e-stops; the arm on a bolted steel pipe; a
    T-slot mast with the stereo camera and an amber beacon on top (material beacon, for the view to flash)"""
    g = GLB()
    rng = np.random.default_rng(31)
    pn, pmr, pao = tex_paint()
    pn, pmr, pao = g.image(pn), g.image(pmr), g.image(pao)
    rb = g.image(tex_rubber())
    tn, ta, tmr = tex_tread()
    tn, ta, tmr = g.image(tn), g.image(ta), g.image(tmr)
    M = {
        "yel": g.material("rover_paint", (0.84, 0.6, 0.06), 1.0, 0.0, normal=pn, nscale=0.6, occlusion=pao, mr=pmr),
        "grey": g.material("panel_paint", (0.26, 0.27, 0.29), 1.0, 0.0, normal=pn, nscale=0.6, occlusion=pao, mr=pmr),
        "haz": g.material("hazard", (1, 1, 1), 0.55, 0.0, g.image(tex_hazard())),
        "rubber": g.material("rubber", (0.05, 0.05, 0.055), 0.85, 0.0, normal=rb, nscale=0.8),
        "plastic": g.material("black_plastic", (0.06, 0.065, 0.07), 0.5, 0.0),
        "steel": g.material("steel", (0.62, 0.63, 0.65), 0.32, 1.0),
        "zinc": g.material("zinc_bolts", (0.78, 0.78, 0.76), 0.35, 1.0),
        "deck": g.material("tread_plate", (0.86, 0.87, 0.89), 0.45, 1.0, normal=tn, nscale=1.2, occlusion=ta, mr=tmr),
        "pipe": g.material("pipe_steel", (0.8, 0.81, 0.83), 0.28, 1.0),
        "alu": g.material("aluminium", (0.8, 0.81, 0.83), 0.38, 1.0),
        "dark": g.material("dark_anodised", (0.07, 0.075, 0.08), 0.45, 0.6),
        "tyre": g.material("tyre", (0.035, 0.035, 0.04), 0.9, 0.0, normal=rb, nscale=1.2),
        "rim": g.material("rim_paint", (0.2, 0.21, 0.22), 0.4, 0.5),
        "crate": g.material("crate", (0.1, 0.28, 0.56), 0.22, 0.0, ext={"KHR_materials_clearcoat": {"clearcoatFactor": 0.8, "clearcoatRoughnessFactor": 0.08}}),
        "glass": g.material("lens", (0.01, 0.012, 0.015), 0.04, 0.3),
        "head": g.material("headlight", (0.95, 0.95, 0.9), 0.15, emissive=(0.9, 0.9, 0.82)),
        "tail": g.material("taillight", (0.7, 0.04, 0.03), 0.25, emissive=(0.5, 0.02, 0.01)),
        "stop": g.material("e_stop", (0.82, 0.05, 0.04), 0.35),
        "beacon": g.material("beacon", (1.0, 0.55, 0.05), 0.2, emissive=(0.25, 0.12, 0.0), ext={"KHR_materials_emissive_strength": {"emissiveStrength": 6.0}}),
        "led": g.material("status_led", (0.2, 0.75, 1.0), 0.3, emissive=(0.1, 0.5, 0.8)),
    }
    B = {k: MeshBuf() for k in M}
    add = lambda k, parts: [B[k].add(*q) for q in (parts if isinstance(parts, list) else [parts])]
    # the frame on the Leo Rover: four T-slot posts bolted to its top plate, a rectangle of T-slot rails round the deck
    # with two cross rails, the tread-plate deck screwed on top
    zf = DECK_Z - 0.006 - 0.02                     # (the rails' centre line)
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = sx * 0.30, sy * 0.12          # (on the flat of its top plate, clear of what stands on it)
            tslot_profile(B, (px, py, LEO_TOP), zf - 0.02 - LEO_TOP)
            add("alu", box_mesh(np.array([px, py, LEO_TOP + 0.003]), (0.035, 0.035, 0.003)))
            for bx in (-0.025, 0.025):
                add("zinc", hex_bolt(np.array([px + bx, py, LEO_TOP + 0.006]), np.eye(3), 0.004, 0.003))
    Rx = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)     # (a rail along x)
    Ry_ = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)    # (along y)
    for sy in (-1, 1):
        tslot_profile(B, (-0.55, sy * 0.34, zf), 1.1, Rx)
    for xx in (-0.53, -0.17, 0.17, 0.53):
        tslot_profile(B, (xx, -0.32, zf), 0.64, Ry_)
    for xx in (-0.53, -0.17, 0.17, 0.53):                          # (corner cubes where the rails meet)
        for sy in (-1, 1):
            add("dark", box_mesh(np.array([xx, sy * 0.34, zf]), (0.021, 0.021, 0.021)))
    P, N, UV, F = block_mesh(np.array([0.55, 0.36, 0.003]), rng, n=4, rr=0.002, rough=0.0)
    add("deck", (P + np.array([0, 0, DECK_Z - 0.003]), N, UV * 2.4, F))
    for xx in np.linspace(-0.51, 0.51, 8):                         # (the deck's countersunk screws)
        for sy in (-1, 1):
            add("zinc", lathe([(0.005, 0.0), (0.005, 0.0008), (0.0, 0.0012)], (xx, sy * 0.34, DECK_Z), np.eye(3), 10))
    # the crate's retainers: aluminium angles at its four corners, screwed to the deck, and a strap over it
    hx_, hy_ = CRATE_HALF
    for sx in (-1, 1):
        for sy in (-1, 1):
            c0 = np.array([CRATE_LOCAL[0] + sx * (hx_ + 0.006), sy * (hy_ + 0.006), DECK_Z + 0.04])
            add("alu", box_mesh(c0 + np.array([-sx * 0.02, 0, 0]), (0.025, 0.002, 0.04)))
            add("alu", box_mesh(c0 + np.array([0, -sy * 0.02, 0]), (0.002, 0.025, 0.04)))
            add("alu", box_mesh(c0 + np.array([sx * 0.012, sy * 0.012, -0.038]), (0.014, 0.014, 0.002)))
            add("zinc", hex_bolt(c0 + np.array([sx * 0.014, sy * 0.014, -0.036]), np.eye(3), 0.004, 0.003))
    # e-stops on the deck's rear corners
    for sy in (-1, 1):
        add("yel", lathe([(0.03, 0.0), (0.03, 0.022), (0.0, 0.022)], (0.5, sy * 0.3, DECK_Z), np.eye(3), 24))
        add("stop", lathe([(0.012, 0.0), (0.012, 0.01), (0.026, 0.014), (0.024, 0.024), (0.0, 0.028)], (0.5, sy * 0.3, DECK_Z + 0.022), np.eye(3), 24))
    # the arm's pedestal: a steel pipe on a flange bolted to the deck, gussets, a top flange the UR's base bolts to
    cx, cy = ARM_LOCAL[0], ARM_LOCAL[1]
    D = DECK_Z
    ztop = ARM_LOCAL[2]
    add("pipe", lathe([(0.065, D + 0.014), (0.065, ztop - 0.014)], (cx, cy, 0), np.eye(3), 40))
    add("pipe", lathe([(0.0, D), (0.13, D), (0.13, D + 0.014), (0.0, D + 0.014)], (cx, cy, 0), np.eye(3), 48))
    add("pipe", lathe([(0.0, ztop - 0.014), (0.095, ztop - 0.014), (0.095, ztop), (0.0, ztop)], (cx, cy, 0), np.eye(3), 48))
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        Rg = rot_axis((0, 0, 1), a)
        for kz, (rr_, hh_) in enumerate(((0.03, 0.022), (0.022, 0.042), (0.014, 0.062))):     # (a stepped gusset)
            add("pipe", box_mesh(np.array([cx, cy, 0]) + Rg @ np.array([0.065 + rr_, 0, D + 0.014 + hh_ / 2]), (rr_, 0.004, hh_ / 2), Rg))
    for k in range(8):
        a = (k + 0.5) * math.pi / 4
        add("zinc", hex_bolt(np.array([cx + 0.108 * math.cos(a), cy + 0.108 * math.sin(a), D + 0.014]), np.eye(3), 0.0065, 0.006))
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        add("zinc", lathe([(0.009, 0.0), (0.009, 0.004), (0.0, 0.004)], (cx + 0.082 * math.cos(a), cy + 0.082 * math.sin(a), ztop - 0.018), np.eye(3), 12))
    # the mast: a 40 mm T-slot extrusion on an angle bracket bolted to the deck; the stereo camera on its bracket,
    # the beacon on top
    mx, my = CAM_LOCAL[0], CAM_LOCAL[1] - 0.075
    top = CAM_LOCAL[2] + 0.07
    tslot_profile(B, (mx, my, D), top - D)
    for sx in (-1, 1):
        add("alu", box_mesh(np.array([mx + sx * 0.035, my, D + 0.03]), (0.015, 0.02, 0.03)))
        add("zinc", hex_bolt(np.array([mx + sx * 0.04, my, D]), np.eye(3), 0.005, 0.004))
    Rc = np.stack([cam_xyaxes()[:3], cam_xyaxes()[3:], np.cross(cam_xyaxes()[:3], cam_xyaxes()[3:])], 1)
    fwd = -Rc[:, 2]
    P, N, UV, F = block_mesh(np.array([0.088, 0.016, 0.017]), rng, n=6, rr=0.013, rough=0.0)
    Rh = np.stack([Rc[:, 0], -fwd, Rc[:, 1]], 1)            # (the housing: long across, thin along its view)
    if np.linalg.det(Rh) < 0:
        Rh[:, 1] = -Rh[:, 1]                                 # (a rotation, not a mirror: its faces stay outward)
    add("dark", (P @ Rh.T + CAM_LOCAL, N @ Rh.T, UV, F))
    for sx in (-0.06, 0.06):
        lc = CAM_LOCAL + Rc[:, 0] * sx + fwd * 0.0165
        Rl = np.stack([Rc[:, 0], Rc[:, 1], fwd], 1)
        add("alu", lathe([(0.011, 0.0), (0.011, 0.002), (0.0085, 0.002)], lc, Rl, 24))
        add("glass", lathe([(0.0085, 0.0005), (0.006, 0.003), (0.0, 0.0035)], lc, Rl, 24))
    add("led", cyl_mesh(CAM_LOCAL + fwd * 0.0168 + Rc[:, 1] * 0.009, np.stack([Rc[:, 0], Rc[:, 1], fwd], 1), 0.002, 0.001, 10))
    # (its bracket: a plate from the mast's face to the housing's back, two bolts in the slot)
    back = CAM_LOCAL - fwd * 0.017
    add("dark", box_mesh((back + np.array([mx, my + 0.02, back[2]])) / 2, (0.022, abs(back[1] - (my + 0.02)) / 2 + 0.003, 0.008)))
    for sx in (-0.018, 0.018):
        add("zinc", hex_bolt(np.array([mx + sx, my + 0.021, CAM_LOCAL[2] + 0.02]), rot_axis((1, 0, 0), -math.pi / 2), 0.004, 0.003))
    add("plastic", lathe([(0.0, 0.0), (0.04, 0.0), (0.04, 0.03), (0.036, 0.034), (0.0, 0.034)], (mx, my, top), np.eye(3), 32))
    add("beacon", lathe([(0.033, 0.0), (0.033, 0.03), (0.03, 0.05), (0.02, 0.064), (0.0, 0.068)], (mx, my, top + 0.034), np.eye(3), 32))
    add("plastic", lathe([(0.0, 0.0), (0.012, 0.0), (0.012, 0.006), (0.0, 0.008)], (mx, my, top + 0.1), np.eye(3), 16))
    # (the crate is its own 3D model: models/plastic_crate.glb, placed by the scene)
    mats = dict(M)
    prims = []
    for k in B:
        pr = B[k].prim(mats[k])
        prims.append(pr)
    g.node("rover_top", -1, mesh=g.mesh(prims))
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


def dry_leaf_png(leaf_png, col):
    """the model's leaf picture as a dead leaf: its veins and shading kept (its brightness), recoloured col (sRGB)"""
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(leaf_png)).convert("RGBA")
    a = np.asarray(im).astype(np.float32) / 255.0
    lum = a[..., :3] @ np.array([0.3, 0.59, 0.11], np.float32)
    lum = lum / max(1e-3, float(np.percentile(lum[a[..., 3] > 0.5], 90))) if (a[..., 3] > 0.5).any() else lum
    rgb = np.clip(np.array(col, np.float32)[None, None, :] * (0.45 + 0.65 * np.clip(lum, 0, 1.3))[..., None], 0, 1)
    out = np.concatenate([rgb, a[..., 3:]], -1)
    buf = io.BytesIO()
    Image.fromarray((out * 255).astype(np.uint8), "RGBA").save(buf, "PNG")
    return buf.getvalue()


def fallen_leaf(c, yaw, L, rng):
    """a leaf lying on the ground at c: flat, its edges and tip curling up a little as it dries"""
    d = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    sx = np.array([-d[1], d[0], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    W = L * 0.5
    curl, lift = rng.uniform(0.2, 0.7), rng.uniform(0.0, 0.25)
    P, N, Uv = [], [], []
    for j in range(3):
        v = j / 2
        for k in range(3):
            u = k / 2
            w = (u - 0.5) * W
            P.append(c + d * L * v + sx * w + up * (curl * abs(w) + lift * v * v * L))
            N.append(unit(up - sx * curl * np.sign(w) * 0.6 - d * lift * v))
            Uv.append((u, 1.0 - v))
    F = []
    for j in range(2):
        for k in range(2):
            a_ = j * 3 + k
            F += [(a_, a_ + 4, a_ + 1), (a_, a_ + 3, a_ + 4)]      # (wound to face up)
    return np.array(P), np.array(N), np.array(Uv), np.array(F)


GROUND_APPLES = 7


def ground_apples(seed=41):
    """windfalls lying in the grass of the bed from before the robot came: (place, turn as a matrix, old?)"""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < GROUND_APPLES:
        r, a = rng.uniform(0.22, SOIL_R - 0.1), rng.uniform(0, 2 * math.pi)
        p = np.array([r * math.cos(a), r * math.sin(a), 0.0])
        if any(np.linalg.norm(p[:2] - q[0][:2]) < 0.15 for q in out):
            continue
        tilt = rng.uniform(1.0, 1.9)                 # (lying on its side, its stem any way)
        R = rot_axis((0, 0, 1), rng.uniform(0, 2 * math.pi)) @ rot_axis((1, 0, 0), tilt)
        p[2] = bed_z(r) + 0.031 - 0.006               # (settled a little into the grass)
        out.append((p, R, len(out) % 3 == 2))
    return out


def ground_glb(leaf_png=None):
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
    # windfalls in the grass (some older, browner), there from the start and left there
    img_apple = g.image(tex_apple())
    fresh = apple_mesh(g, img=img_apple)
    old = apple_mesh(g, tint=(0.9, 0.78, 0.66), rough=0.6, name="apple_old", img=img_apple)
    for i, (p, R, aged) in enumerate(ground_apples()):
        g.node("windfall%d" % i, root, tuple(p), xyzw(mat_quat(R)), mesh=old if aged else fresh)
    # last year's leaves blown against the wall, both sides of it, in drifts: dry, yellow to brown, a few still green
    if leaf_png is not None:
        tints = [((0.86, 0.66, 0.22), 0.75), ((0.62, 0.38, 0.17), 0.8), ((0.42, 0.27, 0.15), 0.85), ((0.5, 0.56, 0.24), 0.7)]
        ims = [g.image(dry_leaf_png(leaf_png, col)) for col, _ in tints]
        bufs = [MeshBuf() for _ in tints]
        rng = np.random.default_rng(17)
        drifts = rng.uniform(0, 2 * math.pi, 14)
        for i in range(110):
            a = drifts[i % len(drifts)] + rng.normal(0, 0.12)
            outside = rng.random() < 0.6
            if outside:
                r = RING_R + WALL_T / 2 + 0.012 + abs(rng.normal(0, 0.06))
                z = 0.003 + 0.0015 * (i % 3)
            else:
                r = SOIL_R - 0.012 - abs(rng.normal(0, 0.05))
                z = bed_z(r) + 0.006 + 0.0015 * (i % 3)
            c = np.array([r * math.cos(a), r * math.sin(a), z])
            P, N, U, F = fallen_leaf(c, rng.uniform(0, 2 * math.pi), rng.uniform(0.06, 0.095), rng)
            bufs[int(rng.choice(len(tints), p=(0.35, 0.3, 0.2, 0.15)))].add(P, N, U, F)
        mats = [g.material("litter%d" % k, (1, 1, 1), rgh, 0.0, ims[k], alpha=True, double=True) for k, (col, rgh) in enumerate(tints)]
        g.node("litter", root, mesh=g.mesh([b.prim(m) for b, m in zip(bufs, mats)]))
    return g.bytes()


def butterflies(n=4):
    """four butterflies (models/butterfly.glb, a swallowtail with its flapping clip): drifting round the tree in wide
    loops, now and then a tighter one, now and then circling the rover instead; rising and sinking, gliding at times
    (slower wing beats); heading where they go. All from the view's clock (expressions), so they fly smoothly"""
    out = []
    rvx = "(@tree.rv[0] == null ? %.3f : @tree.rv[0])" % R_PATH
    rvy = "(@tree.rv[1] == null ? 0 : @tree.rv[1])"
    for k in range(n):
        rng = np.random.default_rng(71 + k)
        a = rng.uniform(0, 2 * math.pi, 9)
        sgn = 1 if k % 2 == 0 else -1
        w = 0.40 + 0.05 * k

        def xyz(T):
            s_ = "clamp(1.6 * sin(0.027 * %s + %.2f) - 0.5, 0, 1)" % (T, a[0])      # (0: round the tree, 1: round the rover)
            R = "((1.65 + 0.4 * sin(0.11 * {T} + {a1:.2f}) + 0.15 * sin(0.29 * {T} + {a2:.2f})) * (1 - {s}) + (0.8 + 0.25 * sin(0.17 * {T} + {a3:.2f})) * {s})".format(T=T, s=s_, a1=a[1], a2=a[2], a3=a[3])
            th = "(%d * %.3f * %s + 0.5 * sin(0.19 * %s + %.2f))" % (sgn, w, T, T, a[4])
            L = "(0.33 * clamp(1.5 * sin(0.07 * %s + %.2f), 0, 1))" % (T, a[5])     # (now and then a tight loop)
            lp = "(%d * 2.4 * %s)" % (sgn, T)
            x = "(%s * {s} + %s * cos(%s) + %s * cos(%s))".format(s=s_) % (rvx, R, th, L, lp)
            y = "(%s * {s} + %s * sin(%s) + %s * sin(%s))".format(s=s_) % (rvy, R, th, L, lp)
            # (never into the crown: pushed out to its edge)
            k_ = "max(1, 1.18 / max(0.05, sqrt(%s * %s + %s * %s)))" % (x, x, y, y)
            x, y = "(%s * %s)" % (x, k_), "(%s * %s)" % (y, k_)
            z = "(1.3 + 0.42 * sin(0.15 * {T} + {a6:.2f}) + 0.12 * sin(0.9 * {T} + {a7:.2f}) + 0.025 * sin(9.0 * {T}) + 0.45 * {s})".format(T=T, s=s_, a6=a[6], a7=a[7])
            return x, y, z

        T0, T1 = "@t", "(@t + 0.08)"
        x0, y0, z0 = xyz(T0)
        x1, y1, z1 = xyz(T1)
        out.append({"id": "butterfly%d" % (k + 1), "model": "models/butterfly.glb", "scale": 0.055 - 0.004 * k,
                    "position": [{"expr": x0}, {"expr": y0}, {"expr": z0}],
                    # (its head along the model's +y: turned to where it goes; tipping as it climbs or sinks, a little sway)
                    "rotation": [{"expr": "clamp(400 * (%s - %s), -25, 25) + 8 * sin(1.3 * @t + %.2f)" % (z1, z0, a[8])}, 0,
                                 {"expr": "deg(atan2(%s - %s, %s - %s)) - 90" % (y1, y0, x1, x0)}],
                    "animation": {"clip": "fly", "speed": {"expr": "max(0.35, 2.3 + 1.5 * sin(0.8 * @t + %.2f))" % a[8]}}})
    return out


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
    ss = [# (the soundtrack, under everything, looping; off with the view's other sounds)
          {"id": "music", "sound": "models/orchard_soundtrack.mp3", "volume": 0.3},
          {"id": "birds", "sound": "models/birds.wav", "volume": 0.2},
          {"id": "breeze", "sound": "models/breeze.wav", "volume": 0.05},
          {"id": "drive", "sound": "models/rover_motor.wav", "volume": {"expr": "0.2 * clamp(@tree.drive or 0, 0, 1)"}},
          # (the leaves, the stem, the branch and the crate: recorded sounds, kept in the project's models/)
          {"id": "leaves", "sound": "models/leaves_brush.wav", "volume": {"expr": "0.6 * clamp(@tree.rub or 0, 0, 1)"}},
          {"id": "strain", "sound": "models/stem_strain.wav", "on": {"expr": "(@tree.pull or 0) > 0.5"}, "volume": 0.55},
          {"id": "hit", "sound": "models/branch_hit.wav", "on": {"expr": "(@tree.hit or 0) > 0.5"}, "volume": 0.45},
          {"id": "fingers", "sound": "models/arm_joint.wav", "pitch": 1.7, "volume": {"expr": "0.04 * clamp(@tree.fv or 0, 0, 1)"}},
          {"id": "snap", "sound": "models/apple_pull.wav", "on": {"expr": "(@tree.snap or 0) > 0.5"}, "volume": 0.85},
          {"id": "thud", "sound": "models/apple_thud.wav", "on": {"expr": "(@tree.thud or 0) > 0.5"}, "volume": {"expr": "0.25 + 0.4 * (@tree.tv or 0.5)"}},
          {"id": "crate", "sound": "models/apple_crate.wav", "on": {"expr": "(@tree.crate or 0) > 0.5"}, "volume": {"expr": "0.12 + 0.18 * (@tree.tv or 0.5)"}}]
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
              # the rover: a Leo Rover (models/leo_rover.glb, scaled up), its wheels turning as it drives
              {"id": "rover", "model": "models/leo_rover.glb", "up": "z",
               "position": [{"expr": "@tree.rv[0] == null ? %.3f : @tree.rv[0]" % R_PATH}, {"expr": "@tree.rv[1] == null ? 0 : @tree.rv[1]"}, 0.0],
               "rotation": [0, 0, {"expr": "@tree.rv[2] == null ? 90 : @tree.rv[2]"}],
               # (on the circle round the tree the inner wheels (+y, the tree's side) run a shorter way than the outer
               # ones: each turns as far as its own track, R_PATH - y, so none slips)
               "parts": {"wheel%d" % i: {"rotation": [0, {"expr": "(@tree.rv[3] == null ? 0 : @tree.rv[3]) * %.4f" % (1.0 - wy / R_PATH)}, 0]}
                         for i, wy in enumerate(LEO_WHEEL_Y)}},
              # what is built on it: the frame and deck, the arm's pedestal, the mast with the camera and the beacon
              {"id": "rover_top", "model": "models/rover.glb", "up": "z", "parent": "rover", "position": [0, 0, 0],
               # (the beacon on the mast flashes amber, twice a second)
               "materials": {"beacon": {"emissive": {"expr": "sin(@t * 13) > 0.35 ? 16737280 : 1708032"}}}},
              {"id": "arm", "model": "models/ur_intelliman.robot.json.gz", "parent": "rover", "position": [float(x) for x in ARM_LOCAL],
               "rotation": [0, 0, math.degrees(ARM_YAW)], "joints": "@tree.arm", "angle_units": "rad",
               # (sap and leaf smears, scuffs: from brushing through the branches, more towards the gripper, none at its base)
               # (it grows as the run goes, on each part as much as that part has brushed through leaves and rubbed on
               # wood: most on the gripper and the forearm, least at the base)
               "wear": {"from": 2, "to": 9, "amount": {"expr": "@tree.wear == null ? 0 : 1"}, "links": "@tree.wear", "scale": 0.03}}]
    models += butterflies()
    # the apples already in the crate (from before, and from the rounds before this one): drawn on the rover, as many
    # as the run says (cf)
    pre = pour_pile(CRATE_PRE)
    for i in range(CRATE_MAX):
        p0, q0, r0 = pre[i] if i < len(pre) else (np.zeros(3), np.array([1.0, 0, 0, 0]), 0.04)
        dflt = list(p0) + [q0[1], q0[2], q0[3], q0[0], r0 / 0.04]
        e = lambda j: {"expr": "@pile.cp[%d] == null ? %.4f : @pile.cp[%d]" % (8 * i + j, dflt[j], 8 * i + j)}
        models.append({"id": "crated%d" % i, "model": "models/apple.glb", "up": "z", "parent": "rover",
                       "position": [e(0), e(1), e(2)], "quat": [e(3), e(4), e(5), e(6)], "scale": e(7),
                       "visible": {"expr": "(@pile.n == null ? %d : @pile.n) > %d" % (CRATE_PRE, i)}})
    # the crate itself: the stacking crate's 3D model, on the deck
    models.append({"id": "crate", "model": "models/plastic_crate.glb", "parent": "rover", "materials": {"Crate": {"color": "#2a5fd8"}},
                   "position": [float(CRATE_LOCAL[0]), float(CRATE_LOCAL[1]), float(CRATE_LOCAL[2] + 0.0206 * CRATE_SCALE)],
                   "rotation": [0, 0, 90], "scale": CRATE_SCALE})
    # the gripper's grasp point and frame (unseen): what the gripper cameras look at and ride with
    models.append({"id": "hand", "model": "models/apple.glb", "up": "z", "visible": False,
                   "position": [{"expr": "@tree.hp[%d] == null ? %.3f : @tree.hp[%d]" % (j, v, j)} for j, v in enumerate((R_PATH - 0.5, 0.0, 1.2))],
                   "quat": [{"expr": "@tree.hq[%d] == null ? %d : @tree.hq[%d]" % (j, 1 if j == 3 else 0, j)} for j in range(4)]})
    for k in range(N_APPLES):
        models.append({"id": "apple%d" % k, "model": "models/apple.glb", "up": "z",
                       "position": ["@tree.ap[%d]" % (3 * k + j) for j in range(3)], "quat": ["@tree.aq[%d]" % (4 * k + j) for j in range(4)],
                       "scale": "@tree.as[%d]" % k,
                       "visible": {"expr": "(@tree.av[%d] or 0) > 0.99" % k}, "reveal": {"wait": 5, "grow": 0.6}})
    return {"format": "esasim.scene/2", "title": "Apples from the tree", "units": "m", "up": "z",
            "renderer": {"bloom": {"strength": 0.35, "radius": 0.5, "threshold": 0.95}},
            "data": {"delay": 3.0, "smooth": 0.1, "events": "events"},
            # (the floor of the Robot Lab project's scenes: the studio, its slate floor with glowing lines, reflecting a little)
            # (the fill light from everywhere turned down, so the sun's shadows read: the backs of the stones, the
            # rover's sides, the arm under the canopy)
            "environment": {"sky": "studio", "ambient": 0.42, "ground": {"type": "checker", "size": 80, "tile": 0.5, "reflect": 0.3}},
            "lights": [{"type": "sun", "intensity": 3.4, "flare": {"size": 1.0, "intensity": 1.0}, "color": "#fff6e8", "elevation": 26, "azimuth": 135, "bias": -0.0004, "normal_bias": 0.004, "extent": 7.0}],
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


def rover_motor_wav(seconds=3.0, sr=22050):
    """the rover's drive, a seamless loop: its four hub motors' electric whine (with the inverter's tone over it), the
    gearboxes, and the lugged tyres on the ground (a soft crunch, pulsing as the lugs come round); 16-bit mono"""
    import wave, io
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
    x = 0.85 * x / np.abs(x).max()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return buf.getvalue()


# ── the sounds, made here (numpy only) ──────────────────────────────────────────────────────────────────────────────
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


def _band(x, sr, lo, hi, circular=True):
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


def snd_leaves(seconds=6.0, sr=22050, seed=1):
    """leaves brushed by the arm: a soft, full swish of foliage (no crackle), leaves sliding over one another and
    swinging back, in slow overlapping waves; a seamless loop"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    x = np.zeros(n)
    for _ in range(int(seconds * 34)):            # (each leaf's swish: a soft swell of hiss, 60 to 300 ms)
        L = int(rng.uniform(0.06, 0.3) * sr)
        s = int(rng.integers(0, n))
        e = np.sin(np.pi * np.linspace(0, 1, L)) ** 2
        x[(s + np.arange(L)) % n] += rng.normal(0, 1, L) * e * rng.uniform(0.3, 1.0)
    x = _band(x, sr, 350, 2600)                   # (soft and full: no bright top)
    t = np.arange(n) / sr
    f = lambda hz: round(hz * seconds) / seconds
    x *= 0.65 + 0.35 * np.sin(2 * np.pi * f(0.5) * t) ** 2
    return _wav(_norm(x, 0.7), sr)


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
    """an apple dropping on the soft mulch or the floor: a smooth, low, muffled thump, then a little roll"""
    rng = np.random.default_rng(seed)
    n = int(0.6 * sr)
    t = np.arange(n) / sr
    att = 1 - np.exp(-t / 0.004)                  # (a soft onset: no click)
    f = 48 + 30 * np.exp(-t / 0.05)
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.07) * att
    soft = _band(rng.normal(0, 1, n), sr, 60, 260) * np.exp(-t / 0.03) * att
    x = body + 0.35 * _norm(soft)
    s = int(0.16 * sr)                            # (a small second bump as it settles)
    x[s:] += 0.18 * body[:n - s]
    return _wav(_norm(x, 0.85), sr)


def snd_crate(sr=22050, seed=4):
    """an apple let go into a crate already holding apples: a muted, dull knock of apple on apple, the crate's plastic
    barely sounding under it"""
    rng = np.random.default_rng(seed)
    n = int(0.45 * sr)
    t = np.arange(n) / sr
    att = 1 - np.exp(-t / 0.003)
    knock = np.sin(2 * np.pi * np.cumsum(150 * np.exp(-t / 0.03) + 95) / sr) * np.exp(-t / 0.035) * att
    thud = _band(rng.normal(0, 1, n), sr, 90, 600) * np.exp(-t / 0.015) * att
    plastic = sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3)) * np.exp(-t / tau)
                  for f, a, tau in ((205, 0.12, 0.05), (390, 0.07, 0.03))) * att
    x = knock + 0.4 * _norm(thud) + plastic
    s = int(0.09 * sr)                            # (it rolls against its neighbour)
    x[s:] += 0.2 * knock[:n - s]
    return _wav(_norm(x, 0.8), sr)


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
    env = np.sin(np.pi * u) ** 1.5
    return env * (np.sin(ph) + harm * np.sin(2 * ph))


def snd_birds(seconds=24.0, sr=32000, seed=6):
    """songbirds near and far, happy: a warbler's quick rising trills, a blackbird's fluting phrases, a finch's
    sweet chirps, a tit's two-note call; scattered over a seamless loop, a little open-air echo"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    x = np.zeros(n)

    def put(sig, t0, amp):
        s = int(t0 * sr) % n
        idx = (s + np.arange(len(sig))) % n
        x[idx] += amp * sig

    def warbler(amp):
        t0 = rng.uniform(0, seconds)
        base = rng.uniform(3600, 4600)
        for k in range(int(rng.integers(6, 12))):
            put(_chirp(sr, 0.045, base - 900, base + 700, 0.7, 0.1), t0 + k * 0.065, amp * (0.8 + 0.2 * math.sin(k)))

    def blackbird(amp):
        t0 = rng.uniform(0, seconds)
        tt = t0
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
    """a very light breeze in the leaves: a faint, airy hush that swells and eases (no low rumble); a seamless loop"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f = lambda hz: round(hz * seconds) / seconds
    hush = _band(rng.normal(0, 1, n), sr, 700, 4200)
    g = 0.5 + 0.32 * np.sin(2 * np.pi * f(0.17) * t + 0.4) + 0.18 * np.sin(2 * np.pi * f(0.41) * t + 1.9)
    return _wav(_norm(_norm(hush) * g ** 1.5, 0.6), sr)


def orchard_sounds():
    """the orchard's sounds, made here: name -> WAV bytes"""
    return {"apple_thud.wav": snd_thud(),
            "arm_joint.wav": snd_joint(), "birds.wav": snd_birds(),
            "breeze.wav": snd_breeze(), "rover_motor.wav": rover_motor_wav()}


def models_run(ctx):
    """Apples: make the 3D models: the tree, the apple, the rover, the ground, and models/orchard.scene.json, for the
    project's assets (the arm's model and the sounds are those Make the 3D models wrote)"""
    seed = int(ctx.params.get("seed") or 1)
    tree = make_tree(ctx, seed)
    files = {"apple_tree.glb": mesh_tree_glb(tree) if isinstance(tree, MeshTree) else tree_glb(tree), "apple.glb": apple_glb(), "rover.glb": rover_glb(), "orchard_ground.glb": ground_glb(getattr(tree, "leaf1_png", None))}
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
        # (a new round: the last round's apples go and the new ones come on the tree - out of the camera's sight,
        # the 3D view sees to that (reveal) - rather than flying from where they were to where they hang now)
        it["av"] = [0 if n < 40 else 1] * N_APPLES
        it["stem_n"] = round(o.fstem[k], 1) if k is not None and o.attached[k] else 0.0
        it["grip_n"] = round(o.grip_n(), 1)
        b = o.branch_cm(k) if k is not None else 0.0
        prev["bend"] = max(prev["bend"], b)
        it["branch_cm"] = round(b, 1)
        ctx.telemetry("tree", it)
        if n % 25 == 0:
            ctx.telemetry("camera_picture", {"image": cam.picture()})

    rnd, last_rv = 0, None
    nxt = {}                              # (the next round's tree and apples, chosen in the background)
    pile = pour_pile(CRATE_PRE)
    # (a new layout of apples every round, and a different series every run: the seed setting fixes it, for a
    # repeatable run, when it is not 1)
    layout = int(time.time() * 1000) % 1000003 if seed == 1 else 7919 * seed
    ctx.log("Apples from the tree: a UR5e with the IntelliMan gripper on a rover; for each apple it drives round the tree, "
            "comes in level, takes the apple deep into the gripper, closes and pulls; %d apples a round, for up to %.0f minutes." % (N_APPLES, minutes))
    while not asked():
        rnd += 1
        tree = None
        if nxt.get("tree") is not None:      # (chosen while the last round went on, in its spare time: no pause)
            if DEBUG_T:
                print("JOIN at", round(time.time() - t0, 1), "ready", nxt.get("ready", False), flush=True)
            if nxt.get("steps") is not None:  # (not quite done: the rest now)
                for _ in nxt["steps"]:
                    pass
            tree = nxt["tree"]
        if tree is None:
            tree = make_tree(ctx, seed)
            choose_apples(tree, seed=layout + rnd)
        nxt.clear()
        nxt["tree"] = make_tree(ctx, seed)
        nxt["steps"] = choose_apples_steps(nxt["tree"], seed=layout + rnd + 1)

        def idle():
            """a piece of choosing the next round's apples, while there is spare time; True if it did one"""
            if nxt.get("steps") is None:
                return False
            try:
                next(nxt["steps"])
            except StopIteration:
                nxt["steps"] = None
                nxt["ready"] = True
                if DEBUG_T:
                    print("PREFETCH done at", round(time.time() - t0, 1), flush=True)
            return True
        _tt = time.time()
        o = Orchard(tree, log=ctx.log)
        if DEBUG_T:
            print("ORCHARD build %.2f" % (time.time() - _tt), flush=True)
        if len(pile) + len(tree.apples) > CRATE_MAX:          # (full: a fresh crate, with a few apples in it)
            pile = pour_pile(CRATE_PRE, seed=rnd)
            ctx.telemetry("events", {"text": "The crate is full: a fresh one on the rover"})
        o.set_pile(pile)
        ctx.telemetry("pile", o.pile_item())
        if last_rv is not None:          # (the rover stays where the last round left it: no jump)
            o.wear_acc = last_rv[3].copy()      # (and the arm keeps its wear)
            o.rv, o.wheel = last_rv[0].copy(), last_rv[1]
            o.set_rover(o.rv)
            o._yd = last_rv[2]
        cam = RoverCamera(o)
        for _ in range(250):
            o.step()
        o.rest_spurs()
        if DEBUG_T:
            print("ROUND READY %.2f" % (time.time() - _tt), flush=True)
        ctx.telemetry("events", {"text": "Round %d: %d apple%s on the tree" % (rnd, len(tree.apples), "" if len(tree.apples) == 1 else "s")})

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

        pick_all(o, pace=pace, stream=stream, stop=asked, on_pick=on_pick, on_event=lambda s: ctx.telemetry("events", {"text": s}), idle=idle)
        pile = pile + [(pl, ql, o.tree.apples[k][4]) for k, (pl, ql) in o.stored.items()]      # (they stay for the next round)
        ctx.telemetry("pile", o.pile_item([(pl, ql, o.tree.apples[k][4]) for k, (pl, ql) in o.stored.items()]))
        last_rv = (o.rv.copy(), o.wheel, getattr(o, "_yd", math.degrees(o.rv[2])), o.wear_acc.copy())
    out.close()
    n = len(rows)
    got = sum(r["in_crate"] for r in rows)
    forces = [r["detach_force_N"] for r in rows if r["detach_force_N"]]
    ctx.log("Done: %d apples tried in %d rounds, %d in the crate (%.0f%%); they came off at %.1f N on average (%.1f to %.1f N)." % (
        n, rnd, got, 100.0 * got / max(1, n), float(np.mean(forces or [0])), float(np.min(forces or [0])), float(np.max(forces or [0]))))
    return {"apples": n, "in_crate": got, "in_crate_pct": round(100.0 * got / max(1, n), 1)}
