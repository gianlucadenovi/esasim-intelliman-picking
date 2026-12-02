# ── EsaSim block ──────────────────────────────────────────────────────
# IntelliMan · arm mesh check (ws-intelliman-arm-mesh-check) · version 3 · worker block, Python: def run(ctx)
# Reports the UR 3MF's parts and renders the arm shaded three ways (raw, current pipeline, candidate fix).
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-01
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   in          Files (3mf)               The UR's 3MF · several
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   files       Files (png)               Renders
#   result      Metrics (json)            Result
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   (none)
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages numpy, pillow (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Diagnose the UR arm's look: read eSeries_UR3e.3mf, report each link's parts (triangles, winding, open edges) and
render the arm (upright pose) shaded as the 3D view shades it (vertex normals from the faces sharing a vertex), for:
  raw   - the file's triangles, welded with a 40 degree crease
  now   - the block's pipeline (grid clustering at 0.4 mm, then the same weld)
  fix   - candidate: no clustering, orientation made consistent, 30 degree crease"""
import io, math, re, zipfile, json
import numpy as np

UR5E = [((0.0, 0.0, 162.5), (0.0, 0.0, 0.0)), ((0.0, 0.0, 0.0), (math.pi / 2, 0.0, 0.0)),
        ((-425.0, 0.0, 0.0), (0.0, 0.0, 0.0)), ((-392.2, 0.0, 133.3), (0.0, 0.0, 0.0)),
        ((0.0, -99.7, 0.0), (math.pi / 2, 0.0, 0.0)), ((0.0, 99.6, 0.0), (-math.pi / 2, 0.0, 0.0))]
UR_GIRTH = 1.04
UR_Z_IN = [0.0, 103.85, 199.85, 347.4, 443.4, 560.6, 608.6, 693.95, 2000.0]
UR_Z_OUT = [0.0, 112.58, 212.42, 537.58, 637.42, 929.78, 979.7, 1079.4, 1079.4 + 1306.05 * 1.04]
UR_Y_IN = [-2000.0, 0.0, 131.05, 223.15, 2000.0]
UR_Y_OUT = [-2000.0 * 1.04, 0.0, 133.3, 232.9, 232.9 + 1776.85 * 1.04]
LINKS = ["Base", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6"]
UPRIGHT = (0.0, -1.5707963, 0.0, -1.5707963, 0.0, 0.0)


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def frames(q):
    T, out = np.eye(4), [np.eye(4)]
    for (xyz, rpy), a in zip(UR5E, q):
        A = np.eye(4); A[:3, :3] = rot_rpy(*rpy); A[:3, 3] = np.array(xyz) / 1000.0
        Z = np.eye(4); Z[:3, :3] = rz(a)
        T = T @ A @ Z
        out.append(T.copy())
    return out


def mat3mf(s):
    v = [float(x) for x in s.split()]
    M = np.eye(4); M[:3, :3] = np.array(v[:9]).reshape(3, 3).T; M[:3, 3] = v[9:12]
    return M


def to_base(P):
    X, Y, Z = P[:, 0] * UR_GIRTH, np.interp(P[:, 1], UR_Y_IN, UR_Y_OUT), np.interp(P[:, 2], UR_Z_IN, UR_Z_OUT)
    return np.stack([-X, -Y, Z], -1) / 1000.0


def decimate(tris, cell):
    v = tris.reshape(-1, 3).astype(np.float64)
    keys = np.floor(v / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True); inv = inv.reshape(-1)
    sums = np.zeros((len(uniq), 3)); np.add.at(sums, inv, v)
    verts = sums / np.bincount(inv, minlength=len(uniq))[:, None]
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if len(f):
        _, idx = np.unique(np.sort(f, axis=1), axis=0, return_index=True); f = f[np.sort(idx)]
    used = np.unique(f); remap = -np.ones(len(verts), np.int64); remap[used] = np.arange(len(used))
    return verts[used], remap[f]


def weld(v, f, crease=40.0, tol=2e-5):
    v, f = np.asarray(v, float), np.asarray(f, np.int64).reshape(-1, 3)
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    _, key = np.unique(np.round(tri.reshape(-1, 3) / tol).astype(np.int64), axis=0, return_inverse=True)
    key = key.reshape(-1); cn = np.repeat(fn, 3, axis=0); cos = math.cos(math.radians(crease))
    out = np.empty(len(key), np.int64); order = np.argsort(key, kind="stable"); nxt = 0
    for grp in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        reps = []
        for c in grp:
            for rn, idx in reps:
                if cn[c] @ rn > cos:
                    out[c] = idx; break
            else:
                reps.append((cn[c], nxt)); out[c] = nxt; nxt += 1
    pos = np.zeros((nxt, 3)); pos[out] = tri.reshape(-1, 3)
    return pos, out.reshape(-1, 3)


def edge_stats(V, F):
    """open edges, edges shared by >2 faces, edges whose two faces run them the same way (flipped neighbours)"""
    _, key = np.unique(np.round(V / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    f = key.reshape(-1)[F] if F.max() < len(key) else F
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    s = np.sort(e, 1)
    u, inv, cnt = np.unique(s, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    fwd = (e[:, 0] < e[:, 1]).astype(int)
    fw = np.bincount(inv, fwd, len(u))
    two = cnt == 2
    flipped = two & ((fw == 2) | (fw == 0))
    return int((cnt == 1).sum()), int((cnt > 2).sum()), int(flipped.sum()), int(two.sum())


def orient(V, F):
    """make neighbouring faces agree (flood fill over shared edges), then point each shell outwards (signed volume)"""
    _, key = np.unique(np.round(V / 1e-7).astype(np.int64), axis=0, return_inverse=True)
    key = key.reshape(-1)
    f = key[F].copy()
    F = F.copy()
    n = len(f)
    from collections import defaultdict
    emap = defaultdict(list)
    for i in range(n):
        a, b, c = f[i]
        for x, y in ((a, b), (b, c), (c, a)):
            emap[(min(x, y), max(x, y))].append(i)
    seen = np.zeros(n, bool); shell = -np.ones(n, np.int64); ns = 0
    for s0 in range(n):
        if seen[s0]:
            continue
        stack = [s0]; seen[s0] = True; shell[s0] = ns
        while stack:
            i = stack.pop()
            a, b, c = f[i]
            for x, y in ((a, b), (b, c), (c, a)):
                nb = emap[(min(x, y), max(x, y))]
                if len(nb) != 2:
                    continue
                j = nb[0] if nb[1] == i else nb[1]
                if seen[j]:
                    continue
                aj, bj, cj = f[j]
                same = (x, y) in ((aj, bj), (bj, cj), (cj, aj))
                if same:                       # (j runs the edge the same way: flip j)
                    f[j] = f[j][[0, 2, 1]]; F[j] = F[j][[0, 2, 1]]
                seen[j] = True; shell[j] = ns; stack.append(j)
        ns += 1
    for s in range(ns):
        m = shell == s
        t = V[F[m]]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()
        if vol < 0:
            F[m] = F[m][:, [0, 2, 1]]
    return F, ns


def read_links(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    s = z.read([n for n in z.namelist() if n.lower().endswith(".model")][0]).decode("utf-8", "replace")
    objs = {}
    for oid, attrs, body in re.findall(r'<object id="(\d+)"([^>]*)>(.*?)</object>', s, re.S):
        nm = re.search(r'name="([^"]*)"', attrs); nm = nm.group(1) if nm else ""
        if "<mesh>" in body:
            V = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', body), float)
            Tr = np.array(re.findall(r'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"', body), np.int64)
            objs[oid] = ("mesh", nm, V, Tr)
        else:
            comps = [(c, mat3mf(t) if t else np.eye(4)) for c, t in re.findall(r'<component objectid="(\d+)"(?: transform="([^"]*)")?', body)]
            objs[oid] = ("comp", nm, comps)
    fr = frames(UPRIGHT)
    links, report = {}, []
    for oid, o in objs.items():
        if o[0] != "comp":
            continue
        k = next((i for i, L in enumerate(LINKS) if o[1].startswith("Copy of %s_" % L)), None)
        if k is None:
            continue
        M = np.eye(4)
        for o2 in objs.values():
            if o2[0] == "comp":
                for c, Mc in o2[2]:
                    if c == oid:
                        M = Mc
        parts = []
        for c, Mc in o[2]:
            if objs.get(c, ("",))[0] != "mesh":
                continue
            nm, V, Tr = objs[c][1], objs[c][2], objs[c][3]
            A = M @ Mc
            P = V @ A[:3, :3].T + A[:3, 3]
            det = np.linalg.det(A[:3, :3])
            cable = k == 0 and np.abs(P[:, 2]).max() > 130
            Pf = np.stack([P[:, 0], -P[:, 2], P[:, 1]], -1)
            Pu = to_base(Pf)
            Fi = np.linalg.inv(fr[k])
            Pl = Pu @ Fi[:3, :3].T + Fi[:3, 3]
            op, nm2, fl, two = edge_stats(V, Tr)
            report.append({"link": k, "part": nm, "tris": int(len(Tr)), "verts": int(len(V)), "det": round(float(det), 4),
                           "open_edges": op, "nonmanifold": nm2, "flipped_pairs": fl, "shared_edges": two,
                           "cable": bool(cable), "bbox_mm": [round(float(x), 1) for x in (P.max(0) - P.min(0))]})
            parts.append((nm, Pl, Tr, len(Tr), cable, Pf / 1000.0))
        links[k] = parts
    return links, report, fr


def vnormals(v, f):
    t = v[f]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def render(meshes, eye, target, W=900, H=900, fov=30.0):
    eye, target = np.array(eye, float), np.array(target, float)
    fwd = target - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    fpx = 0.5 * H / math.tan(math.radians(fov) / 2)
    img = np.full((H, W, 3), 235.0); zb = np.full((H, W), np.inf)
    L1 = np.array([0.4, -0.6, 0.7]); L1 /= np.linalg.norm(L1)
    L2 = np.array([-0.6, 0.5, 0.3]); L2 /= np.linalg.norm(L2)
    vd = -fwd
    hv = L1 + vd; hv /= np.linalg.norm(hv)
    for v, f, n, rgb in meshes:
        d = v - eye
        x, y, z = d @ right, d @ up, d @ fwd
        sx, sy = W / 2 + fpx * x / z, H / 2 - fpx * y / z
        for tri in f:
            a, b, c = tri
            xs, ys = sx[[a, b, c]], sy[[a, b, c]]
            x0, x1 = int(max(0, math.floor(xs.min()))), int(min(W - 1, math.ceil(xs.max())))
            y0, y1 = int(max(0, math.floor(ys.min()))), int(min(H - 1, math.ceil(ys.max())))
            if x0 > x1 or y0 > y1:
                continue
            den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if abs(den) < 1e-12:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
            w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
            w2 = 1 - w0 - w1
            m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not m.any():
                continue
            zz = w0 * z[a] + w1 * z[b] + w2 * z[c]
            sub = zb[y0:y1 + 1, x0:x1 + 1]
            m &= zz < sub
            if not m.any():
                continue
            nn = w0[..., None] * n[a] + w1[..., None] * n[b] + w2[..., None] * n[c]
            nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-9)
            sh = 0.18 + 0.62 * np.clip(nn @ L1, 0, 1) + 0.25 * np.clip(nn @ L2, 0, 1)
            spec = 0.35 * np.clip(nn @ hv, 0, 1) ** 40
            back = (nn @ vd) < 0
            col = np.clip(np.array(rgb)[None, None] * sh[..., None] * 255 + spec[..., None] * 255, 0, 255)
            col[back] = np.array([150, 30, 30])
            sub[m] = zz[m]
            img[y0:y1 + 1, x0:x1 + 1][m] = col[m]
    return img.astype(np.uint8)


def run(ctx):
    from PIL import Image
    src = [f for f in ctx.inputs.get("in", []) if f.name.lower().endswith(".3mf")][0]
    links, report, fr = read_links(open(src.path, "rb").read())
    for r in report:
        ctx.log(json.dumps(r))
    variants = {}
    for name in ("orig", "flat"):
        ms = []
        for k, parts in sorted(links.items()):
            for p in parts:
                if p[4]:
                    continue
                if name == "orig":
                    tri = p[5][p[2]].reshape(-1, 3)
                    f = np.arange(len(tri)).reshape(-1, 3)
                    t = tri[f]
                    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
                    ms.append((tri, f, np.repeat(fn, 3, axis=0), (0.42, 0.62, 0.86)))
                else:
                    T = fr[k]
                    tri = p[1][p[2]].reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
                    f = np.arange(len(tri)).reshape(-1, 3)
                    t = tri[f]
                    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
                    ms.append((tri, f, np.repeat(fn, 3, axis=0), (0.42, 0.62, 0.86)))
        variants[name] = ms
    for name in ():
        ms = []
        for k, parts in sorted(links.items()):
            Ps = [p[1] for p in parts if p[3] >= 400 and not p[4]]
            Is, n0 = [], 0
            for p in parts:
                if p[3] >= 400 and not p[4]:
                    Is.append(p[2] + n0); n0 += len(p[1])
            if not Ps:
                continue
            P = np.concatenate(Ps); I = np.concatenate(Is)
            if name == "now":
                v, f = decimate(P[I] * 1000.0, 0.4); v = v / 1000.0
                v, f = weld(v, f)
            elif name == "raw":
                v, f = weld(P, I)
            else:
                I2, ns = orient(P, I)
                v, f = weld(P, I2, crease=30.0)
                ctx.log("link %d: %d triangles, %d shells after orienting" % (k, len(f), ns))
            if name != "raw":
                ctx.log("%s link %d: %d triangles, %d vertices" % (name, k, len(f), len(v)))
            T = fr[k]
            vw = v @ T[:3, :3].T + T[:3, 3]
            n = vnormals(v, f) @ T[:3, :3].T
            ms.append((vw, f, n, (0.42, 0.62, 0.86) if k not in (0, 6) else (0.5, 0.5, 0.55)))
        variants[name] = ms
    views = {"shoulder": ((0.45, -0.35, 0.3), (0, 0, 0.16))}
    out = {}
    for name, ms in variants.items():
        for vn, (eye, tg) in views.items():
            if name == "orig":
                eye, tg = (0.28, -0.22, 0.2), (0, 0, 0.13)
            img = render(ms, eye, tg, W=700, H=700, fov=60 if vn == "front" else 40)
            p = ctx.output("files", "%s_%s.png" % (name, vn))
            Image.fromarray(img).save(p)
            out["%s_%s" % (name, vn)] = 1
            ctx.progress(min(99, len(out) * 11), "%s %s" % (name, vn))
    return {"parts": len(report), "renders": len(out)}
