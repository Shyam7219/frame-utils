"""Score iris-lock versions on the reading-dot recording (bench/reading_dots_record.py), where the true gaze target is known per frame.
For every dot (40 word positions x 2 passes) the eye position is averaged over the frames after the eye arrived -> tracker noise averages out.
leak x/y = how far the eye still follows the dot (slope of eye position vs dot position, output / input). 0 % = eyes perfectly still.
usage: SEL=old,ext,... python bench/dots_eval.py [rec_dir]"""
import os, sys, json, time, numpy as np, cv2
D = sys.argv[1] if len(sys.argv) > 1 else "logs/reading_dots"; sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import eyelock_ours as O
from iris_lock import IrisLock, EYES
from hybrid_lock import HybridLock
from eye_snapshot import EyeSnap
import gaze_bench as GB, webcam_bench as WB
S = json.load(open(f"{D}/segments.json")); TG = json.load(open(f"{D}/targets.json")); cap = cv2.VideoCapture(f"{D}/raw.mp4"); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
fps = S["fps"]; M = IrisLock(O.LANDMARKER); P = [M.landmarks(f) for f in F]
cal = [i for k in ("camera", "camera2", "camera3") for i in range(*S["seg"][k])]
SKIP = max(1, int(round(0.15 * fps)))   # eye needs ~150 ms to arrive at a new dot
G = {}   # (pass, dot index) -> frames
for i, t in enumerate(TG):
    if t[0].startswith("dots") and t[1] is not None: G.setdefault((t[0], t[1], t[2]), []).append(i)
OPN = np.array([min(g["open"] for g in M._eye_geom(p)) if p is not None else np.nan for p in P]); O0 = np.nanpercentile(OPN[range(*S["seg"]["camera"])], 75)
BLINK = set(np.nonzero(~(OPN >= 0.6 * O0))[0].tolist()); BLINK |= {i + 1 for i in BLINK} | {i + 2 for i in BLINK}   # blink + 2 recovery frames: no visible gaze, excluded for every version
KEYS = [k for k, v in G.items() if len(v) > SKIP + 1]; print(len(F), "frames,", len(BLINK), "blink frames excluded,", len(KEYS), "dot fixations, eye width %.0f px" % np.nanmean([M._eye_geom(p)[0]["L"] for p in P if p is not None]), flush=True)
def dark_c(f, p):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32); out = []
    for e in EYES:
        m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [p[e["lid"]].astype(np.int32)], 1); ys, xs = np.nonzero(m); v = g[ys, xs]
        t = np.percentile(v, 35); w = np.clip(t - v, 0, None); A, B = p[e["corners"][0]], p[e["corners"][1]]
        out.append([(xs * w).sum() / w.sum() - (A[0] + B[0]) / 2, (ys * w).sum() / w.sum() - (A[1] + B[1]) / 2])
    return np.array(out).mean(0)
def lap(f, p):
    m = np.zeros(f.shape[:2], np.uint8)
    for e in EYES: cv2.fillPoly(m, [p[e["lid"]].astype(np.int32)], 1)
    return cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)[m > 0].var()
def judge(f, p):   # independent appearance-based gaze (ETH-XGaze judge), degrees (pitch, yaw)
    H, W = f.shape[:2]; K = np.array([[0.85 * W, 0, W / 2], [0, 0.85 * W, H / 2], [0, 0, 1.]])
    ok, rv, tv = cv2.solvePnP(O.ANCHORS, p[O.MP68][O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    return np.degrees(WB.judge3(f[:, :, ::-1].copy(), rv, tv, K))
def measure(outs):
    rows = []
    for k in KEYS:
        mp_, dk, lid, jg = [], [], [], []
        for i in G[k][SKIP:]:
            if P[i] is None or i in BLINK: continue
            q = M.landmarks(outs[i]); dk.append(dark_c(outs[i], P[i])); jg.append(judge(outs[i], P[i]))
            if q is not None: g = M._eye_geom(q); mp_.append(np.mean([x["uv"] * x["L"] for x in g], 0)); lid.append(np.mean([x["tb"][0] * x["L"] for x in g]))
        if mp_ and dk: rows.append([k[1], k[2], *np.mean(mp_, 0), *np.mean(dk, 0), np.mean(lid), *np.mean(jg, 0)])
    R = np.array(rows); X = np.c_[R[:, 0], R[:, 1], np.ones(len(R))]   # eye measure ~ a*dot_x + b*dot_y + c
    coef = np.linalg.lstsq(X, R[:, 2:], rcond=None)[0]
    rng = np.random.default_rng(0); bs = []
    for _ in range(300):   # bootstrap over dot fixations -> error bar of each slope
        ix = rng.integers(0, len(R), len(R)); bs.append(np.linalg.lstsq(X[ix], R[ix, 2:], rcond=None)[0])
    bs = np.array(bs); err = bs.std(0)
    resid = (R[:, 2:] - X @ coef).std(0)
    return dict(mp_x=coef[0, 0], mp_y=coef[1, 1], dk_x=coef[0, 2], dk_y=coef[1, 3], lid_y=coef[1, 4], jg_y=coef[1, 5], jg_x=coef[0, 6], noise=resid, e_jg_x=err[0, 6], e_jg_y=err[1, 5], e_lid=err[1, 4])
VAR = {"old": dict(edge="feather", lids=False, gain=1.0), "ext": dict(lids=False, gain=1.0), "ext_g13": dict(lids=False, gain=1.3),
       "ext_lids": dict(lids=True, gain=1.0), "ext_euro": dict(lids=False, gain=1.0, ema_iris=1.0, euro=(1.0, 10.0), fps=fps)}
VAR["v1"] = dict(gain=1.6, lids=True, lid_max_r=1.0, lid_gain=2.0)   # tagged iris-lock-v1
VAR["hyb"] = dict(hybrid=True, gain=1.6)                                   # model pitch + lock yaw
VAR["hyb_lids"] = dict(hybrid=True, gain=1.6, lids=True, lid_max_r=1.0, lid_gain=2.0)
VAR["snap10_corner"] = dict(snap=True, keep_pct=10, anchor="corner"); VAR["snap10"] = dict(snap=True, keep_pct=10)
VAR["snap_stiff"] = dict(snap=True, euro=(0.7, 0.05)); VAR["snap_ema"] = dict(snap=True, euro=None)
VAR["snap_noblink"] = dict(snap=True, blink_ratio=0.0, blink_drop=9.0); VAR["snap_fade1"] = dict(snap=True, fade_in=1)
VAR["snap_big"] = dict(snap=True, mask_w=0.48, mask_h=0.46)
VAR["model"] = dict(hybrid=True, axes=(1.0, 1.0), gain=0.0)                # current model alone (both axes)
VAR.update(json.loads(os.environ.get("EXTRA", "{}")))
base = measure(F); print("input slopes (px per 100 screen px): mediapipe x %.2f y %.2f | dark x %.2f y %.2f | upper lid y %.2f | judge yaw %.2f pitch %.2f deg" % tuple(100 * base[k] for k in ["mp_x", "mp_y", "dk_x", "dk_y", "lid_y", "jg_x", "jg_y"]), flush=True)
sh0 = {i: lap(F[i], P[i]) for i in range(0, len(F), 10) if P[i] is not None}; res = {}
for name in (os.environ["SEL"].split(",") if os.environ.get("SEL") else VAR):
    kw = dict(VAR[name]); hyb = kw.pop("hybrid", False); snap = kw.pop("snap", False)
    L = HybridLock(**kw) if hyb else EyeSnap(O.LANDMARKER, **kw) if snap else IrisLock(O.LANDMARKER, **kw); L.calibrate([F[i] for i in range(*S["seg"]["camera"])]); t0 = time.time(); outs = [L.process(f) for f in F]; ms = (time.time() - t0) / len(F) * 1000
    m = measure(outs); lk = {k: 100 * m[k] / base[k] for k in ["mp_x", "mp_y", "dk_x", "dk_y", "lid_y", "jg_x", "jg_y"]}
    sh = np.mean([lap(outs[i], P[i]) / v for i, v in sh0.items()]) * 100; res[name] = dict(leak=lk, sharp=sh, ms=ms)
    print(f"{name:10s} leak  mediapipe x {lk['mp_x']:4.0f}% y {lk['mp_y']:4.0f}% | dark x {lk['dk_x']:4.0f}% y {lk['dk_y']:4.0f}% | lid y {lk['lid_y']:4.0f}% | JUDGE x {lk['jg_x']:4.0f}±{100*m['e_jg_x']/abs(base['jg_x']):.0f}% y {lk['jg_y']:4.0f}±{100*m['e_jg_y']/abs(base['jg_y']):.0f}% | sharp {sh:3.0f}% | {ms:.0f} ms", flush=True)
json.dump(res, open(f"{D}/dots_results.json", "w"), indent=1)
