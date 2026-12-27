"""Stability / 'vibration' check: does an eye-contact version make the eyes shake, flicker or jump frame to frame?
For every frame pair the previous frame is aligned to the current one with the rigid face (nose/forehead/temples), so honest head
motion is removed; what is left inside the eye boxes is the eyes' own change.
  flicker  : mean |frame - aligned previous frame| in the eye boxes (grey levels), output vs input  (100 % = same as real video)
  jitter   : high-frequency wobble of the iris position relative to the rigid face (px std after removing the 0.5 s trend)
  jumps    : frames where the eye boxes change > 3x the input's typical change (visible pops)
Also saves filmstrips (8 consecutive frames per version) at moments of fastest head motion, for eyeballing.
usage: VERS=input,v1,snap,hybrid,model python bench/stability_eval.py rec_dir"""
import os, sys, json, time, numpy as np, cv2
D = sys.argv[1] if len(sys.argv) > 1 else "logs/reading_dots"; sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import eyelock_ours as O
from iris_lock import IrisLock
from eye_snapshot import EyeSnap, RIGID
from hybrid_lock import HybridLock
import webcam_bench as WB
S = json.load(open(f"{D}/segments.json")); cap = cv2.VideoCapture(f"{D}/raw.mp4"); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
fps = S["fps"]; M = IrisLock(O.LANDMARKER)
_C = f"{D}/cache_landmarks.npy"   # input landmarks computed once, reused by every run (and every parallel process)
if os.path.exists(_C): P = [None if np.isnan(x).all() else x for x in np.load(_C)]
else: P = [M.landmarks(f) for f in F]; np.save(_C, np.array([x if x is not None else np.full((478, 2), np.nan, np.float32) for x in P]))
CAL = range(*S["seg"]["camera"])
def make(name):
    if name == "v1": return IrisLock(O.LANDMARKER, gain=1.6, lids=True, lid_max_r=1.0, lid_gain=2.0)
    if name == "snap": return EyeSnap(O.LANDMARKER)
    if name.startswith("snap_"): return EyeSnap(O.LANDMARKER, **json.loads(os.environ.get("SNAPKW", "{}")).get(name, {}))
    if name == "hybrid": return HybridLock(gain=1.6)
    if name == "model":
        class _M:
            def __init__(s): s.p = O.Pipeline()
            def calibrate(s, fr): return 0
            def process(s, f): return s.p.process(f)
        return _M()
def run(name):
    if name == "input": return list(F), 0.
    L = make(name); L.calibrate([F[i] for i in CAL]); t0 = time.time(); out = [L.process(f) for f in F]; return out, (time.time() - t0) / len(F) * 1000
def eyebox(p, pad=0.35):
    e = p[[33, 133, 362, 263, 159, 145, 386, 374]]; x0, y0 = e.min(0); x1, y1 = e.max(0); w = x1 - x0
    return int(x0 - pad * w * .3), int(y0 - pad * w * .4), int(x1 + pad * w * .3), int(y1 + pad * w * .4)
k = max(3, int(round(fps * 0.5)) | 1)
def sm(x): return np.array([np.convolve(np.pad(c, k // 2, mode="edge"), np.ones(k) / k, "valid") for c in np.atleast_2d(x.T)]).T
def head_speed(i):
    if i == 0 or P[i] is None or P[i - 1] is None: return 0.
    return float(np.linalg.norm(P[i][RIGID] - P[i - 1][RIGID], axis=1).mean())
HS = np.array([head_speed(i) for i in range(len(F))])
def judge(f, p):
    H, W = f.shape[:2]; K = np.array([[0.85 * W, 0, W / 2], [0, 0.85 * W, H / 2], [0, 0, 1.]])
    ok, rv, tv = cv2.solvePnP(O.ANCHORS, p[O.MP68][O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    return np.degrees(WB.judge3(f[:, :, ::-1].copy(), rv, tv, K))
JI = list(range(0, len(F), 2))
def eyesharp(f, p):
    x0, y0, x1, y1 = eyebox(p, 0.2); r = f[max(y0, 0):y1, max(x0, 0):x1]
    return cv2.Laplacian(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var() if r.size else np.nan
def judges(out): return {i: judge(out[i], P[i]) for i in JI if P[i] is not None}
J0 = None; GC = None
def stats(out):
    fl, jit = [], []
    for i in range(1, len(F)):
        if P[i] is None or P[i - 1] is None: fl.append(np.nan); jit.append([np.nan] * 2); continue
        A, _ = cv2.estimateAffinePartial2D(P[i - 1][RIGID].astype(np.float32), P[i][RIGID].astype(np.float32), method=cv2.LMEDS)
        x0, y0, x1, y1 = eyebox(P[i]); H, W = F[i].shape[:2]; x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        prev = cv2.warpAffine(out[i - 1], A, (W, H), flags=cv2.INTER_LINEAR)
        fl.append(float(np.abs(out[i][y0:y1, x0:x1].astype(np.float32) - prev[y0:y1, x0:x1].astype(np.float32)).mean()))
        q = M.landmarks(out[i])   # iris position in face coordinates (relative to rigid points' centroid, scaled)
        if q is None: jit.append([np.nan] * 2); continue
        c = P[i][RIGID].mean(0); s = np.linalg.norm(P[i][RIGID] - c, axis=1).mean() / 100
        jit.append(list(((q[468] + q[473]) / 2 - c) / s))
    fl = np.array(fl); J = np.array(jit); J = np.where(np.isnan(J), np.nanmean(J, 0), J); hf = J - sm(J)
    return fl, hf
SEGS = {k: v for k, v in S["seg"].items() if v[1] > v[0]}
res = {}; FL0 = None; strips = {}
fast = np.argsort(HS)[::-1]; fast = [i for i in fast if 4 <= i < len(F) - 5][:1]   # fastest head-motion moment
still = [S["seg"]["camera2" if "camera2" in S["seg"] else "camera"][0] + 20]
def cached_input():
    c = f"{D}/cache_input_stats.npz"
    if os.path.exists(c): z = np.load(c, allow_pickle=True); return z["fl"], z["hf"], z["jg"].item()
    fl, hf = stats(F); jg = judges(F); np.savez(c, fl=fl, hf=hf, jg=np.array(jg, dtype=object)); return fl, hf, jg
for name in ["input"] + [v for v in os.environ.get("VERS", "v1,snap").split(",") if v != "input"]:
    if name == "input": out, ms = F, 0.; fl, hf, JG = cached_input()
    else: out, ms = run(name); fl, hf = stats(out); JG = judges(out)
    if FL0 is None: FL0 = fl; J0 = JG; GC = np.mean([J0[i] for i in J0 if CAL.start <= i < CAL.stop], 0)
    r = dict(ms=ms)
    for sname, (a, b) in SEGS.items():
        sl = slice(max(a, 1) - 1, b - 1)
        ii = [i for i in JI if a <= i < b and i in JG and i in J0]; g = np.array([JG[i] for i in ii]); g0 = np.array([J0[i] for i in ii])
        r[sname] = dict(flicker_pct=100 * float(np.nanmean(fl[sl]) / max(np.nanmean(FL0[sl]), 1e-6)), jitter_px=float(np.nanstd(hf[sl])),
                        jumps=int(np.nansum(fl[sl] > 3 * np.nanmedian(FL0[sl]))),
                        gaze_move_pct=100 * float(np.hypot(*g.std(0)) / max(np.hypot(*g0.std(0)), 1e-6)) if len(g) > 2 else np.nan,
                        contact_deg=float(np.mean(np.hypot(*(g - GC).T))) if len(g) else np.nan,
                        sharp_pct=100 * float(np.nanmean([eyesharp(out[i], P[i]) / max(eyesharp(F[i], P[i]), 1e-6) for i in range(a, b, 3) if P[i] is not None])))
    hi = HS[1:] > np.percentile(HS[1:], 90)   # fastest 10 % of head motion
    r["fast_head"] = dict(flicker_pct=100 * float(np.nanmean(fl[hi]) / max(np.nanmean(FL0[hi]), 1e-6)), jitter_px=float(np.nanstd(hf[hi])), jumps=int(np.nansum(fl[hi] > 3 * np.nanmedian(FL0[hi]))))
    res[name] = r; print(name, f"{ms:.0f} ms", {s: {kk: round(v, 2) for kk, v in d.items()} for s, d in r.items() if isinstance(d, dict)}, flush=True)
    picks = [("fast", fast[0]), ("still", still[0])] + [(sn, a + 4 + int(np.argmax(HS[a + 4:b - 5]))) for sn, (a, b) in SEGS.items() if b - a > 12]
    for tag, idx in picks:
        tiles = []
        for j in range(idx - 3, idx + 5):
            p = P[j] if P[j] is not None else P[idx]; x0, y0, x1, y1 = eyebox(p, 0.6)
            t = cv2.resize(out[j][max(y0, 0):y1, max(x0, 0):x1], (300, 90)); cv2.putText(t, f"{name} {j}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 0), 1); tiles.append(t)
        strips.setdefault(tag, []).append(np.hstack(tiles))
TAG = os.environ.get("TAG", "")
for tag, rows in strips.items(): cv2.imwrite(f"{D}/strip_{tag}{TAG}.jpg", np.vstack(rows))
json.dump(res, open(f"{D}/stability{TAG}.json", "w"), indent=1); print("saved", f"{D}/stability{TAG}.json")
