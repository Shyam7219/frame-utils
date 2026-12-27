"""Eye close-ups on the reading-dot recording: camera look, top/bottom line, left/right word, for several versions side by side.
usage: python bench/eye_look.py out.jpg  (versions in env LOOK as JSON: {"name": {"kind": "lock|snap|hybrid", ...kwargs}})"""
import os, sys, json, numpy as np, cv2
OUTP = sys.argv[1] if len(sys.argv) > 1 else "logs/reading_dots/look.jpg"; sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import eyelock_ours as O, iris_lock as IL
from eye_snapshot import EyeSnap
D = "logs/reading_dots"; S = json.load(open(f"{D}/segments.json")); TG = json.load(open(f"{D}/targets.json")); cap = cv2.VideoCapture(f"{D}/raw.mp4"); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
V = json.loads(os.environ.get("LOOK", '{"snap": {"kind": "snap"}}')); OUT = {"input": F}
for n, kw in V.items():
    kw = dict(kw); kind = kw.pop("kind")
    if kind == "hybrid": from hybrid_lock import HybridLock; L = HybridLock(**kw)
    else: L = EyeSnap(O.LANDMARKER, **kw) if kind == "snap" else IL.IrisLock(O.LANDMARKER, **kw)
    L.calibrate([F[i] for i in range(*S["seg"]["camera"])]); OUT[n] = [L.process(f) for f in F]
M = IL.IrisLock(O.LANDMARKER)
ys = sorted(set(t[2] for t in TG if t[2] is not None)); xs = sorted(set(t[1] for t in TG if t[1] is not None))
pick = [("camera2", S["seg"]["camera2"][0] + 40)]
for (x, y) in [(xs[3], ys[0]), (xs[3], ys[-1]), (xs[0], ys[2]), (xs[-1], ys[2])]:
    fr = [i for i, t in enumerate(TG) if t[0] == "dots1" and t[1] == x and t[2] == y]; pick.append((f"dot x{x} y{y}", fr[len(fr) // 2 + 1]))
rows = []
for lab, i in pick:
    p = M.landmarks(F[i]); e = p[[33, 133, 362, 263]]; x0, x1 = e[:, 0].min(), e[:, 0].max(); cx, cy = (x0 + x1) / 2, e[:, 1].mean(); hw = (x1 - x0) * .62; hh = hw * .3
    tiles = []
    for n in OUT:
        t = cv2.resize(OUT[n][i][int(cy - hh):int(cy + hh), int(cx - hw):int(cx + hw)], (480, 140), interpolation=cv2.INTER_CUBIC); cv2.putText(t, f"{n} | {lab}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1); tiles.append(t)
    rows.append(np.hstack(tiles))
cv2.imwrite(OUTP, np.vstack(rows)); print("saved", OUTP)
