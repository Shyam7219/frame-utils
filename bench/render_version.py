"""Process a recording with one version -> out_<ver>.mp4 (for side-by-side review). usage: python bench/render_version.py rec_dir ver"""
import os, sys, json, time, numpy as np, cv2
D, V = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import eyelock_ours as O
from iris_lock import IrisLock
from eye_snapshot import EyeSnap
from hybrid_lock import HybridLock
S = json.load(open(f"{D}/segments.json")); cap = cv2.VideoCapture(f"{D}/raw.mp4"); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
L = {"v1": lambda: IrisLock(O.LANDMARKER, gain=1.6, lids=True, lid_max_r=1.0, lid_gain=2.0), "hybrid": lambda: HybridLock(gain=1.6),
     "snapshot": lambda: EyeSnap(O.LANDMARKER, fps=S["fps"])}.get(V, lambda: EyeSnap(O.LANDMARKER, fps=S["fps"], **json.loads(os.environ.get("SNAPKW", "{}"))[V]))()
L.calibrate([F[i] for i in range(*S["seg"]["camera"])]); t0 = time.time(); out = [L.process(f) for f in F]; ms = (time.time() - t0) / len(F) * 1000
h, w = F[0].shape[:2]; vw = cv2.VideoWriter(f"{D}/out_{V}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), S["fps"], (w, h))
for f in out: vw.write(f)
vw.release(); print(V, f"{ms:.0f} ms/frame")
