"""Big eye close-ups from the rendered versions at N reading moments -> review_frames.jpg. usage: python bench/review_frames.py rec_dir v1,hybrid,snapshot N"""
import os, sys, json, numpy as np, cv2
D, VERS, N = sys.argv[1], ["input"] + sys.argv[2].split(","), int(sys.argv[3]); sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import eyelock_ours as O
from iris_lock import IrisLock
S = json.load(open(f"{D}/segments.json")); M = IrisLock(O.LANDMARKER)
caps = {v: cv2.VideoCapture(f"{D}/raw.mp4" if v == "input" else f"{D}/out_{v}.mp4") for v in VERS}
def grab(v, i): c = caps[v]; c.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = c.read(); return f
rows = []
for i in np.linspace(S["seg"]["reading"][0] + 15, S["seg"]["reading"][1] - 15, N).astype(int):
    fi = grab("input", i); p = M.landmarks(fi)
    if p is None: continue
    e = p[[33, 133, 362, 263]]; x0, x1 = e[:, 0].min(), e[:, 0].max(); cx, cy = (x0 + x1) / 2, e[:, 1].mean(); hw = (x1 - x0) * .62; hh = hw * .3
    tiles = []
    for v in VERS:
        f = fi if v == "input" else grab(v, i); t = cv2.resize(f[int(cy - hh):int(cy + hh), int(cx - hw):int(cx + hw)], (600, 174), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, f"{v}  t={i / S['fps']:.1f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2); tiles.append(np.pad(t, ((3, 3), (3, 3), (0, 0)), constant_values=255))
    rows.append(np.hstack(tiles))
cv2.imwrite(f"{D}/review_frames.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92]); print("saved", f"{D}/review_frames.jpg", len(rows), "rows")
