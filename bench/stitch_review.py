"""Side-by-side review video (full face, top) + eye close-up strip (bottom) for input + versions. usage: python bench/stitch_review.py rec_dir v1,hybrid,snapshot"""
import os, sys, json, numpy as np, cv2
D, VERS = sys.argv[1], ["input"] + sys.argv[2].split(","); sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import eyelock_ours as O
from iris_lock import IrisLock
S = json.load(open(f"{D}/segments.json")); caps = {v: cv2.VideoCapture(f"{D}/raw.mp4" if v == "input" else f"{D}/out_{v}.mp4") for v in VERS}
M = IrisLock(O.LANDMARKER); box = None; TW = 480
vw = None
while True:
    fr = {}
    for v, c in caps.items():
        ok, f = c.read()
        if not ok: break
        fr[v] = f
    if len(fr) < len(VERS): break
    p = M.landmarks(fr["input"])
    if p is not None:
        e = p[[33, 133, 362, 263]]; x0, x1 = e[:, 0].min(), e[:, 0].max(); cx, cy = (x0 + x1) / 2, e[:, 1].mean(); hw = (x1 - x0) * .65; hh = hw * .32
        nb = np.array([cx - hw, cy - hh, cx + hw, cy + hh]); box = nb if box is None else .7 * box + .3 * nb
    tops, eyes = [], []
    for v in VERS:
        f = fr[v]; h, w = f.shape[:2]; t = cv2.resize(f, (TW, int(TW * h / w))); cv2.putText(t, v, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2); tops.append(t)
        if box is not None:
            x0, y0, x1, y1 = box.astype(int); e = cv2.resize(f[max(y0, 0):y1, max(x0, 0):x1], (TW, int(TW * .32 / .65 / 2 * 2 * .5) * 2 or 150), interpolation=cv2.INTER_CUBIC)
        else: e = np.zeros((150, TW, 3), np.uint8)
        e = cv2.resize(e, (TW, 150)); cv2.putText(e, v, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2); eyes.append(e)
    im = np.vstack([np.hstack(tops), np.hstack(eyes)])
    if vw is None: vw = cv2.VideoWriter(f"{D}/review.mp4", cv2.VideoWriter_fourcc(*"mp4v"), S["fps"], (im.shape[1], im.shape[0]))
    vw.write(im)
vw.release(); print("saved", f"{D}/review.mp4")
