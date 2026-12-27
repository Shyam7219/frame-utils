"""Video test: is the pasted eye glued to the skin? (image-based, independent of the face tracker)
Per consecutive frame pair:  skin shift = phase-correlation on the forehead/brow-bridge box of the INPUT video,
eye shift = phase-correlation on each eye box of the OUTPUT video.  slip = eye shift - skin shift.
Pasted eye glued to the face -> slip ~ 0.  Real input eyes -> slip = natural eye movement (reference)."""
import sys, cv2, numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, '.')
import eyelock_ours as O
from eye_snapshot import EyeSnap
def pc(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if a.shape[0] < 8 or a.shape[1] < 8: return np.zeros(2)
    return np.array(cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))[0])
def boxes(p):
    L = np.linalg.norm(p[33] - p[263]); res = []
    for a, b in ((33, 133), (362, 263)):
        c = (p[a] + p[b]) / 2; w = np.linalg.norm(p[a] - p[b]) * .75; res.append((int(c[0] - w), int(c[1] - w * .55), int(c[0] + w), int(c[1] + w * .55)))
    c = p[[107, 336]].mean(0); sk = (int(c[0] - .45 * L), int(c[1] - .35 * L), int(c[0] + .45 * L), int(c[1] + .05 * L))   # brows + forehead
    return res, sk
def crop(f, b): return f[max(b[1], 0):b[3], max(b[0], 0):b[2]]
def main(fn, kw, cal=60, tag=""):
    c = cv2.VideoCapture(fn); F = []
    while True:
        ok, f = c.read()
        if not ok: break
        F.append(f)
    s = EyeSnap(O.LANDMARKER, fps=30.0, video=True, **kw); s.calibrate(F[:cal])
    outs, st, P = [], [], []
    for f in F: o = s.process(f); outs.append(o); st.append(s.status.startswith("snap") and s.vis > .99); P.append(s.T.landmarks(f) if False else None)
    # landmarks for boxes (separate IMAGE tracker, only to place boxes)
    T = EyeSnap(O.LANDMARKER).T
    sl_out, sl_in, mv = [], [], []
    for t in range(1, len(F)):
        if not (st[t] and st[t - 1]): continue
        p = T.landmarks(F[t - 1])
        if p is None: continue
        eb, sk = boxes(p); skin = pc(crop(F[t - 1], sk), crop(F[t], sk)); mv.append(np.linalg.norm(skin))
        sl_out.append(np.mean([np.linalg.norm(pc(crop(outs[t - 1], b), crop(outs[t], b)) - skin) for b in eb]))
        sl_in.append(np.mean([np.linalg.norm(pc(crop(F[t - 1], b), crop(F[t], b)) - skin) for b in eb]))
    so, si, mv = map(np.array, (sl_out, sl_in, mv)); fast = mv > 2
    print(f"{tag:14s} pasted pairs {len(so)} | eye-vs-skin slip px/frame  OUT mean {so.mean():.2f} p95 {np.percentile(so,95):.2f} moving {so[fast].mean() if fast.any() else 0:.2f}  || real eyes {si.mean():.2f} moving {si[fast].mean() if fast.any() else 0:.2f}  (head-moving pairs {fast.sum()})", flush=True)
    return outs
if __name__ == "__main__":
    main(sys.argv[1], eval(sys.argv[2]) if len(sys.argv) > 2 else {}, tag=sys.argv[3] if len(sys.argv) > 3 else "")
