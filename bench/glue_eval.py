"""Truthful 'is the pasted eye glued?' test (video, not single frames).
TRUTH: the real eye's own texture (lashes, lid crease, corners) is matched frame->frame by normalised cross-correlation (sub-pixel).
PLACER: where a placement method puts the eye centre each frame.  shake = |placer step - true step| per frame (px).
A perfectly glued eye = 0.  Landmarks are cached once (VIDEO mode, like the live app)."""
import sys, os, cv2, numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, '.')
import eyelock_ours as O
from iris_lock import OneEuro
from eye_snapshot import RIGID
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
CORN = [(33, 133), (362, 263)]
def load(fn):
    c = cv2.VideoCapture(fn); F = []
    while True:
        ok, f = c.read()
        if not ok: break
        F.append(f)
    cache = fn + '.lm.npy'
    if os.path.exists(cache): return F, np.load(cache)
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.VIDEO))
    P = []
    for i, f in enumerate(F):
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), int(i * 33.3))
        H, W = f.shape[:2]; P.append(np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32) if r.face_landmarks else np.full((478, 2), np.nan, np.float32))
    P = np.array(P); np.save(cache, P); return F, P
def true_steps(F, P):
    G = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32) for f in F]; out = np.full((len(F), 2, 2), np.nan)
    for t in range(1, len(F)):
        for k, (a, b) in enumerate(CORN):
            if np.isnan(P[t - 1, a, 0]): continue
            c = (P[t - 1, a] + P[t - 1, b]) / 2; L = np.linalg.norm(P[t - 1, a] - P[t - 1, b]); hw, hh, s = int(.75 * L), int(.35 * L), 30
            x, y = int(c[0]), int(c[1])
            if x - hw - s < 0 or y - hh - s < 0 or x + hw + s >= F[0].shape[1] or y + hh + s >= F[0].shape[0]: continue
            tpl = G[t - 1][y - hh:y + hh, x - hw:x + hw]; srch = G[t][y - hh - s:y + hh + s, x - hw - s:x + hw + s]
            R = cv2.matchTemplate(srch, tpl, cv2.TM_CCOEFF_NORMED); _, mx, _, (px, py) = cv2.minMaxLoc(R)
            if mx < .6 or px in (0, R.shape[1] - 1) or py in (0, R.shape[0] - 1): continue
            def sub(l, m, r): d = l - 2 * m + r; return 0 if d == 0 else .5 * (l - r) / d
            dx = px + sub(R[py, px - 1], R[py, px], R[py, px + 1]) - s; dy = py + sub(R[py - 1, px], R[py, px], R[py + 1, px]) - s
            out[t, k] = (dx, dy)
    return out
def placers(P):
    raw = np.stack([(P[:, a] + P[:, b]) / 2 for a, b in CORN], 1).astype(np.float64); res = {"raw corners": raw}
    for cfg in [(3.0, 1.0), (1.5, 0.05), (1.0, 0.3)]:
        e = OneEuro(30.0, *cfg); X = []
        for t in range(len(P)):
            if np.isnan(P[t, 0, 0]): e = OneEuro(30.0, *cfg); X.append(np.full((2, 2), np.nan)); continue
            q = e(P[t, [33, 133, 362, 263]].astype(np.float64)); X.append(np.stack([(q[0] + q[1]) / 2, (q[2] + q[3]) / 2]))
        res[f"euro{cfg}"] = np.array(X)
    for a_ in [0.25, 0.1]:   # whole-face rigid motion + slow pull to corners
        X = [raw[0]]; 
        for t in range(1, len(P)):
            if np.isnan(P[t, 0, 0]) or np.isnan(P[t - 1, 0, 0]) or np.isnan(X[-1][0, 0]): X.append(raw[t]); continue
            M, _ = cv2.estimateAffinePartial2D(P[t - 1, RIGID], P[t, RIGID], method=cv2.LMEDS)
            pred = X[-1] @ M[:, :2].T + M[:, 2]; X.append(pred + a_ * (raw[t] - pred))
        res[f"rigid a={a_}"] = np.array(X)
    return res
def ncc_step(G0, G1, cx, cy, L, box, s=30):
    """sub-pixel shift of the texture in box (relative to centre, in units of L) from G0 to G1"""
    x0, y0, x1, y1 = int(cx + box[0] * L), int(cy + box[1] * L), int(cx + box[2] * L), int(cy + box[3] * L)
    H, W = G0.shape
    if x0 - s < 0 or y0 - s < 0 or x1 + s >= W or y1 + s >= H: return None
    R = cv2.matchTemplate(G1[y0 - s:y1 + s, x0 - s:x1 + s], G0[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED); _, mx, _, (px, py) = cv2.minMaxLoc(R)
    if mx < .5 or px in (0, R.shape[1] - 1) or py in (0, R.shape[0] - 1): return None
    def sub(l, m, r): d = l - 2 * m + r; return 0 if d == 0 else .5 * (l - r) / d
    return np.array([px + sub(R[py, px - 1], R[py, px], R[py, px + 1]) - s, py + sub(R[py - 1, px], R[py, px], R[py + 1, px]) - s])
def ncc_placer(F, P, a_, box):
    G = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32) for f in F]
    raw = np.stack([(P[:, a] + P[:, b]) / 2 for a, b in CORN], 1).astype(np.float64); X = [raw[0].copy()]
    for t in range(1, len(F)):
        if np.isnan(raw[t, 0, 0]) or np.isnan(X[-1][0, 0]): X.append(raw[t].copy()); continue
        nx = X[-1].copy()
        for k, (a, b) in enumerate(CORN):
            L = np.linalg.norm(P[t, a] - P[t, b]); d = ncc_step(G[t - 1], G[t], X[-1][k, 0], X[-1][k, 1], L, box)
            pred = X[-1][k] + d if d is not None else raw[t, k]
            nx[k] = pred + a_ * (raw[t, k] - pred) if np.linalg.norm(raw[t, k] - pred) < .25 * L else raw[t, k]
        X.append(nx)
    return np.array(X)
if __name__ == "__main__":
    for fn in sys.argv[1:]:
        F, P = load(fn); T = true_steps(F, P); fs = np.linalg.norm(np.nanmean(T, 1), axis=1); mv = fs > 3
        print(f"\n{fn}: frames {len(F)}, matched steps {np.isfinite(T[:, 0, 0]).sum()}, head-moving steps {mv.sum()}")
        PL = placers(P)
        for a_ in (0.1, 0.05): PL[f"ncc-upper a={a_}"] = ncc_placer(F, P, a_, (-.6, -.75, .6, -.12))   # brow + upper-lid crease only (truth uses the whole eye)
        for name, X in PL.items():
            d = np.diff(X, axis=0); e = np.linalg.norm(d - T[1:], axis=-1).mean(1); e = e[np.isfinite(e)] if True else e
            E = np.linalg.norm(d - T[1:], axis=-1).mean(1); ok = np.isfinite(E)
            print(f"  {name:16s} shake vs real eye: mean {E[ok].mean():.2f} px  still {E[ok & ~mv[1:]].mean():.2f}  moving {E[ok & mv[1:]].mean():.2f}  p95 {np.percentile(E[ok], 95):.2f}")
