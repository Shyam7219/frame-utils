"""Iris-lock: keep the REAL eye pixels and slide the real iris back to its 'looking at camera' spot on every small jump
(reading saccades). Only pixels that cannot be filled from inside the eye (the warp would pull skin/lid into the eye) are painted.

  calibrate: the person looks at the camera for a few seconds -> per eye, iris position relative to the eye corners (u0, v0)
  process  : per frame, iris now at (u, v) -> slide the iris + nearby sclera (full camera resolution, inside the eyelids only)
             so it lands on (u0, v0); lids, lashes, skin, the light reflection's surroundings stay untouched.
No model, no GPU: MediaPipe iris landmarks + one cv2.remap per eye.
"""
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

EYES = [dict(corners=(33, 133), lid=[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246], top=159, bot=145),
        dict(corners=(362, 263), lid=[362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398], top=386, bot=374)]
IRIS = [(468, [469, 470, 471, 472]), (473, [474, 475, 476, 477])]


class OneEuro:
    """One-Euro filter (Casiez 2012): heavy smoothing while the eye is still (kills tracker flicker), almost none during a fast jump (no lag)."""
    def __init__(self, fps, min_cut=1.0, beta=10.0, d_cut=1.0): self.f, self.mc, self.b, self.dc, self.x, self.dx = fps, min_cut, beta, d_cut, None, 0.

    def _a(self, cut): t = 1 / (2 * np.pi * cut); return 1 / (1 + t * self.f)

    def __call__(self, x):
        if self.x is None: self.x = x.copy(); return x
        dx = (x - self.x) * self.f; self.dx = self.dx + self._a(self.dc) * (dx - self.dx)
        a = self._a(self.mc + self.b * np.abs(self.dx)); self.x = self.x + a * (x - self.x); return self.x


class IrisLock:
    def __init__(self, landmarker_path, max_shift_r=1.3, ema_iris=0.7, ema_corner=0.35, edge="extend", gain=1.6, lids=True, lid_max_r=1.0, lid_gain=2.0, gain_y=None, euro=None, fps=15.0, video=False):
        self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=landmarker_path), num_faces=1,
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE))   # VIDEO = track between frames (faster, steadier) for live use
        self.video, self._ts = video, 0
        self.anchor = None; self.max_shift_r = max_shift_r; self.a_i, self.a_c = ema_iris, ema_corner; self.sm = None; self.status = "init"
        self.lids, self.lid_max_r, self.lid_gain = lids, lid_max_r, lid_gain   # lids: put the eyelids back at their camera-look height (they drop when reading lower lines)
        self.euro = [OneEuro(fps, *euro) for _ in range(2)] if euro else None   # euro=(min_cut Hz, beta): filters iris position vs corners
        self.gain_y = gain if gain_y is None else gain_y   # up-down needs more: the lids hide part of the iris, so a vertical slide shows less
        self.gain = gain; self.edge = edge   # "extend": iris slides right up to the lid line (hidden part continued from the eye itself); "feather": old, frozen near lids

    def landmarks(self, bgr):
        H, W = bgr.shape[:2]
        im = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.video:
            import time as _t; ts = max(int(_t.perf_counter() * 1000), self._ts + 1); self._ts = ts; r = self.lm.detect_for_video(im, ts)
        else: r = self.lm.detect(im)
        if not r.face_landmarks or len(r.face_landmarks[0]) < 478: return None
        return np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32)

    def _eye_geom(self, p):
        out = []
        for e in EYES:
            A, B = p[e["corners"][0]], p[e["corners"][1]]; o = (A + B) / 2; L = np.linalg.norm(B - A); ex = (B - A) / L; ey = np.array([-ex[1], ex[0]])
            # iris that belongs to this eye = the one closest to its centre
            c, ring = min(IRIS, key=lambda q: np.linalg.norm(p[q[0]] - o)); i = p[c]; r = np.linalg.norm(p[ring] - i, axis=1).mean()
            out.append(dict(o=o, L=L, ex=ex, ey=ey, i=i, r=r, uv=np.array([(i - o) @ ex, (i - o) @ ey]) / L,
                            open=np.linalg.norm(p[e["top"]] - p[e["bot"]]) / L, lid=p[e["lid"]],
                            tb=np.array([(p[e["top"]] - o) @ ey, (p[e["bot"]] - o) @ ey]) / L))   # upper / lower lid height vs corner line
        return out

    def calibrate(self, frames):
        uvs, tbs = [], []
        for f in frames:
            p = self.landmarks(f)
            if p is not None: G = self._eye_geom(p); uvs.append([g["uv"] for g in G]); tbs.append([g["tb"] for g in G])
        self.anchor = np.median(np.array(uvs), 0)   # [2 eyes, (u, v)]
        self.lid0 = np.median(np.array(tbs), 0)     # [2 eyes, (upper, lower)] lid heights while looking at the camera
        return len(uvs)

    def _smooth(self, p):
        if self.sm is None: self.sm = p.copy(); return p
        slow = np.zeros(len(p), bool); slow[[33, 133, 362, 263]] = True   # only the 4 eye corners are smoothed hard (they only move with the head)
        a = np.where(slow, self.a_c, self.a_i)[:, None]; self.sm = a * p + (1 - a) * self.sm   # iris + lids: fast (saccades, lid drops)
        return self.sm

    def _lid_follow(self, img, g, k, W, H):
        """Slide the real upper/lower lid (lid line, lashes, crease, skin) back to the camera-look height. Biggest in the middle of the
        lid, zero at the eye corners and ~1.5 iris radii away from the lid, so nothing else moves. Edits img in place; returns g moved."""
        L, r = g["L"], g["r"]; top, bot = g["tb"] * L; du, dl = np.clip((self.lid0[k] * L - g["tb"] * L) * self.lid_gain, -self.lid_max_r * r, self.lid_max_r * r)
        if abs(du) < 0.15 and abs(dl) < 0.15: return g
        x0, y0 = np.floor(g["lid"].min(0) - 3 * r).astype(int); x1, y1 = np.ceil(g["lid"].max(0) + 3 * r).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        def field(P):   # displacement (along the eye's 'down' axis) at points P (N,2) in image coords
            X, Y = (P - g["o"]) @ g["ex"], (P - g["o"]) @ g["ey"]; mid = (top + bot) / 2
            f = np.interp(Y, [top - 1.5 * r, top, mid, bot, bot + 1.0 * r], [0, du, 0, dl, 0])
            hx = 0.5 * (1 + np.cos(np.pi * np.clip(2 * X / L, -1, 1)))
            return (f * hx)[:, None] * g["ey"][None]
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); Dm = field(np.stack([xx.ravel(), yy.ravel()], 1)).reshape(*xx.shape, 2).astype(np.float32)
        roi = img[y0:y1, x0:x1].copy()
        img[y0:y1, x0:x1] = cv2.remap(roi, xx - x0 - Dm[..., 0], yy - y0 - Dm[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        g = dict(g); g["lid"] = g["lid"] + field(g["lid"]); g["i"] = g["i"] + field(g["i"][None])[0]
        g["tb"] = self.lid0[k].copy(); return g

    def process(self, bgr):
        p = self.landmarks(bgr)
        if p is None or self.anchor is None: self.status = "no_face"; return bgr
        p = self._smooth(p); out = bgr.copy(); H, W = bgr.shape[:2]; st = []
        for k, g in enumerate(self._eye_geom(p)):
            if g["open"] < 0.12: st.append("blink"); continue   # closed eye: leave it
            if self.lids: g = self._lid_follow(out, g, k, W, H)
            u0, v0 = self.anchor[k]; t = g["o"] + g["L"] * (u0 * g["ex"] + v0 * g["ey"]); i_est = g["i"]
            if self.euro: uv = self.euro[k](g["uv"]); i_est = g["o"] + g["L"] * (uv[0] * g["ex"] + uv[1] * g["ey"]) + (g["i"] - g["o"] - g["L"] * (g["uv"][0] * g["ex"] + g["uv"][1] * g["ey"]))
            d = t - i_est; d = (d @ g["ex"]) * self.gain * g["ex"] + (d @ g["ey"]) * self.gain_y * g["ey"]
            lim = self.max_shift_r * g["r"]; n = np.linalg.norm(d)
            if n > lim: d *= lim / n; st.append("far")   # big look-away: partial (move-only cannot invent hidden iris)
            else: st.append("lock")
            x0, y0 = np.floor(g["lid"].min(0) - 3 * g["r"]).astype(int); x1, y1 = np.ceil(g["lid"].max(0) + 3 * g["r"]).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            roi = out[y0:y1, x0:x1].copy(); h, w = roi.shape[:2]
            lid = np.zeros((h, w), np.uint8); cv2.fillPoly(lid, [(g["lid"] - [x0, y0]).astype(np.int32)], 1)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); tt = t - [x0, y0]
            r1, r2 = 1.15 * g["r"], 2.6 * g["r"]; q = np.clip((r2 - np.hypot(xx - tt[0], yy - tt[1])) / (r2 - r1), 0, 1)
            wgt = q * q * (3 - 2 * q)   # whole iris slides as one solid disc (w=1), only the white around it stretches
            if self.edge == "feather":
                feather = cv2.GaussianBlur(lid.astype(np.float32), (0, 0), max(1.0, g["r"] * 0.12)) * lid  # 0 at the lid line: lids never move
                wgt *= feather
                mx, my = xx - d[0] * wgt, yy - d[1] * wgt                                                 # backward map: out(x) = in(x - D(x))
                warped = cv2.remap(roi, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                src_in = cv2.remap(lid.astype(np.float32), mx, my, cv2.INTER_NEAREST)
                bad = ((lid > 0) & (src_in < 0.5) & (wgt > 0.02)).astype(np.uint8)                    # pulled from outside the eye -> paint
                if bad.any(): warped = cv2.inpaint(warped, bad, 3, cv2.INPAINT_TELEA)
                m = feather[:, :, None]
            else:
                # the iris is taller than the eye opening (it touches both lids), so it must move all the way to the lid line.
                # Pixels the slide needs from under the lid are made by continuing the eye's own pixels outward (iris stays iris).
                lid_in = cv2.erode(lid, np.ones((3, 3), np.uint8))                                      # skip the lash line itself
                ring = (cv2.dilate(lid, np.ones((3, 3), np.uint8), iterations=int(np.ceil(np.abs(d).max())) + 3) > 0) & (lid_in == 0)
                ext = cv2.inpaint(roi, ring.astype(np.uint8), 3, cv2.INPAINT_TELEA)                        # eye content extended under the lids
                mx, my = xx - d[0] * wgt, yy - d[1] * wgt
                warped = cv2.remap(ext, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                m = cv2.GaussianBlur(lid_in.astype(np.float32), (0, 0), 0.7)[:, :, None]                  # hard edge at the lid line: lids/lashes untouched
            out[y0:y1, x0:x1] = (roi * (1 - m) + warped * m).astype(np.uint8)
        self.status = "+".join(st); return out
