"""Eye snapshot (exemplar eye replacement, after Wolf et al. CVPR 2010 "An eye for an eye"):
calibration = a few seconds of the person REALLY looking at the camera -> keep those real eye images (iris + lids + lashes).
Every frame: take a saved camera-look eye, warp it onto the current eye position (corners -> similarity transform),
match it to the current lighting (Poisson blend), paste. Iris AND eyelids come from a real camera look, so neither the
side-to-side word jumps nor the up-down line changes (mostly eyelid drop) can show. No model -> fast.
Blinks: the real eye passes through. Library frames are played as a slow loop so the eyes keep their natural micro-motion."""
import numpy as np, cv2
from iris_lock import IrisLock, OneEuro

RIGID = [168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 8, 234, 454, 127, 356, 109, 338, 67, 297]   # nose bridge, forehead, temples: don't move with gaze
# cheap total-gaze estimate for the look-away gate (deg per unit, fit vs the ETH-XGaze judge on the stress test, R2 0.82 / 0.69):
# rows = head pitch, head yaw, iris u, iris v, eye opening (all relative to calibration); cols = (pitch, yaw)
GATE_C = np.array([[0.65, -0.14], [-0.01, 0.39], [11.3, -187.0], [-259.6, -32.9], [11.6, 12.5]])
CW, CH = 160, 96          # canonical eye patch (px)
SPAN_X, SPAN_Y = 1.7, 1.0  # patch covers 1.7 eye-widths x 1.0 eye-width (lids, crease, lashes, some skin)


class EyeSnap:
    def __init__(self, landmarker_path, ema_corner=0.35, blink_ratio=0.5, blink_drop=0.18, blink_soft=0.72, loop_every=2, blend="poisson", feather=0.18, keep_pct=10, anchor="corner", ema_face=0.5,
                 hold=15, xfade=6, fade_in=3, euro=(1.5, 0.05), fps=15.0, mask_w=0.48, mask_h=0.58, lib_n=1, video=False, pick="best", expo=0.35, blur_thr=2.0, away_deg=20.0, away_every=1, away_n=None, away_sec=0.3, gate="cheap", sharpen=0.0, interp=cv2.INTER_LANCZOS4, pose_max=(22.0, 25.0), fade_out=6, fade_back=10, match_blur=True, open_follow=True, tone=True, flow=False, flow_a=0.12, place="lk", vor=0.0, open_min=0.72):
        self.T = IrisLock(landmarker_path, ema_iris=ema_corner, ema_corner=ema_corner, video=video)   # reuse landmarks + geometry + smoothing
        self.lib, self.blink_ratio, self.loop_every, self.blend, self.feather = [], blink_ratio, loop_every, blend, feather
        self.blink_drop, self.blink_soft, self.prev_r = blink_drop, blink_soft, None
        self.hold, self.xfade, self.fade_in = hold, xfade, fade_in; self.vis = 0.   # vis: 0 = real eyes, 1 = snapshot (ramps after blinks)
        self.lib_n, self.pick = lib_n, pick
        self.blur_thr, self.sharpen, self.interp = blur_thr, sharpen, interp
        self.expo, self.prev_rig = expo, None   # motion blur: the camera smears a moving face; a sharp pasted eye on a smeared face looks fake
        self.gate = gate
        if away_n is None: away_n = max(3, int(round(away_sec * fps / away_every)))   # reading at the screen edge crosses 20 deg for <= 0.1 s; a real look-away stays > 2 s
        self.away_deg, self.away_every, self.away_n, self.away_cnt, self.away, self.c0, self._judge = away_deg, away_every, away_n, 0, False, None, None
        self.euro = OneEuro(fps, *euro) if euro else None   # corners: steady when still, no lag on fast head moves
        self.pose_max, self.fade_out, self.fade_back, self.hold_real, self.low_cnt, self.away_now, self.after_blink, self.match_blur, self.open_follow, self.tone = pose_max, fade_out, fade_back, 0, 0, False, True, match_blur, open_follow, tone
        self.use_flow, self.flow_a, self.prev_gray, self.trk, self.place, self.prev_P = flow, flow_a, None, [None, None], place, None
        self.open_min = open_min; self.vor, self.pose_d, self.pose_f = vor, np.zeros(2), OneEuro(fps, 2.0, 0.3)
        yy_, xx_ = np.mgrid[0:CH, 0:CW].astype(np.float32); self.gx, self.gy = xx_, yy_
        self.n = 0; self.status = "init"; self.reason = ""; self.dbg = None; self.keep_pct = keep_pct; self.anchor, self.ema_face, self.Mf = anchor, ema_face, None
        yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)   # soft ellipse mask in canonical space: whole eye + lids, fades into skin
        e = ((xx - CW / 2) / (CW * mask_w)) ** 2 + ((yy - CH / 2) / (CH * mask_h)) ** 2
        self.mask = np.clip((1 - e) / feather, 0, 1).astype(np.float32)

    def _flow(self, bgr, G):
        """Glue the patch to the SKIN: move last frame's eye position by the skin's optical flow (sub-pixel, no lag, no tracker jitter);
        the face tracker only pulls it back slowly (alpha) so it never drifts."""
        if self.place == "rigid":   # whole-face motion from ~30 stable points (noise averages out), corners only pull slowly
            P = self._raw_now; out = []
            M = None
            if self.prev_P is not None:
                M, _ = cv2.estimateAffinePartial2D(self.prev_P[RIGID].astype(np.float32), P[RIGID].astype(np.float32), method=cv2.LMEDS)
            for k, g in enumerate(G):
                t = self.trk[k]
                if M is not None and t is not None:
                    pred = M[:, :2] @ t["o"] + M[:, 2]; dv = g["o"] - pred
                    if np.linalg.norm(dv) < .25 * t["L"]:
                        sc = np.sqrt(abs(np.linalg.det(M[:, :2]))); exr = M[:, :2] @ t["ex"]; exr = exr / np.linalg.norm(exr)
                        o = pred + self.flow_a * dv; Ls = t["L"] * sc; Ls = Ls + self.flow_a * (g["L"] - Ls)
                        ex = exr + self.flow_a * (g["ex"] - exr); ex = ex / np.linalg.norm(ex)
                        g = dict(g, o=o, L=Ls, ex=ex, ey=np.array([-ex[1], ex[0]]))
                ex_ = np.asarray(g["ex"], np.float64); self.trk[k] = dict(o=np.asarray(g["o"], np.float64), L=float(g["L"]), ex=ex_, ey=np.array([-ex_[1], ex_[0]])); out.append(g)
            self.prev_P = P.copy(); return out
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); H, W = gray.shape; out = []
        for k, g in enumerate(G):
            t = self.trk[k] if self.prev_gray is not None and self.trk[k] is not None else None
            if t is not None:
                L = t["L"]; cx, cy = t["o"]; hx, hy = 1.4 * L, 1.0 * L
                x0, y0, x1, y1 = int(max(cx - hx, 0)), int(max(cy - hy, 0)), int(min(cx + hx, W)), int(min(cy + hy, H))
                ys, xs = np.mgrid[y0 + 4:y1 - 4:max((y1 - y0) // 8, 2), x0 + 4:x1 - 4:max((x1 - x0) // 10, 2)]
                pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
                d = pts - t["o"]; ins = (d @ t["ex"] / (.62 * L)) ** 2 + (d @ t["ey"] / (.38 * L)) ** 2 < 1   # skip the eye itself (it moves on its own)
                pts = np.ascontiguousarray((pts[~ins] - [x0, y0]).astype(np.float32))
                fl = None
                if len(pts) >= 8:
                    nx, ok, err = cv2.calcOpticalFlowPyrLK(np.ascontiguousarray(self.prev_gray[y0:y1, x0:x1]), np.ascontiguousarray(gray[y0:y1, x0:x1]), pts[:, None].copy(), None, winSize=(21, 21), maxLevel=2)
                    ok = ok.ravel() == 1
                    if ok.sum() >= 8: fl = np.median((nx[:, 0] - pts)[ok], 0)
                if fl is not None:
                    pred = t["o"] + fl; dv = g["o"] - pred
                    if np.linalg.norm(dv) < .2 * L:
                        o = pred + self.flow_a * dv
                        Ls = L + self.flow_a * (g["L"] - L); ex = t["ex"] + self.flow_a * (g["ex"] - t["ex"]); ex = ex / np.linalg.norm(ex)
                        g = dict(g, o=o, L=Ls, ex=ex, ey=np.array([-ex[1], ex[0]]))
            ex_ = np.asarray(g["ex"], np.float64); self.trk[k] = dict(o=np.asarray(g["o"], np.float64), L=float(g["L"]), ex=ex_, ey=np.array([-ex_[1], ex_[0]])); out.append(g)
        self.prev_gray = gray; return out

    def _A(self, g):   # canonical patch -> image (similarity from the corner line)
        sx = SPAN_X * g["L"] / CW; ex, ey = g["ex"] * sx, g["ey"] * sx
        o = g["o"] - ex * CW / 2 - ey * CH / 2
        return np.array([[ex[0], ey[0], o[0]], [ex[1], ey[1], o[1]]], np.float32)

    def calibrate(self, frames):
        self.lib = []; opens = []; rig, eg = [], []
        for f in frames:
            p = self.T.landmarks(f)
            if p is None: continue
            G = self.T._eye_geom(p); opens.append([g["open"] for g in G]); rig.append(p[RIGID]); eg.append([[*g["o"], *g["ex"], g["L"]] for g in G])
            self.lib.append([cv2.warpAffine(f, cv2.invertAffineTransform(self._A(g)), (CW, CH), flags=self.interp) for g in G] + [[g["open"] for g in G], np.array([g["uv"] for g in G])])
        if self.away_deg:
            if self.gate == "cheap": J = [self._gfeat(f) for f in frames]; J = [j for j in J if j is not None]
            else: J = [self.judge(f) for f in frames[::2]]; J = [j for j in J if j is not None]
            self.c0 = np.median(np.array(J), 0) if J else None
        self.open0 = np.median(np.array(opens), 0); self.rig0 = np.median(np.array(rig), 0).astype(np.float32); self.eye0 = np.median(np.array(eg), 0)
        # keep only the best camera looks: widest open (no squint / half blink) and sharpest (no motion blur)
        def sharp(im): return cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
        med = np.median([min(l[2]) for l in self.lib])
        if self.pick == "best":   # 1) iris centred on the camera look (median of calibration)  2) normal-wide opening (70th pct)  3) sharp
            uv0 = np.median(np.array([l[3] for l in self.lib]), 0); o70 = np.percentile([min(l[2]) for l in self.lib], 70)
            cen = np.array([-np.abs(l[3] - uv0).sum() for l in self.lib]); opn = np.array([-abs(min(l[2]) - o70) if min(l[2]) > 0.85 * med else -9 for l in self.lib])
            shp = np.array([sharp(l[0]) + sharp(l[1]) for l in self.lib])
            rk = lambda x: x.argsort().argsort()
            sc = np.c_[2 * rk(cen), rk(opn), rk(shp)]
        elif self.pick == "normal":   # openness closest to the person's NORMAL camera look (widest looks like a stare) + sharpest; drop half-blinks
            sc = np.array([[-abs(min(l[2]) - med) if min(l[2]) > 0.85 * med else -9, sharp(l[0]) + sharp(l[1])] for l in self.lib])
        else: sc = np.array([[min(l[2]), sharp(l[0]) + sharp(l[1])] for l in self.lib])
        rank = sc.argsort(0).argsort(0).sum(1); keep = rank >= np.percentile(rank, 100 - self.keep_pct)
        if self.lib_n: keep = rank >= np.sort(rank)[-self.lib_n]   # just the N best camera looks (1 = one frozen look, no cross-fade ghosting)
        self.lib = [l for l, k in zip(self.lib, keep) if k]   # open0 stays = median over ALL calibration frames (normal openness, not the widest kept look)
        return len(self.lib)

    def judge(self, bgr, p=None):   # total gaze (head + eyes), degrees (pitch, yaw), ETH-XGaze judge
        if self._judge is None:
            import sys; a = sys.argv; sys.argv = a[:1]
            import webcam_bench as WB; sys.argv = a; self._judge = WB.judge3
        import eyelock_ours as O
        p = self.T.landmarks(bgr) if p is None else p
        if p is None: return None
        H, W = bgr.shape[:2]; K = np.array([[0.85 * W, 0, W / 2], [0, 0.85 * W, H / 2], [0, 0, 1.]])
        ok, rv, tv = cv2.solvePnP(O.ANCHORS, p[O.MP68][O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        return np.degrees(self._judge(bgr[:, :, ::-1].copy(), rv, tv, K)) if ok else None

    def _gfeat(self, bgr, p=None):   # head pitch/yaw (PnP) + iris u/v + eye opening: free, from the landmarks we already have
        import eyelock_ours as O
        p = self.T.landmarks(bgr) if p is None else p
        if p is None: return None
        H, W = bgr.shape[:2]; K = np.array([[0.85 * W, 0, W / 2], [0, 0.85 * W, H / 2], [0, 0, 1.]])
        ok, rv, tv = cv2.solvePnP(O.ANCHORS, p[O.MP68][O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        R, _ = cv2.Rodrigues(rv); G = self.T._eye_geom(p)
        return np.array([np.degrees(np.arcsin(np.clip(R[1, 2], -1, 1))), np.degrees(np.arctan2(R[0, 2], R[2, 2])), *np.mean([g["uv"] for g in G], 0), np.mean([g["open"] for g in G])])

    def process(self, bgr):
        p = self.T.landmarks(bgr)
        if p is None or not self.lib: self.status = "no_face"; self.prev_gray = None; self.prev_P = None; return bgr
        raw = p; out = bgr.copy(); H, W = bgr.shape[:2]; st = []
        if self.euro is not None: p = p.copy(); ci = [33, 133, 362, 263]; p[ci] = self.euro(p[ci].astype(np.float64)).astype(np.float32)
        else: p = self.T._smooth(p)
        # blink: decided on RAW landmarks, both eyes together (a half-pasted blink = one eye open, one closed = very visible)
        Graw = self.T._eye_geom(raw)
        self._raw_now = raw; Gpl = self._flow(bgr, self.T._eye_geom(raw)) if self.use_flow else None
        # reading lower lines lowers the lids slowly to ~0.8 (must stay snapped); a real blink closes fast (0.3-0.7 per frame)
        r = min(Graw[k]["open"] / self.open0[k] for k in range(2)); pr = self.prev_r if self.prev_r is not None else r; self.prev_r = r
        closed = r < self.blink_ratio or (r < self.blink_soft and pr - r > self.blink_drop)
        self.low_cnt = self.low_cnt + 1 if r < self.blink_ratio else 0
        if self.low_cnt > 8: self.hold_real = max(self.hold_real, 12); self.reason = "lids"   # lids low > 0.27 s = looking down / squinting, not a blink -> real eyes, no popping
        if closed and self.low_cnt <= 8: self.vis = 0.; self.after_blink = True; self.status = "blink"; return bgr
        if closed: self.hold_real = max(self.hold_real, 12); self.reason = "lids"
        # looking far away (desk, other window, person in the room): show the REAL eyes, a forced camera stare looks robotic
        if self.away_deg and self.c0 is not None and self.n % self.away_every == 0:
            j = self._gfeat(bgr, raw) if self.gate == "cheap" else self.judge(bgr, raw)
            if j is not None:
                d = float(np.hypot(*((j - self.c0) @ GATE_C))) if self.gate == "cheap" else float(np.hypot(*(j - self.c0)))
                if not self.away: self.away_cnt = self.away_cnt + 1 if d > self.away_deg else 0; self.away = self.away_cnt >= self.away_n
                elif d < self.away_deg - 5: self.away, self.away_cnt = False, 0
                # a 2-D snapshot only looks real near the head angle it was taken at: tilted head -> real eyes
                dp, dy = abs(j[0] - self.c0[0]), abs(j[1] - self.c0[1])
                self.pose_d = self.pose_f(np.array([j[0] - self.c0[0], j[1] - self.c0[1]], np.float64))
                self.dbg = (round(float(j[0] - self.c0[0]), 1), round(float(j[1] - self.c0[1]), 1), round(r, 2), round(d, 1))
                if dp > self.pose_max[0] or dy > self.pose_max[1]: self.hold_real = max(self.hold_real, 12); self.reason = "pose"
        if self.hold_real > 0: self.hold_real -= 1; self.away_now = True
        else: self.away_now = False
        if self.away or self.away_now:
            self.vis = max(0., self.vis - 1. / self.fade_out); self.n += 1
            self.after_blink = False
            if self.vis <= 0: self.status = "away_" + (self.reason if self.away_now else "gaze"); return bgr
        else: self.vis = min(1., self.vis + 1. / max(self.fade_in if self.after_blink else self.fade_back, 1))
        rig = raw[RIGID]; v = (rig - self.prev_rig).mean(0) if self.prev_rig is not None else np.zeros(2); self.prev_rig = rig.copy()
        blur_len = float(np.linalg.norm(v)) * self.expo
        if self.anchor == "face":   # eye position from the rigid face (calibration eye carried by the head motion), not from the eye corners
            Mf, _ = cv2.estimateAffinePartial2D(self.rig0, raw[RIGID].astype(np.float32), method=cv2.LMEDS)
            if Mf is not None: self.Mf = Mf if self.Mf is None else self.ema_face * Mf + (1 - self.ema_face) * self.Mf
        # library: hold one camera look ~1 s, then cross-fade to the next (no frame-to-frame pops)
        if self.hold and len(self.lib) > 1:
            a_i = (self.n // self.hold) % len(self.lib); b_i = (a_i + 1) % len(self.lib); t = max(0., (self.n % self.hold) - (self.hold - self.xfade)) / max(self.xfade, 1)
            entry = [cv2.addWeighted(self.lib[a_i][k], 1 - t, self.lib[b_i][k], t, 0) if t > 0 else self.lib[a_i][k] for k in range(2)]
        else: entry = self.lib[(self.n // self.loop_every) % len(self.lib)]
        self.n += 1
        for k, g in enumerate(Gpl if Gpl is not None else self.T._eye_geom(p)):
            if self.anchor == "face" and self.Mf is not None:
                e0 = self.eye0[k]; R = self.Mf[:, :2]; sc = np.sqrt(abs(np.linalg.det(R))); ex = R @ e0[2:4]; ex = ex / np.linalg.norm(ex)
                g = dict(g, o=R @ e0[:2] + self.Mf[:, 2], ex=ex, ey=np.array([-ex[1], ex[0]]), L=e0[4] * sc)
            A = self._A(g); patch = entry[k]
            if self.vor and len(entry) > 3:
                dp_, dy_ = np.clip(self.pose_d, -20, 20); ppl = CW / SPAN_X   # canonical px per eye width
                su, sv = self.vor * 0.4 * np.sin(np.radians(dy_)) * ppl, self.vor * 0.4 * np.sin(np.radians(dp_)) * ppl * 0.7
                if abs(su) + abs(sv) > 0.3:
                    ix, iy = CW / 2 + entry[3][k][0] * ppl, CH / 2 + entry[3][k][1] * ppl; sg = 0.3 * ppl
                    wgt = np.exp(-((self.gx - ix) ** 2 + (self.gy - iy) ** 2) / (2 * sg * sg)).astype(np.float32)
                    patch = cv2.remap(patch, self.gx - su * wgt, self.gy - sv * wgt, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if self.open_follow:   # calibration eyes are wider than normal reading eyes -> follow the live lid opening (no 'big eyes')
                rk = float(np.clip(Graw[k]["open"] / max(entry[2][k] if len(entry) > 2 else self.open0[k], 1e-6), self.open_min, 1.0))
                S = np.array([[1, 0, 0], [0, rk, (1 - rk) * CH / 2], [0, 0, 1]], np.float32); A = (A @ S).astype(np.float32)
            box = cv2.transform(np.array([[[0, 0], [CW, 0], [0, CH], [CW, CH]]], np.float32), A)[0]
            x0, y0 = np.floor(box.min(0)).astype(int) - 2; x1, y1 = np.ceil(box.max(0)).astype(int) + 2
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            A2 = A.copy(); A2[:, 2] -= [x0, y0]; w, h = x1 - x0, y1 - y0
            if self.sharpen: patch = cv2.addWeighted(patch, 1 + self.sharpen, cv2.GaussianBlur(patch, (0, 0), 1.2), -self.sharpen, 0)
            warped = cv2.warpAffine(patch, A2, (w, h), flags=self.interp, borderMode=cv2.BORDER_REPLICATE)
            if blur_len > self.blur_thr:   # same smear direction + length as the head motion in this frame
                n_ = int(np.ceil(blur_len)) | 1; ker = np.zeros((n_, n_), np.float32); c_ = n_ // 2; u = v / (np.linalg.norm(v) + 1e-6)
                for t in np.linspace(-blur_len / 2, blur_len / 2, 2 * n_): ker[min(max(int(round(c_ + t * u[1])), 0), n_ - 1), min(max(int(round(c_ + t * u[0])), 0), n_ - 1)] = 1
                warped = cv2.filter2D(warped, -1, ker / ker.sum())
            if self.tone:   # match brightness + contrast of the live eye (calibration light differs: glassy whites, black pupils)
                mk = cv2.warpAffine(self.mask, A2, (w, h), flags=cv2.INTER_LINEAR) > 0.5
                if mk.sum() > 30:
                    wf = warped.astype(np.float32); rf = out[y0:y1, x0:x1].astype(np.float32)
                    mw, sw = wf[mk].mean(0), wf[mk].std(0) + 1e-3; mr, sr = rf[mk].mean(0), rf[mk].std(0)
                    gain = np.clip(sr / sw, 0.5, 1.1); wf = (wf - mw) * gain + mr
                    warped = np.clip(wf, 0, 255).astype(np.uint8)
            if self.match_blur:   # camera focus / noise differs frame to frame; a crisper eye than the face = 'sticker' look
                def lv(im): return cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
                tgt = lv(out[y0:y1, x0:x1])
                for sg in (0.6, 1.0, 1.5, 2.2):
                    if lv(warped) <= tgt * 1.05: break
                    warped = cv2.GaussianBlur(warped, (0, 0), sg) if sg == 0.6 else cv2.GaussianBlur(warped, (0, 0), 0.75)
            m = cv2.warpAffine(self.mask, A2, (w, h), flags=cv2.INTER_LINEAR) * self.vis
            roi = out[y0:y1, x0:x1]
            if self.blend == "poisson":
                mm = (m > 0.05).astype(np.uint8) * 255
                if mm[1:-1, 1:-1].any():
                    mm[0, :] = mm[-1, :] = 0; mm[:, 0] = mm[:, -1] = 0; ys, xs = np.nonzero(mm)
                    c = (int((xs.min() + xs.max() + 1) // 2), int((ys.min() + ys.max() + 1) // 2))   # seamlessClone centres the mask bbox here -> no shift
                    try: cl = cv2.seamlessClone(warped, roi.copy(), mm, c, cv2.NORMAL_CLONE)
                    except cv2.error: cl = warped
                    a = m[..., None]; roi[:] = (cl * a + roi * (1 - a)).astype(np.uint8)
            else:   # colour transfer + feathered paste
                a = m[..., None]; sel = m > 0.5
                if sel.sum() > 20:
                    w_ = warped.astype(np.float32); r_ = roi.astype(np.float32); ring = (m > 0.02) & (m < 0.5)
                    if ring.sum() > 20: w_ = (w_ - w_[ring].mean(0)) + r_[ring].mean(0)
                    roi[:] = np.clip(w_ * a + r_ * (1 - a), 0, 255).astype(np.uint8)
            st.append("snap")
        self.status = "+".join(st); return out
