#!/usr/bin/env python3
"""EyeLock-Ours: our OWN two-eye redirection model (fine-tuned from public ST-ED), cross-platform (Mac + Windows).

MediaPipe Face Landmarker -> head pose (PnP, sfm face model) -> FAZE two-eye patch (256x64, focal 1300, d 600)
-> our ONNX model redraws the eyes looking at the camera -> colour/sharpness match -> blend inside the eyelids.
No Locked Gaze files. Runs with onnxruntime + mediapipe.
"""
import os, sys, math, time
import numpy as np, cv2, onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("EYELOCK_OURS_MODEL", os.path.join(HERE, "models_ours", "twoeye.onnx"))
LANDMARKER = os.environ.get("EYELOCK_LANDMARKER", os.path.join(HERE, "benchdata", "face_landmarker.task"))
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
        168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
LIDS = [[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
        [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]]
ANCHORS = np.array([[0.058, -7.607, -15.698], [-0.104, 8.648, -22.131], [-0.245, 23.375, -31.460], [-0.377, 35.094, -36.403],
    [-12.362, 46.712, -14.983], [-7.142, 49.088, -18.295], [-0.204, 50.279, -19.509], [6.810, 49.120, -18.351], [12.066, 46.734, -15.024],
    [-46.256, -1.648, 2.872], [-19.015, 1.530, -3.102], [19.168, 1.497, -2.837], [46.102, -1.379, 3.066]])
POSE_IDX = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45]
CFG = dict(strength=1.0, eye_ema=.85, fade_rate=.15, max_head=28.0, min_open=.14, feather=2.0, dilate=7, sharpen=1.5)  # tuned 6 Dec vs LG: mean 0.899 (rec1 1.032, rec3 0.776, recwin 0.889)
# Opt-in "finish" path (EYELOCK_FINISH=1; default off = shipped behaviour above, untouched). Own re-implementation of the
# public pipeline ideas of commercial eye-contact apps (Locked Gaze / Maxine): smoothed landmarks, smooth rate-limited gating,
# relative-EAR blink pass-through, and compositing only the gaze CHANGE inside a feathered eyelid mask. See finish_B.md.
FINISH = os.environ.get("EYELOCK_FINISH", "0") == "1"
FIN = dict(euro_min=None, euro_beta=6.0,         # landmark One-Euro (cutoff Hz = euro_min + euro_beta * head speed in IOD/s). OFF by default
           jump=0.5, jump_size=0.2,               #   (None = pass-through): offline it did not reduce shake (MediaPipe VIDEO mode is already
                                                  #   smoothed); try euro_min=1.0. Filter resets on a jump > 0.5 IOD or a >= 20 % size change.
           head_pitch=(25., 30.), head_yaw=(25., 30.), gaze=(25., 35.),   # smoothstep fade ranges (deg); our head pitch rests at ~10-13 deg
           rate_up=.1, rate_down=.2,              # max change of the correction weight per frame
           blink_ratio=.65, blink_abs=.15, blink_back=.25,                 # blink: EAR < 0.65 x running mean (or < 0.15); return speed
           delta="input",                         # "input": decoded(target) - camera patch (LG-style) | "recon": decoded(target) - decoded(own gaze)
           color=True, chroma=.2, iris_sat=.7, sclera_sat=.35, sharpen="auto", ema=.85, ema_motion=0., dilate_iter=2, feather=3.4, chg_thr=6.)


def _s5(a, lo, hi):   # quintic smoothstep of |a| between lo and hi (0 below, 1 above)
    t = float(np.clip((abs(a) - lo) / (hi - lo), 0, 1)); return t * t * t * (10 + t * (-15 + 6 * t))


def _ear(p, i):   # eye aspect ratio from MediaPipe points: (|p2-p6| + |p3-p5|) / (2 |p1-p4|)
    a, b, c, d, e, f = (p[k] for k in i)
    return (np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * max(np.linalg.norm(a - d), 1e-3))


EAR_IDX = [(33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)]
RIGID_MP = [1, 4, 6, 10, 151, 9, 168, 234, 454, 93, 323, 127, 356]   # nose, forehead, temples: move with the head, not the eyes
CROSS5 = np.array([[0, 0, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0]], np.uint8)


class FaceEuro:
    """One-Euro low-pass on all landmarks with ONE shared cutoff driven by head speed (keeps the face shape rigid)."""
    def __init__(self): self.x = None

    def __call__(self, p, dt):
        if FIN["euro_min"] is None: return p.copy()
        iod = max(float(np.linalg.norm(p[33] - p[263])), 1.)
        if self.x is not None:
            jump = np.linalg.norm(p[RIGID_MP].mean(0) - self.x[RIGID_MP].mean(0)) / iod
            size = abs(iod / max(float(np.linalg.norm(self.x[33] - self.x[263])), 1.) - 1)
            if jump > FIN["jump"] or size >= FIN["jump_size"]: self.x = None
        if self.x is None:
            self.x, self.speed = p.copy(), 0.; return self.x.copy()
        v = float(np.linalg.norm(p[RIGID_MP] - self.x[RIGID_MP], axis=1).mean()) / iod / dt   # IOD per second
        ad = 1 / (1 + 1 / (2 * math.pi * 1.0 * dt)); self.speed += ad * (v - self.speed)
        cut = FIN["euro_min"] + FIN["euro_beta"] * self.speed; a = 1 / (1 + 1 / (2 * math.pi * cut * dt))
        self.x = self.x + a * (p - self.x); return self.x.copy()


def _uneq_lut(y):
    """Inverse of cv2.equalizeHist for this patch's luma: maps equalised values back to camera values."""
    h = np.bincount(y.ravel(), minlength=256); cdf = np.cumsum(h); lv = np.nonzero(h)[0]
    lut = np.rint((cdf - cdf[lv[0]]) * 255. / max(cdf[-1] - cdf[lv[0]], 1)).clip(0, 255)
    xp, idx = np.unique(lut[lv], return_index=True); fp = lv[idx].astype(np.float32)
    return (lambda e: np.interp(e, xp, fp)) if len(xp) > 1 else (lambda e: np.full_like(e, fp[0]))


def providers():
    av = ort.get_available_providers()
    return [p for p in ("DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in av]


class Pipeline:
    def __init__(self, *_, finish=None, **__):
        self.finish = FINISH if finish is None else bool(finish)
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=LANDMARKER), running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=.4, min_tracking_confidence=.4))
        self.net = ort.InferenceSession(MODEL, providers=[p for p in providers() if p != "CoreMLExecutionProvider"])  # CPU/DML: CoreML EP on macOS14 is flaky
        self.reset()

    def reset(self):
        self.prev, self.status, self.last_ts, self.fade, self.prev_out, self.est = None, "idle", -1, 0., None, np.zeros(2, np.float32)
        if not hasattr(self, "axes"): self.axes = np.ones(2, np.float32)   # which gaze axes to correct: (pitch, yaw); hybrid = (1, 0)
        self.f_euro, self.f_t, self.f_ear, self.f_blink, self.f_bw, self.f_prev, self.f_motion, self.f_raw, self.f_sharp = FaceEuro(), None, None, False, 1., None, 0., None, None

    def process(self, frame):
        try:
            out = self._process(frame); self.status = "corrected"; return out
        except RuntimeError as ex:
            self.status = f"bypass:{ex}"; self.prev_out = None; return frame

    def _process(self, frame):
        if self.finish: return self._process_finish(frame)
        H, W = frame.shape[:2]; ts = int(time.perf_counter() * 1000)
        if ts <= self.last_ts: ts = self.last_ts + 1
        self.last_ts = ts
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.face_landmarks: self.prev = None; raise RuntimeError("no_face")
        p = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]], np.float32); p68 = p[MP68]; self.prev = p68
        f = (W / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])
        ok, rvec, tvec = cv2.solvePnP(ANCHORS, p68[POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: raise RuntimeError("pnp")
        Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
        fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
        R = np.stack([right, down, fwd]); hm = R @ Rh
        head = np.degrees([math.asin(np.clip(hm[1, 2], -1, 1)), math.atan2(hm[0, 2], hm[2, 2])])
        Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ R @ np.linalg.inv(K)
        opens = [np.linalg.norm(p[159] - p[145]) / max(np.linalg.norm(p[33] - p[133]), 1e-3), np.linalg.norm(p[386] - p[374]) / max(np.linalg.norm(p[362] - p[263]), 1e-3)]
        ok_pose = abs(head[0]) < CFG["max_head"] and abs(head[1]) < CFG["max_head"] and min(opens) > CFG["min_open"]
        self.fade = min(1., self.fade + CFG["fade_rate"]) if ok_pose else max(0., self.fade - CFG["fade_rate"])
        if self.fade <= 0: raise RuntimeError("eyes_or_head_out_of_range")
        patch = cv2.warpPerspective(rgb, Wn, (256, 64), flags=cv2.INTER_LINEAR)
        y = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
        x = (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        target = ((1 - CFG["strength"] * self.fade * self.axes) * self.est).astype(np.float32)[None]   # (0,0) = looking at the camera
        out, est = self.net.run(None, {"image": x, "target": target}); self.est = est[0]
        out = ((out[0].transpose(1, 2, 0) + 1) * 127.5).astype(np.float32)
        # eyelid mask in patch space
        mask = np.zeros((64, 256), np.uint8)
        for lid in LIDS:
            q = cv2.perspectiveTransform(p[lid][None].astype(np.float64), Wn)[0]; cv2.fillPoly(mask, [np.rint(q).astype(np.int32)], 255)
        core = mask > 0
        if core.sum() < 30: raise RuntimeError("eyes_too_small")
        # colour match per eye (model works in equalised colours) + keep camera sharpness
        pf = patch.astype(np.float32)
        for half in (np.s_[:, :128], np.s_[:, 128:]):
            sel = core[half]
            if sel.sum() < 10: continue
            o, s_ = out[half], pf[half]
            o[...] = (o - o[sel].mean(0)) / (o[sel].std(0) + 1e-6) * (s_[sel].std(0) + 1e-6) + s_[sel].mean(0)
        out = out + CFG["sharpen"] * (out - cv2.GaussianBlur(out, (0, 0), 1.0))
        if self.prev_out is not None: out = (1 - CFG["eye_ema"]) * out + CFG["eye_ema"] * self.prev_out
        self.prev_out = out.copy()
        k = CFG["dilate"]; a = cv2.dilate(mask, np.ones((k, k), np.uint8)).astype(np.float32) / 255
        a = cv2.GaussianBlur(a, (0, 0), CFG["feather"]) * self.fade
        Winv = np.linalg.inv(Wn)
        back = cv2.warpPerspective(np.clip(out, 0, 255), Winv, (W, H), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpPerspective(a, Winv, (W, H), flags=cv2.INTER_LINEAR)[..., None]
        res_rgb = rgb.astype(np.float32) * (1 - alpha) + back * alpha
        return res_rgb[:, :, ::-1].astype(np.uint8)

    # ------------------------------------------------------------ opt-in finish path (EYELOCK_FINISH=1)
    def _process_finish(self, frame):
        try:
            return self._finish(frame)
        except RuntimeError:
            self.f_prev = None; raise

    def _finish(self, frame):
        H, W = frame.shape[:2]; now = time.perf_counter(); ts = int(now * 1000)
        if ts <= self.last_ts: ts = self.last_ts + 1
        self.last_ts = ts
        dt = 1 / 30 if self.f_t is None else float(np.clip(now - self.f_t, 1 / 120, .25)); self.f_t = now
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.face_landmarks: self.prev = None; self.f_euro = FaceEuro(); raise RuntimeError("no_face")
        raw = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]], np.float32)
        # 1) steady landmarks (One-Euro, shared cutoff, reset on jumps) -> steady normalisation -> steady eyes
        p = self.f_euro(raw, dt); p68 = p[MP68]; self.prev = p68
        iod = max(float(np.linalg.norm(raw[33] - raw[263])), 1.)
        v = 0. if self.f_raw is None else float(np.linalg.norm(raw[RIGID_MP] - self.f_raw[RIGID_MP], axis=1).mean()) / iod / dt
        self.f_raw = raw; self.f_motion = max(float(np.clip((v - .6) / 1.0, 0, 1)), self.f_motion * (.82 ** (dt * 30)))
        # 2) identical normalisation to training (FAZE: f 1300, d 600, 256x64), SQPnP + LM refine
        f = (W / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])
        img = p68[POSE_IDX].astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(ANCHORS, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: raise RuntimeError("pnp")
        rvec, tvec = cv2.solvePnPRefineLM(ANCHORS, img, K, None, rvec, tvec, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-8))
        Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
        if d < 1e-5 or g_o[2] <= 0: raise RuntimeError("pnp")
        fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
        R = np.stack([right, down, fwd]); hm = R @ Rh
        head = np.degrees([math.asin(np.clip(hm[1, 2], -1, 1)), math.atan2(hm[0, 2], hm[2, 2])])
        Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ R @ np.linalg.inv(K)
        # 3) blink pass-through: relative EAR on the RAW landmarks (no filter lag)
        ear = min(_ear(raw, EAR_IDX[0]), _ear(raw, EAR_IDX[1]))
        if self.f_ear is None: self.f_ear = ear
        self.f_blink = ear < FIN["blink_ratio"] * self.f_ear or ear < FIN["blink_abs"]
        if not self.f_blink: self.f_ear += .03 * (ear - self.f_ear)
        self.f_bw = 0. if self.f_blink else min(1., self.f_bw + FIN["blink_back"])
        # 4) smooth gating (quintic smoothstep on head + observed gaze), rate-limited per frame
        gz = np.degrees(self.est)
        want = (1 - _s5(head[0], *FIN["head_pitch"])) * (1 - _s5(head[1], *FIN["head_yaw"])) * (1 - _s5(gz[0], *FIN["gaze"])) * (1 - _s5(gz[1], *FIN["gaze"]))
        self.fade = float(self.fade + np.clip(want - self.fade, -FIN["rate_down"], FIN["rate_up"]))
        if self.fade <= 0: raise RuntimeError("eyes_or_head_out_of_range")
        # 5) model: redraw at the target gaze; "recon" also redraws at the eye's own gaze so only the gaze CHANGE is kept
        patch = cv2.warpPerspective(rgb, Wn, (256, 64), flags=cv2.INTER_LINEAR)
        y = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb); yl = y[:, :, 0].copy(); y[:, :, 0] = cv2.equalizeHist(yl)
        x = (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        w = CFG["strength"] * self.fade * self.f_bw
        target = ((1 - w * self.axes) * self.est).astype(np.float32)[None]
        out, est = self.net.run(None, {"image": x, "target": target}); self.est = est[0]
        uneq = _uneq_lut(yl)
        def cam(o):   # model colours (equalised luma, [-1,1]) -> this camera's colours; Cr/Cb untouched
            o = (o[0].transpose(1, 2, 0) + 1) * 127.5; yo = o @ np.array([.299, .587, .114], np.float32)
            return o + (uneq(yo) - yo)[..., None].astype(np.float32)
        lid = np.zeros((64, 256), np.uint8)
        for L_ in LIDS:
            q = cv2.perspectiveTransform(p[L_][None].astype(np.float64), Wn)[0]; cv2.fillPoly(lid, [np.rint(q).astype(np.int32)], 255)
        if (lid > 0).sum() < 30: raise RuntimeError("eyes_too_small")
        core = lid > 0; pf = patch.astype(np.float32)
        dec = cam(out); base = cam(self.net.run(None, {"image": x, "target": est.astype(np.float32)})[0]) if FIN["delta"] == "recon" else pf
        if FIN["color"]:   # eye colour of the REAL eye, applied only inside the eye opening (skin keeps camera colours).
            # luma: mean/contrast matched to the real eye. chroma: the real eye's own palette as a function of brightness (its dark
            # pixels = iris colour, its bright pixels = sclera colour) + a small part of the model's own colour detail. A per-channel
            # or mean-colour match fails because the redrawn eye shows different content (more sclera) -> teal / yellow casts.
            wc = cv2.GaussianBlur(cv2.dilate(lid, CROSS5).astype(np.float32) / 255, (0, 0), 1.5)[..., None]
            lw = np.array([.299, .587, .114], np.float32)
            for half in (np.s_[:, :128], np.s_[:, 128:]):
                sel = core[half]
                if sel.sum() < 10: continue
                o = dec[half]; yo = o @ lw; yp = pf[half] @ lw; cp = (pf[half] - yp[..., None])[sel]; ys = yp[sel]
                g_ = (ys.std() + 1e-6) / (yo[sel].std() + 1e-6); b_ = ys.mean() - g_ * yo[sel].mean(); mco = (o - yo[..., None])[sel].mean(0)
                lo_, hi_ = ys <= np.percentile(ys, 30), ys >= np.percentile(ys, 80)
                ylo, yhi, clo, chi = ys[lo_].mean(), ys[hi_].mean(), FIN["iris_sat"] * cp[lo_].mean(0), FIN["sclera_sat"] * cp[hi_].mean(0)   # damped: sclera ~ neutral
                def fix(im):
                    y_ = im @ lw; y2 = g_ * y_ + b_; t_ = np.clip((y2 - ylo) / max(yhi - ylo, 1.), 0, 1)[..., None]
                    return y2[..., None] + clo + t_ * (chi - clo) + FIN["chroma"] * ((im - y_[..., None]) - mco)
                dec[half] = o + (fix(o) - o) * wc[half]
                if FIN["delta"] == "recon": o = base[half]; base[half] = o + (fix(o) - o) * wc[half]
        # sharpness of the REAL eye: closed loop measured on the final frame (see end of this function), smoothed
        amt = FIN["sharpen"] if FIN["sharpen"] != "auto" else (1.0 if self.f_sharp is None else self.f_sharp)
        if amt:
            dec = dec + amt * (dec - cv2.GaussianBlur(dec, (0, 0), 1.0))
            if FIN["delta"] == "recon": base = base + amt * (base - cv2.GaussianBlur(base, (0, 0), 1.0))
        delta = dec - base
        # remove the decoder's leftover tint, measured on the skin ring around each eye
        ring = (cv2.dilate(lid, CROSS5, iterations=4) > 0) & ~(cv2.dilate(lid, CROSS5, iterations=1) > 0)
        for half in (np.s_[:, :128], np.s_[:, 128:]):
            r_ = ring[half]
            if r_.sum() > 30: delta[half] -= delta[half][r_].mean(0)
        # 6) mask = eyelids of the (smoothed) real eye UNION where the model really moved something near them
        near = cv2.dilate(lid, CROSS5, iterations=2) > 0
        chg = (cv2.GaussianBlur(np.abs(delta).mean(2), (0, 0), 1.0) > FIN["chg_thr"]) & near
        mask = np.where(chg, 255, lid).astype(np.uint8)
        mask = cv2.dilate(mask, CROSS5, iterations=FIN["dilate_iter"])
        a = np.clip(cv2.GaussianBlur(mask.astype(np.float32) / 255, (15, 15), FIN["feather"]), 0, 1)
        # 7) temporal steadiness of the change itself, only while the head is still (no trail when moving)
        we = FIN["ema"] * (1 - FIN["ema_motion"] * self.f_motion) ** 2
        if self.f_prev is not None and not self.f_blink and we > .01: delta = (1 - we) * delta + we * self.f_prev
        self.f_prev = None if self.f_blink else delta.copy()   # never carry a closed-eye drawing past the blink
        res_ = delta * (a * self.fade * self.f_bw)[..., None]
        if FIN.get("debug"): self.f_dbg = dict(patch=pf, dec=dec, delta=delta, alpha=a)
        # 8) warp ONLY the change back (inverse of the same homography) and add it to the camera frame, in a small ROI
        inv = np.linalg.inv(Wn)
        c = np.array([[-1, -1, 1], [256, -1, 1], [256, 64, 1], [-1, 64, 1]], np.float64) @ inv.T
        if np.any(np.abs(c[:, 2]) < 1e-8) or len(set(np.sign(c[:, 2]))) > 1: raise RuntimeError("projection")
        xy = c[:, :2] / c[:, 2:]
        x0 = int(np.clip(np.floor(xy[:, 0].min()) - 2, 0, W)); y0 = int(np.clip(np.floor(xy[:, 1].min()) - 2, 0, H))
        x1 = int(np.clip(np.ceil(xy[:, 0].max()) + 3, 0, W)); y1 = int(np.clip(np.ceil(xy[:, 1].max()) + 3, 0, H))
        outf = frame.copy()
        if x1 <= x0 or y1 <= y0: return outf
        loc = inv.copy(); loc[0] -= x0 * inv[2]; loc[1] -= y0 * inv[2]
        wb = cv2.warpPerspective(np.ascontiguousarray(res_[:, :, ::-1], np.float32), loc, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        roi_in = frame[y0:y1, x0:x1]; outf[y0:y1, x0:x1] = np.clip(roi_in.astype(np.float32) + wb + .5, 0, 255).astype(np.uint8)
        if FIN["sharpen"] == "auto" and self.fade > .5 and not self.f_blink:
            em = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for L_ in LIDS: cv2.fillPoly(em, [np.rint(p[L_] - [x0, y0]).astype(np.int32)], 255)
            em = cv2.erode(em, np.ones((3, 3), np.uint8)) > 0
            if em.sum() > 30:
                lv = lambda im: float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[em].var())
                r_ = lv(outf[y0:y1, x0:x1]) / max(lv(roi_in), 1e-3)
                self.f_sharp = float(np.clip((1.0 if self.f_sharp is None else self.f_sharp) - np.clip(.15 * math.log(max(r_, 1e-3)), -.05, .05), -1., 2.5))   # < 0 = soften (blend toward a blurred copy)
        return outf


def main():
    import argparse, platform
    ap = argparse.ArgumentParser(); ap.add_argument("--camera", type=int, default=0); ap.add_argument("--strength", type=float, default=1.0); a = ap.parse_args()
    CFG["strength"] = a.strength
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_AVFOUNDATION)
    if platform.system() == "Windows": cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
    ok, fr = cap.read()
    if not ok: sys.exit("camera gave no frame")
    import pyvirtualcam
    pipe = Pipeline(); n, t0 = 0, time.time()
    with pyvirtualcam.Camera(fr.shape[1], fr.shape[0], 30, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs") as cam:
        print(f"EyeLock-Ours live -> {cam.device}", flush=True)
        while True:
            ok, fr = cap.read()
            if ok: cam.send(pipe.process(fr)); n += 1
            if time.time() - t0 > 5: print(f"fps {n / (time.time() - t0):.1f} {pipe.status}", flush=True); n, t0 = 0, time.time()


if __name__ == "__main__":
    main()
