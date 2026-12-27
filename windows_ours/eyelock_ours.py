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


def providers():
    av = ort.get_available_providers()
    return [p for p in ("DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in av]


class Pipeline:
    def __init__(self, *_, **__):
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

    def process(self, frame):
        try:
            out = self._process(frame); self.status = "corrected"; return out
        except RuntimeError as ex:
            self.status = f"bypass:{ex}"; self.prev_out = None; return frame

    def _process(self, frame):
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
        target = ((1 - CFG["strength"] * self.fade) * self.est).astype(np.float32)[None]   # (0,0) = looking at the camera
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
