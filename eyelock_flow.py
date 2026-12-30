#!/usr/bin/env python3
"""EyeLock-Flow: cross-platform (Mac + Windows) eye-contact correction that MOVES YOUR REAL PIXELS.

  MediaPipe Face Landmarker (478 pts incl. iris, Apache-2.0)
  -> per-eye 96x64 box from the eye corners
  -> gaze reading from the iris position (+ head pose), calibrated against your usual gaze
  -> warp.onnx (icontact, MIT/Apache-2.0): flow + brightness maps for the requested turn
  -> resample the ORIGINAL full-resolution eye pixels along the flow (sharp, true colour, true size)
No Core ML, no Locked Gaze files: runs with onnxruntime + mediapipe on macOS or Windows.
"""
import os, sys, math, time
import numpy as np, cv2, onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("EYELOCK_FLOW_MODELS", os.path.join(HERE, "benchdata"))
# opt-in pipeline fixes (bench/unified/pastefix.py): PIPE_FIX=1 -> cubic resampling of the moved pixels + rint at the uint8 step;
# PASTE_MODE=eyeonly -> only pixels inside the eyelid polygon (dilated PASTE_DILATE px, soft) change; all other pixels stay bit-identical
PIPE_FIX = os.environ.get("PIPE_FIX", "0") == "1"
EYEONLY = os.environ.get("PASTE_MODE", "full").strip().lower() == "eyeonly"
PASTE_DILATE = int(os.environ.get("PASTE_DILATE", "3") or 3)
PW, PH = 96, 64
CORNER_SHARE, MASK_FULL, EYEBALL_OVER_IRIS = .55, .7, 12. / 11.7
# image-left eye = subject's right eye (outer 33, inner 133, iris 468..472); image-right eye (inner 362, outer 263, iris 473..477)
EYES = [dict(left=33, right=133, iris=468, mirrored=False, lid=[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]),
        dict(left=362, right=263, iris=473, mirrored=True, lid=[362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398])]
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
        168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
CFG = dict(strength=1.0, camera_above=10.0, usual_seconds=60.0, map_share=.35, gaze_alpha=.35, max_turn=30.0,
           min_open=.16, max_head=25.0, fade_rate=.15, estimator="ethx", est_every=2, h_sign=1.0, v_sign=1.0,
           recenter=0.8, rc_sigma=1.3, rc_share=.35, rc_max=.45, rc_vbias=0.0, deadband=1.5, model_flow=1.0, est_blend=.6)
ANCHORS = np.array([[0.058, -7.607, -15.698], [-0.104, 8.648, -22.131], [-0.245, 23.375, -31.460], [-0.377, 35.094, -36.403],
    [-12.362, 46.712, -14.983], [-7.142, 49.088, -18.295], [-0.204, 50.279, -19.509], [6.810, 49.120, -18.351], [12.066, 46.734, -15.024],
    [-46.256, -1.648, 2.872], [-19.015, 1.530, -3.102], [19.168, 1.497, -2.837], [46.102, -1.379, 3.066]])  # sfm face model (mm)
POSE_IDX = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45]
FACE_CENTRE = np.array([0., 28., -6.])  # ~mean of eye + mouth corners (ETH-XGaze face centre)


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
            base_options=mpt.BaseOptions(model_asset_path=os.path.join(MODEL_DIR, "face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_faces=1, output_facial_transformation_matrixes=True,
            min_face_detection_confidence=.4, min_tracking_confidence=.4))
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        self.warp = ort.InferenceSession(os.path.join(MODEL_DIR, "icontact", "warp.onnx"), so, providers=["CPUExecutionProvider"])
        est = os.path.join(MODEL_DIR, "eth_xgaze_resnet18.onnx")
        self.est = ort.InferenceSession(est, providers=providers()[:1] + ["CPUExecutionProvider"]) if CFG["estimator"] == "ethx" and os.path.exists(est) else None
        self.reset()

    def reset(self):
        self.prev, self.status, self.usual, self.n_usual, self.gaze = None, "idle", None, 0, None
        self.maps = [None, None]; self.fade = 0.; self.last_ts = -1; self.last_t = None; self.n = 0; self.est_gaze = None; self.rc = [np.zeros(2), np.zeros(2)]; self.turn_s = None

    # ---------------------------------------------------------------- geometry
    @staticmethod
    def eye_box(a, b):
        d = b - a; L = float(np.linalg.norm(d))
        if L < 10: return None
        w = L / CORNER_SHARE; h = w * PH / PW; ex = d / L; ey = np.array([-ex[1], ex[0]])
        across, down = ex * w, ey * h; mid = (a + b) / 2
        return mid - (across + down) / 2, across, down

    @staticmethod
    def reading(p, e):
        a, b, c = p[e["left"]], p[e["right"]], p[e["iris"]]
        diam = (np.linalg.norm(p[e["iris"] + 1] - p[e["iris"] + 3]) + np.linalg.norm(p[e["iris"] + 2] - p[e["iris"] + 4])) / 2
        r = diam * EYEBALL_OVER_IRIS
        if r < 1: return None
        d = b - a; along = d / max(np.linalg.norm(d), 1e-3); down = np.array([-along[1], along[0]]); fm = c - (a + b) / 2
        ang = lambda s: math.degrees(math.asin(float(np.clip(s / r, -1, 1))))
        return np.array([ang(-(fm @ down)), ang(fm @ along)])

    @staticmethod
    def openness(p, e):
        top, bot = (159, 145) if not e["mirrored"] else (386, 374)
        return float(np.linalg.norm(p[top] - p[bot]) / max(np.linalg.norm(p[e["left"]] - p[e["right"]]), 1e-3))

    def ethx_gaze(self, frame, p68, W, H):
        """ETH-XGaze ResNet18 (hysts/ptgaze, MIT): gaze relative to the camera, degrees [up, image-right]."""
        f = (W / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])
        ok, rvec, tvec = cv2.solvePnP(ANCHORS, p68[POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: return None
        Rh, _ = cv2.Rodrigues(rvec); c = Rh @ FACE_CENTRE + tvec.reshape(3); d = np.linalg.norm(c)
        fwd = c / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
        Rn = np.stack([right, down, fwd]); C = np.array([[960, 0, 112], [0, 960, 112], [0, 0, 1.]])
        Wm = C @ np.diag([1, 1, 600. / d]) @ Rn @ np.linalg.inv(K)
        face = cv2.warpPerspective(frame, Wm, (224, 224))[:, :, ::-1].astype(np.float32) / 255
        x = ((face - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
        pitch, yaw = self.est.run(None, {"image": x})[0][0]
        # normalised-space vector -> camera space, then angles relative to "looking at the camera"
        v = Rn.T @ np.array([-math.cos(pitch) * math.sin(yaw), -math.sin(pitch), -math.cos(pitch) * math.cos(yaw)])
        to_cam = -c / d
        up = math.degrees(math.asin(np.clip(-v[1], -1, 1))) - math.degrees(math.asin(np.clip(-to_cam[1], -1, 1)))
        rightd = math.degrees(math.atan2(v[0], -v[2])) - math.degrees(math.atan2(to_cam[0], -to_cam[2]))
        return np.array([up * CFG["v_sign"], rightd * CFG["h_sign"]])

    # ---------------------------------------------------------------- main
    def process(self, frame):
        try:
            out = self._process(frame); self.status = "corrected"; return out
        except RuntimeError as ex:
            self.status = f"bypass:{ex}"; return frame

    def _process(self, frame):
        H, W = frame.shape[:2]
        now = time.perf_counter(); ts = int(now * 1000)
        if ts <= self.last_ts: ts = self.last_ts + 1
        self.last_ts = ts
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.face_landmarks: self.prev = None; raise RuntimeError("no_face")
        p = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]], np.float32)
        self.prev = p[MP68]
        M = np.array(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else np.eye(4)
        R = M[:3, :3]; pitch = math.degrees(math.asin(float(np.clip(-R[1, 2], -1, 1)))); yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
        reads = [self.reading(p, e) for e in EYES]; reads = [r for r in reads if r is not None]
        if not reads: raise RuntimeError("no_iris")
        reading = np.mean(reads, 0) + np.array([pitch, yaw])
        dt = 1 / 30 if self.last_t is None else min(max(now - self.last_t, 1e-3), .5); self.last_t = now
        opens = [self.openness(p, e) for e in EYES]
        trusted = min(opens) > CFG["min_open"] and abs(pitch) < CFG["max_head"] and abs(yaw) < CFG["max_head"]
        if trusted:  # running "usual gaze" = looking at the screen centre
            self.n_usual += 1; share = max(dt / CFG["usual_seconds"], 1 / self.n_usual)
            self.usual = reading.copy() if self.usual is None else self.usual + (reading - self.usual) * share
        gaze = reading - (self.usual if self.usual is not None else reading) - np.array([CFG["camera_above"], 0.])
        if self.est is not None:
            self.n += 1
            if self.est_gaze is None or self.n % CFG["est_every"] == 0:
                g2 = self.ethx_gaze(frame, p[MP68], W, H)
                if g2 is not None: self.est_gaze = g2
            if self.est_gaze is not None: gaze = CFG["est_blend"] * self.est_gaze + (1 - CFG["est_blend"]) * gaze
        self.gaze = gaze if self.gaze is None else self.gaze + CFG["gaze_alpha"] * (gaze - self.gaze)
        self.fade = min(1., self.fade + CFG["fade_rate"]) if trusted else max(0., self.fade - CFG["fade_rate"])
        if self.fade <= 0: raise RuntimeError("eyes_or_head_out_of_range")
        # model convention (verified on recordings): positive vertical turn moves the iris DOWN, so up/down is +gaze
        turn = np.clip(np.array([self.gaze[0], -self.gaze[1]]) * CFG["strength"] * self.fade, -CFG["max_turn"], CFG["max_turn"])
        if self.turn_s is None or np.abs(turn - self.turn_s).max() > CFG["deadband"]:
            self.turn_s = turn if self.turn_s is None else self.turn_s + .5 * (turn - self.turn_s)
        turn = self.turn_s
        out = frame.astype(np.float32)
        for k, e in enumerate(EYES):
            if opens[k] < CFG["min_open"] * .7: self.maps[k] = None; continue
            box = self.eye_box(p[e["left"]], p[e["right"]])
            if box is None: continue
            origin, across, down = box
            # model input: 96x64 patch (2x2 supersampled), RGB 0..1, right-side eye mirrored
            uu, vv = np.meshgrid((np.arange(PW * 2) + .5) / (PW * 2), (np.arange(PH * 2) + .5) / (PH * 2))
            mx = (origin[0] + uu * across[0] + vv * down[0]).astype(np.float32); my = (origin[1] + uu * across[1] + vv * down[1]).astype(np.float32)
            patch = cv2.resize(cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), (PW, PH), interpolation=cv2.INTER_AREA)
            if e["mirrored"]: patch = patch[:, ::-1]
            mturn = np.array([turn[0], -turn[1] if e["mirrored"] else turn[1]], np.float32)
            flow, bright = self.warp.run(None, {"img": (patch.astype(np.float32) / 255).transpose(2, 0, 1)[None].copy(), "turn": mturn[None]})
            new = np.concatenate([flow[0], bright[0]], 0)  # 3 x 64 x 96
            self.maps[k] = new if self.maps[k] is None else self.maps[k] + (new - self.maps[k]) * CFG["map_share"]
            maps = self.maps[k]
            # apply on the full-resolution frame inside the box
            corners = np.array([origin, origin + across, origin + down, origin + across + down])
            x0, y0 = np.maximum(np.floor(corners.min(0)) - 2, 0).astype(int); x1, y1 = np.minimum(np.ceil(corners.max(0)) + 3, [W, H]).astype(int)
            if x1 <= x0 or y1 <= y0: continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
            dx, dy = gx - origin[0], gy - origin[1]
            u = (dx * across[0] + dy * across[1]) / (across @ across); v = (dx * down[0] + dy * down[1]) / (down @ down)
            fade = lambda t: (lambda x: x * x * (3 - 2 * x))(np.clip((1 - np.abs(t - .5) * 2) / (1 - MASK_FULL), 0, 1))
            m = fade(u) * fade(v); m[(u < 0) | (u > 1) | (v < 0) | (v > 1)] = 0
            um = 1 - u if e["mirrored"] else u
            sx = np.clip(um * PW - .5, 0, PW - 1).astype(np.float32); sy = np.clip(v * PH - .5, 0, PH - 1).astype(np.float32)
            fa, fd, br = (cv2.remap(maps[i].astype(np.float32), sx, sy, cv2.INTER_LINEAR) for i in range(3))
            if e["mirrored"]: fa = -fa
            ax, ad = m * fa / 2 * CFG["model_flow"], m * fd / 2 * CFG["model_flow"]
            offx = ax * across[0] + ad * down[0]; offy = ax * across[1] + ad * down[1]
            if CFG["recenter"] > 0:
                # precise geometric part: slide the real iris to where "looking at the camera" puts it
                c = p[e["iris"]]; diam = (np.linalg.norm(p[e["iris"] + 1] - p[e["iris"] + 3]) + np.linalg.norm(p[e["iris"] + 2] - p[e["iris"] + 4])) / 2
                ec = (p[e["left"]] + p[e["right"]]) / 2 + down / np.linalg.norm(down) * CFG["rc_vbias"] * diam
                want = (ec - c) * CFG["recenter"] * self.fade
                ax_u = across / np.linalg.norm(across)
                want = ax_u * float(want @ ax_u)   # left/right only: the learned model handles up/down
                lim = CFG["rc_max"] * np.linalg.norm(p[e["left"]] - p[e["right"]]); nw = np.linalg.norm(want)
                if nw > lim: want = want * lim / nw
                self.rc[k] = self.rc[k] + CFG["rc_share"] * (want - self.rc[k])
                sh = self.rc[k]; r = max(2., diam / 2 * CFG["rc_sigma"])
                lidm = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(lidm, [np.rint(p[e["lid"]] - [x0, y0]).astype(np.int32)], 1)
                lidm = cv2.GaussianBlur(lidm.astype(np.float32), (0, 0), max(1., diam * .08))
                wgt = np.exp(-(((gx - c[0] - sh[0]) ** 2 + (gy - c[1] - sh[1]) ** 2) / (2 * r * r))) * lidm
                offx = offx - sh[0] * wgt; offy = offy - sh[1] * wgt
                m = np.maximum(m, lidm * (np.abs(sh).max() > .3))
            if EYEONLY:   # restrict the edit to the eye opening (iris + lids), soft edge
                lp = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(lp, [np.rint(p[e["lid"]] - [x0, y0]).astype(np.int32)], 1)
                lp = cv2.dilate(lp, np.ones((2 * PASTE_DILATE + 1,) * 2, np.uint8)).astype(np.float32)
                lp = cv2.GaussianBlur(lp, (0, 0), max(1., PASTE_DILATE / 2.)); lp[lp < 1. / 512] = 0
                m = m * lp
            srcx = (gx + offx - .5).astype(np.float32); srcy = (gy + offy - .5).astype(np.float32)
            moved = cv2.remap(frame, srcx, srcy, cv2.INTER_CUBIC if PIPE_FIX else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            lift = (m * br * 255)[..., None]
            roi = out[y0:y1, x0:x1]; mm = (m > 0)[..., None]
            out[y0:y1, x0:x1] = np.where(mm, np.clip(moved + lift, 0, 255), roi)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8) if PIPE_FIX else out.astype(np.uint8)


def main():  # live: camera -> corrected -> OBS Virtual Camera (works on Mac and Windows)
    import argparse, platform
    ap = argparse.ArgumentParser(); ap.add_argument("--camera", type=int, default=0); ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--camera-above", type=float, default=10.0); a = ap.parse_args()
    CFG.update(strength=a.strength, camera_above=a.camera_above)
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_AVFOUNDATION
    cap = cv2.VideoCapture(a.camera, backend)
    if platform.system() == "Windows": cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
    ok, f = cap.read()
    if not ok: sys.exit("camera gave no frame")
    import pyvirtualcam
    pipe = Pipeline(); n, t0 = 0, time.time()
    with pyvirtualcam.Camera(f.shape[1], f.shape[0], 30, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs") as cam:
        print(f"EyeLock-Flow live -> {cam.device}", flush=True)
        while True:
            ok, f = cap.read()
            if not ok: continue
            cam.send(pipe.process(f)); n += 1
            if time.time() - t0 > 5: print(f"fps {n / (time.time() - t0):.1f} {pipe.status}", flush=True); n, t0 = 0, time.time()


if __name__ == "__main__":
    main()
