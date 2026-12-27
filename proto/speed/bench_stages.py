"""Per-stage timing of the SHIPPED eyelock_ours.Pipeline (finish off) on a recorded video, plus optimised variants.
Stage code is a timed copy of eyelock_ours.Pipeline._process (output checked against the real one).
usage: bench_stages.py <video> <n_frames> <variant> [model]
  variant: ship        = shipped code (ORT CPU, full-frame back-warp + float blend)
           roi         = same maths, back-warp/blend only inside the eye ROI (uint8 out)
           roi_lm2     = roi + MediaPipe on a half-res frame (landmarks scaled back)
  model:   ort | cml_<fp16|fp32>_<ALL|CPU_AND_GPU|CPU_AND_NE|CPU_ONLY> | none (skip model, identity)
"""
import os, sys, math, time, json, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, R)
os.environ.setdefault("EYELOCK_FINISH", "0")
import eyelock_ours as O
from eyelock_ours import CFG, ANCHORS, POSE_IDX, MP68, LIDS

video, N, variant = sys.argv[1], int(sys.argv[2]), sys.argv[3]; mname = sys.argv[4] if len(sys.argv) > 4 else "ort"


class Model:
    def __init__(self, name):
        self.name = name
        if name == "ort": import onnxruntime as ort; self.s = ort.InferenceSession(O.MODEL, providers=["CPUExecutionProvider"])
        elif name.startswith("cml"):
            import coremltools as ct; _, prec, cu = name.split("_", 2)
            self.s = ct.models.MLModel(f"{HERE}/models/redirector_{prec}.mlpackage", compute_units=getattr(ct.ComputeUnit, cu))
    def __call__(self, x, t):
        if self.name == "ort": return self.s.run(None, {"image": x, "target": t})
        if self.name == "none": return x, np.zeros((1, 2), np.float32)
        o = self.s.predict({"image": x, "target": t}); return o["redirected"], o["gaze"]


class Timed(O.Pipeline):
    def __init__(self, variant, model):
        super().__init__(finish=False); self.variant, self.model = variant, model; self.T = {}
    def tick(self, k):
        t = time.perf_counter(); self.T[k] = self.T.get(k, 0) + (t - self.t0) * 1000; self.t0 = t
    def _process(self, frame):
        self.T = {}; self.t0 = time.perf_counter()
        H, W = frame.shape[:2]; ts = int(time.perf_counter() * 1000)
        if ts <= self.last_ts: ts = self.last_ts + 1
        self.last_ts = ts
        rgb = np.ascontiguousarray(frame[:, :, ::-1]); self.tick("bgr2rgb")
        if self.variant.endswith("lm2"):
            small = cv2.resize(rgb, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=small), ts)
        else:
            res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        self.tick("landmarks")
        if not res.face_landmarks: self.prev = None; raise RuntimeError("no_face")
        p = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]], np.float32); p68 = p[MP68]; self.prev = p68; self.p = p
        f = (W / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])
        ok, rvec, tvec = cv2.solvePnP(ANCHORS, p68[POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: raise RuntimeError("pnp")
        Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
        fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
        Rm = np.stack([right, down, fwd]); hm = Rm @ Rh
        head = np.degrees([math.asin(np.clip(hm[1, 2], -1, 1)), math.atan2(hm[0, 2], hm[2, 2])])
        Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rm @ np.linalg.inv(K)
        opens = [np.linalg.norm(p[159] - p[145]) / max(np.linalg.norm(p[33] - p[133]), 1e-3), np.linalg.norm(p[386] - p[374]) / max(np.linalg.norm(p[362] - p[263]), 1e-3)]
        ok_pose = abs(head[0]) < CFG["max_head"] and abs(head[1]) < CFG["max_head"] and min(opens) > CFG["min_open"]
        self.fade = min(1., self.fade + CFG["fade_rate"]) if ok_pose else max(0., self.fade - CFG["fade_rate"])
        if self.fade <= 0: raise RuntimeError("eyes_or_head_out_of_range")
        self.tick("pose")
        patch = cv2.warpPerspective(rgb, Wn, (256, 64), flags=cv2.INTER_LINEAR)
        y = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
        x = (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        target = ((1 - CFG["strength"] * self.fade * self.axes) * self.est).astype(np.float32)[None]
        x = np.ascontiguousarray(x); self.last_x = x; self.tick("norm_warp")
        out, est = self.model(x, target); self.est = np.asarray(est)[0]; self.tick("model")
        out = ((np.asarray(out)[0].transpose(1, 2, 0) + 1) * 127.5).astype(np.float32)
        mask = np.zeros((64, 256), np.uint8)
        for lid in LIDS:
            q = cv2.perspectiveTransform(p[lid][None].astype(np.float64), Wn)[0]; cv2.fillPoly(mask, [np.rint(q).astype(np.int32)], 255)
        core = mask > 0
        if core.sum() < 30: raise RuntimeError("eyes_too_small")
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
        Winv = np.linalg.inv(Wn); self.tick("patch_post")
        if self.variant == "ship":
            back = cv2.warpPerspective(np.clip(out, 0, 255), Winv, (W, H), flags=cv2.INTER_LINEAR)
            alpha = cv2.warpPerspective(a, Winv, (W, H), flags=cv2.INTER_LINEAR)[..., None]; self.tick("backwarp")
            res_rgb = rgb.astype(np.float32) * (1 - alpha) + back * alpha
            o = res_rgb[:, :, ::-1].astype(np.uint8); self.tick("composite")
            return o
        # ROI: bounding box of the patch corners in the frame, warp only that box (same maths: translate Winv)
        c = cv2.perspectiveTransform(np.array([[[0, 0], [256, 0], [256, 64], [0, 64]]], np.float64), Winv)[0]
        x0, y0 = np.maximum(np.floor(c.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int) + 2, [W, H])
        Tr = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]]) @ Winv; sz = (int(x1 - x0), int(y1 - y0))
        back = cv2.warpPerspective(np.clip(out, 0, 255), Tr, sz, flags=cv2.INTER_LINEAR)
        alpha = cv2.warpPerspective(a, Tr, sz, flags=cv2.INTER_LINEAR)[..., None]; self.tick("backwarp")
        o = frame.copy(); roi = o[y0:y1, x0:x1]
        roi[...] = (roi.astype(np.float32) * (1 - alpha) + back[:, :, ::-1] * alpha).astype(np.uint8); self.tick("composite")
        return o


def main():
    cap = cv2.VideoCapture(video); pipe = Timed(variant, Model(mname)); rows, dec, outs, lms = [], [], [], []
    ref = O.Pipeline(finish=False) if os.environ.get("CHECK") else None
    for i in range(N):
        t0 = time.perf_counter(); ok, fr = cap.read(); td = (time.perf_counter() - t0) * 1000
        if not ok: break
        t1 = time.perf_counter(); o = pipe.process(fr); tot = (time.perf_counter() - t1) * 1000
        if pipe.status == "corrected": rows.append(dict(pipe.T, total=tot, decode=td)); lms.append(pipe.p.copy())
        if ref is not None and i < 60:
            ro = ref.process(fr); outs.append(float(np.abs(ro.astype(int) - o.astype(int)).max()))
    keys = ["decode", "bgr2rgb", "landmarks", "pose", "norm_warp", "model", "patch_post", "backwarp", "composite", "total"]
    print(f"{variant} {mname} frames={len(rows)}/{N}")
    for k in keys:
        v = np.array([r.get(k, 0) for r in rows[10:]]); print(f"  {k:11s} min {v.min():6.2f}  med {np.median(v):6.2f}  mean {v.mean():6.2f}")
    if outs: print("  max |px diff| vs shipped Pipeline over first 60 frames:", max(outs))
    if os.environ.get("SAVE_X"): np.save(os.environ["SAVE_X"], pipe.last_x)
    if os.environ.get("SAVE_LM"): np.save(os.environ["SAVE_LM"], np.array(lms))


main()
