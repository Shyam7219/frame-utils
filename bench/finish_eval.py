"""Offline test of the opt-in finish path (EYELOCK_FINISH) vs the shipped eyelock_ours pipeline, on a recorded video.
No camera. No Locked Gaze weights (does NOT import gaze_bench / webcam_bench, which load them).
  run    : python bench/finish_eval.py run  REC_DIR VERSION      -> REC_DIR/finish/VERSION.npz  (per-frame metrics + eye-strip jpgs)
           VERSION = input | old | new | any key of VARIANTS (FIN overrides)
  report : python bench/finish_eval.py report REC_DIR v1,v2,...  -> REC_DIR/finish/report.json + side_by_side.mp4
  ident  : python bench/finish_eval.py ident REC_DIR HEAD_COPY.py N -> byte-compare flag-off output with the HEAD file
  speed  : python bench/finish_eval.py speed REC_DIR VERSION N     -> per-frame latency (run alone, nothing else on the CPU)
Metrics per segment (blink frames excluded):
  shake   = frame-to-frame jitter of the iris centre relative to the eye corners (px, at the real eye size): median |step| and
            high-pass std (minus 0.5 s moving average). Iris from (a) a fresh MediaPipe IMAGE-mode run on the OUTPUT frame,
            (b) dark-pixel centroid inside the eyelids (tracker-free). Corners always from the INPUT frame.
  gaze    = judge1 (ETH-XGaze resnet18) and judge2 (resnet18_gaze, L2CS-style) error (deg) vs the median reading of the REAL
            camera-look frames of the same recording.
  look    = inside-eye Laplacian variance, grey std and dark-iris level (20th pct), output / input of the same frame (100 % = real).
"""
import os, sys, json, time, math, types, hashlib, importlib.util
import numpy as np, cv2, onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

VARIANTS = {"new": {}, "new_recon": {"delta": "recon"}, "new_euro": {"euro_min": 1.0}, "new_noeuro": {"euro_min": None},
            "new_noema": {"ema": 0.0}, "new_sharp0": {"sharpen": 0.0}}
FACE3D = np.load(os.path.join(ROOT, "benchdata", "sfm_face_coordinates.npy"))
EYEL = [[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
        [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]]
CORN = [(33, 133), (362, 263)]; IRIS = [468, 473]   # MediaPipe: 468 = iris of the eye with corners 33/133


def load(rec):
    S = json.load(open(f"{rec}/segments.json")); cap = cv2.VideoCapture(f"{rec}/raw.mp4"); F = []
    while True:
        ok, f = cap.read()
        if not ok: break
        F.append(f)
    return S, F


def landmarker():
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=os.path.join(ROOT, "benchdata", "face_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_faces=1))


def lmk(L, bgr):
    H, W = bgr.shape[:2]; r = L.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[:, :, ::-1])))
    if not r.face_landmarks or len(r.face_landmarks[0]) < 478: return None
    return np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32)


def input_landmarks(rec, F):
    c = f"{rec}/finish/input_lmk.npy"
    if os.path.exists(c): return [None if np.isnan(x).all() else x for x in np.load(c)]
    L = landmarker(); P = [lmk(L, f) for f in F]; os.makedirs(f"{rec}/finish", exist_ok=True)
    np.save(c, np.array([x if x is not None else np.full((478, 2), np.nan, np.float32) for x in P])); return P


def _limit_threads():
    """Metric runs only (not the speed test): few threads per process so parallel runs don't thrash the CPU."""
    n = int(os.environ.get("FIN_THREADS", "0"))
    if not n or getattr(ort, "_fin_limited", False): return
    ort._fin_limited = True
    cv2.setNumThreads(n); _IS = ort.InferenceSession
    def IS(path, *a, **k):
        so = ort.SessionOptions(); so.intra_op_num_threads = n; so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0"); return _IS(path, so, *a, **k)
    ort.InferenceSession = IS


_limit_threads()


# ---------------------------------------------------------------- judges (independent gaze estimators)
J1 = ort.InferenceSession(os.path.join(ROOT, "benchdata", "eth_xgaze_resnet18.onnx"), providers=["CPUExecutionProvider"])
J2 = ort.InferenceSession(os.path.join(ROOT, "benchdata", "resnet18_gaze.onnx"), providers=["CPUExecutionProvider"])
ANCH = FACE3D[:13]; MP68 = None; POSE_IDX = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45]


def pose(p):
    import eyelock_ours as O
    H, W = 720, 1280; K = np.array([[0.85 * W, 0, W / 2], [0, 0.85 * W, H / 2], [0, 0, 1.]])
    ok, rv, tv = cv2.solvePnP(O.ANCHORS, p[O.MP68][O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    return rv, tv, K


def judge1(rgb, rv, tv, K):   # ETH-XGaze face normalisation (focal 960, d 600, 224x224), output pitch/yaw rad
    Rh, _ = cv2.Rodrigues(rv); lm = (Rh @ FACE3D.T).T + tv.T; g_o = lm[-1]; d = np.linalg.norm(g_o)
    fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    Wn = np.array([[960, 0, 112], [0, 960, 112], [0, 0, 1.]]) @ np.diag([1, 1, 600. / d]) @ np.stack([right, down, fwd]) @ np.linalg.inv(K)
    f = cv2.warpPerspective(rgb, Wn, (224, 224)).astype(np.float32) / 255
    return np.degrees(J1.run(None, {"image": ((f - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)})[0][0])


def judge2(rgb, rv, tv, K):   # L2CS-style resnet18 on a face crop, degrees (pitch, yaw)
    pts = cv2.projectPoints(FACE3D, rv, tv, K, None)[0].reshape(-1, 2)
    c = pts.mean(0); s = 2.2 * np.linalg.norm(pts[9] - pts[12])
    x0, y0 = int(max(c[0] - s / 2, 0)), int(max(c[1] - s * .45, 0)); crop = rgb[y0:int(c[1] + s * .55), x0:int(c[0] + s / 2)]
    x = cv2.resize(crop, (448, 448)).astype(np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    yl, pl = J2.run(None, {J2.get_inputs()[0].name: x})
    dec = lambda l: float((np.exp(l - l.max()) / np.exp(l - l.max()).sum() * np.arange(90)).sum() * 4 - 180)
    return np.array([dec(pl[0]), dec(yl[0])])


# ---------------------------------------------------------------- per-frame measures
def eye_frame(p, e):
    a, b = p[CORN[e][0]], p[CORN[e][1]]; L = float(np.linalg.norm(b - a)); ex = (b - a) / max(L, 1e-3); ey = np.array([-ex[1], ex[0]])
    return (a + b) / 2, ex, ey, L


def dark_centroid(g, p, e):
    m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [p[EYEL[e]].astype(np.int32)], 1); m = cv2.erode(m, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 20: return None
    v = g[ys, xs]; t = np.percentile(v, 35); w = np.clip(t - v, 0, None)
    if w.sum() <= 0: return None
    return np.array([(xs * w).sum() / w.sum(), (ys * w).sum() / w.sum()])


def look_stats(g, p):
    out = []
    for e in range(2):
        m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [p[EYEL[e]].astype(np.int32)], 1); m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
        if m.sum() < 30: return None
        lap = cv2.Laplacian(g, cv2.CV_32F)[m]; v = g[m].astype(np.float32)
        out.append([lap.var(), v.std(), np.percentile(v, 20), v.mean()])
    return np.mean(out, 0)


def ear(p):
    r = []
    for i in [(33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)]:
        a, b, c, d, e, f = (p[k] for k in i); r.append((np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d)))
    return min(r)


def crop_box(P, n):
    c, s = np.full((n, 2), np.nan), np.full(n, np.nan)
    for i, p in enumerate(P):
        if p is not None: c[i] = (p[33] + p[263]) / 2; s[i] = np.linalg.norm(p[33] - p[263])
    ok = ~np.isnan(s); idx = np.arange(n)
    c = np.stack([np.interp(idx, idx[ok], c[ok, k]) for k in range(2)], 1); s = np.interp(idx, idx[ok], s[ok])
    k = 15; ker = np.ones(k) / k; sm = lambda x: np.convolve(np.pad(x, k // 2, mode="edge"), ker, "valid")
    return np.stack([sm(c[:, 0]), sm(c[:, 1])], 1), sm(s)


def make(version):
    _limit_threads()
    import eyelock_ours as O
    clk = [0.]; O.time = types.SimpleNamespace(perf_counter=lambda: clk[0])   # recorded frame times; real time measured outside
    if version == "old": return O, O.Pipeline(finish=False), clk
    O.FIN.update(VARIANTS.get(version, {})); O.FIN.update(json.loads(os.environ.get("FINKW", "{}")))
    return O, O.Pipeline(finish=True), clk


def run(rec, version):
    S, F = load(rec); P = input_landmarks(rec, F); fps = S["fps"]; L = landmarker(); C, SZ = crop_box(P, len(F))
    if version != "input": O, pipe, clk = make(version)
    else: _limit_threads()
    rows, strips, ms, stat = [], [], [], []
    rng_ = [int(v) for v in os.environ.get("FIN_RANGE", f"0,{len(F)}").split(",")]   # tuning runs: only these frames
    for i, f in enumerate(F):
        if not rng_[0] <= i < rng_[1]: rows.append(np.full(18, np.nan)); strips.append(strips[-1] if strips else b""); ms.append(np.nan); continue
        if version == "input": o, dt = f, 0.
        else:
            clk[0] = i / fps; t0 = time.perf_counter(); o = pipe.process(f); dt = (time.perf_counter() - t0) * 1000; stat.append(pipe.status)
        ms.append(dt); p = P[i]
        cx, cy = C[i]; s = SZ[i]; x0, y0 = int(cx - 1.25 * s), int(cy - .42 * s)
        strip = cv2.resize(o[max(y0, 0):int(cy + .42 * s), max(x0, 0):int(cx + 1.25 * s)], (720, 240), interpolation=cv2.INTER_AREA)
        strips.append(cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes())
        r = np.full(18, np.nan)
        if p is not None:
            g = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY); q = lmk(L, o)
            for e in range(2):
                mid, ex, ey, Le = eye_frame(p, e)
                if q is not None: d = q[IRIS[e]] - mid; r[2 * e:2 * e + 2] = [d @ ex, d @ ey]
                dc = dark_centroid(g, p, e)
                if dc is not None: d = dc - mid; r[4 + 2 * e:6 + 2 * e] = [d @ ex, d @ ey]
            rv, tv, K = pose(p); rgb = np.ascontiguousarray(o[:, :, ::-1])
            r[8:10] = judge1(rgb, rv, tv, K); r[10:12] = judge2(rgb, rv, tv, K)
            ls = look_stats(g, p)
            if ls is not None: r[12:16] = ls
            r[16] = ear(p); r[17] = np.linalg.norm(p[33] - p[263])
        rows.append(r)
        if i % 100 == 0: print(version, i, f"{dt:.0f} ms", stat[-1] if stat else "", flush=True)
    os.makedirs(f"{rec}/finish", exist_ok=True)
    tag = os.environ.get("FIN_TAG", version)
    np.savez(f"{rec}/finish/{tag}.npz", rows=np.array(rows), ms=np.array(ms), strips=np.array(strips, dtype=object), status=np.array(stat))


def report(rec, versions):
    S, _ = load(rec); D = {v: np.load(f"{rec}/finish/{v}.npz", allow_pickle=True) for v in ["input"] + versions}
    R0 = D["input"]["rows"]; n = len(R0); fps = S["fps"]
    E = R0[:, 16]; base = np.nanpercentile(E, 75); blink = ~(E >= .6 * base); blink |= np.roll(blink, 1) | np.roll(blink, 2) | np.roll(blink, -1)
    segs = {k: v for k, v in S["seg"].items() if v[1] > v[0]}
    cam_keys = [k for k in segs if k.startswith("camera")]
    cam = np.zeros(n, bool)
    for k in cam_keys: cam[segs[k][0]:segs[k][1]] = True
    ref = {j: np.nanmedian(R0[cam & ~blink, a:a + 2], 0) for j, a in (("j1", 8), ("j2", 10))}
    k = max(3, int(round(fps * .5)) | 1)
    def hp(x):   # high-pass: minus centred moving average (gaps filled by interpolation)
        x = x.copy(); ok = ~np.isnan(x); idx = np.arange(len(x))
        if ok.sum() < k: return np.full_like(x, np.nan)
        xf = np.interp(idx, idx[ok], x[ok]); sm = np.convolve(np.pad(xf, k // 2, mode="edge"), np.ones(k) / k, "valid"); o = x - sm; return o
    out = {"ref_camera_look_deg": {j: v.round(2).tolist() for j, v in ref.items()}, "blink_frames": int(blink.sum())}
    for v in ["input"] + versions:
        Rw = D[v]["rows"]; Lp = R0[:, 17]; res = {}
        if v != "input":
            ms = D[v]["ms"][5:]; res["latency_ms"] = dict(mean=round(float(ms.mean()), 1), p95=round(float(np.percentile(ms, 95)), 1), note="parallel run; see speed test")
            st = D[v]["status"]; res["corrected_pct"] = round(100 * float(np.mean(st == "corrected")), 1)
        for name, (a, b) in list(segs.items()) + [("ALL", (0, n))]:
            sel = np.zeros(n, bool); sel[a:b] = True; sel &= ~blink
            m = {}
            for tag, c0 in (("mp", 0), ("dark", 4)):
                st_, hp_ = [], []
                for e in range(2):
                    for ax in range(2):
                        x = Rw[:, c0 + 2 * e + ax]   # already in px (eye-frame projection)
                        d = np.abs(np.diff(x)); d = d[sel[1:] & sel[:-1]]; st_.append(np.nanmedian(d))
                        h = hp(x)[sel]; hp_.append(np.nanstd(h))
                m[f"shake_{tag}_step_px"] = round(float(np.nanmean(st_)), 3); m[f"shake_{tag}_hp_px"] = round(float(np.nanmean(hp_)), 3)
            for j, a_ in (("j1", 8), ("j2", 10)):
                err = np.linalg.norm(Rw[sel, a_:a_ + 2] - ref[j], axis=1); m[f"gaze_err_{j}_deg"] = round(float(np.nanmedian(err)), 2)
            for t, c in (("sharp_lapvar", 12), ("contrast_std", 13), ("iris_dark_p20", 14), ("eye_mean", 15)):
                m[f"{t}_pct"] = round(float(np.nanmedian(Rw[sel, c] / R0[sel, c]) * 100), 1)
            res[name] = m
        # blink pass-through: on real blink frames the output eye strip should equal the input (grey levels, JPEG noise ~1-2)
        bi = [i for i in np.nonzero(blink)[0] if D[v]["strips"][i] and D["input"]["strips"][i]]
        dif = [np.abs(cv2.imdecode(np.frombuffer(D[v]["strips"][i], np.uint8), 0).astype(np.float32) - cv2.imdecode(np.frombuffer(D["input"]["strips"][i], np.uint8), 0)).mean() for i in bi]
        res["blink_strip_diff_grey"] = round(float(np.mean(dif)), 2) if dif else None
        out[v] = res
    json.dump(out, open(f"{rec}/finish/" + os.environ.get("FIN_REPORT", "report.json"), "w"), indent=1)
    if os.environ.get("FIN_NOVIDEO"): return
    # side-by-side: input | each version (eye strip, stacked), 10 fps slow-motion
    vw = cv2.VideoWriter(f"{rec}/finish/side_by_side.mp4", cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 15), (720, 240 * (1 + len(versions))))
    for i in range(n):
        tiles = []
        for v in ["input"] + versions:
            t = cv2.imdecode(np.frombuffer(D[v]["strips"][i], np.uint8), 1)
            cv2.putText(t, v, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2); tiles.append(t)
        im = np.vstack(tiles); cv2.putText(im, str(i), (660, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1); vw.write(im)
    vw.release()
    print(json.dumps(out, indent=1))


def ident(rec, head_py, N):
    S, F = load(rec); F = F[:N]; hashes = {}
    spec = importlib.util.spec_from_file_location("eyelock_head", head_py); H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
    os.environ.pop("EYELOCK_FINISH", None)
    import eyelock_ours as O
    H.LANDMARKER, H.MODEL = O.LANDMARKER, O.MODEL   # the HEAD copy lives outside the repo
    for name, M, kw in (("head", H, {}), ("now_default_env", O, {}), ("now_finish_false", O, {"finish": False})):
        clk = [0.]; M.time = types.SimpleNamespace(perf_counter=lambda: clk[0]); M.CFG["strength"] = 1.0
        pipe = M.Pipeline(**kw); h = hashlib.md5(); per = []
        for i, f in enumerate(F):
            clk[0] = i / S["fps"]; o = pipe.process(f.copy()); h.update(o.tobytes()); per.append(hashlib.md5(o.tobytes()).hexdigest())
        hashes[name] = (h.hexdigest(), per); print(name, h.hexdigest(), "finish flag:", getattr(pipe, "finish", "n/a"), flush=True)
    a = hashes["head"][1]
    for k in ("now_default_env", "now_finish_false"):
        diff = sum(x != y for x, y in zip(a, hashes[k][1])); print(f"{k}: {diff} of {len(a)} frames differ from HEAD")


def speed(rec, version, N):
    S, F = load(rec); F = F[100:100 + N]; O, pipe, clk = make(version); ms = []
    for i, f in enumerate(F):
        clk[0] = i / S["fps"]; t0 = time.perf_counter(); pipe.process(f); ms.append((time.perf_counter() - t0) * 1000)
    ms = np.array(ms[10:]); print(json.dumps({version: dict(mean=round(float(ms.mean()), 1), median=round(float(np.median(ms)), 1), p95=round(float(np.percentile(ms, 95)), 1))}))


if __name__ == "__main__":
    cmd, rec = sys.argv[1], sys.argv[2]
    if cmd == "run": run(rec, sys.argv[3])
    elif cmd == "report": report(rec, sys.argv[3].split(","))
    elif cmd == "ident": ident(rec, sys.argv[3], int(sys.argv[4]))
    elif cmd == "speed": speed(rec, sys.argv[3], int(sys.argv[4]))
