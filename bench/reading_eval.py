"""Score versions on the reading-test recording (bench/reading_record.py).

  leak %     : how much of the real reading eye movement still shows in the output (iris position vs eye corners, MediaPipe)
               100 % = every reading jump visible, 0 % = eyes perfectly still
  judge jitter: std of the ETH-XGaze judge's gaze over the reading part (deg) - an independent second view of the same thing
  contact err: judge gaze during reading vs judge gaze when the person REALLY looked at the camera (calibration) - bias cancels
  sharpness  : eye-region Laplacian variance as % of the real eye;  LPIPS: how visible the edit is;  ms/frame: speed (this Mac CPU)
usage: python bench/reading_eval.py [rec_dir] [versions comma list: current,lg,lock]
"""
import sys, os, json, time, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
D = sys.argv[1] if len(sys.argv) > 1 else "logs/reading_test"; VER = (sys.argv[2] if len(sys.argv) > 2 else "current,lg,lock").split(",")
sys.argv = sys.argv[:1]   # webcam_bench reads argv[1] as a model path on import
import gaze_bench as GB, eyelock_ours as O, webcam_bench as WB
from iris_lock import IrisLock, EYES
S = json.load(open(f"{D}/segments.json")); cap = cv2.VideoCapture(f"{D}/raw.mp4"); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
cal = range(*S["seg"]["camera"]); rd = range(*S["seg"]["reading"]); print(len(F), "frames | camera", len(cal), "| reading", len(rd), flush=True)
LK = IrisLock(O.LANDMARKER)
LOCKS = json.loads(os.environ.get("LOCKS", "{}"))   # extra lock variants: {"lock_a": {kwargs}, ...}


def lg_frame(bgr, ctx={}):   # LG per frame (same path as the webcam test)
    rgb = bgr[:, :, ::-1].copy(); H, W = rgb.shape[:2]; p = LK.landmarks(bgr)
    if p is None: return bgr
    K = np.array([[0.85 * W, 0, W / 2], [0, 0.85 * W, H / 2], [0, 0, 1.]])
    ok, rv, tv = cv2.solvePnP(O.ANCHORS, p[O.MP68][O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    _, Rf, lm, _ = GB.normaliser(rv, tv, K, "face", 500, (128, 128)); We, Re, _, _ = GB.normaliser(rv, tv, K, "eyes", 1300, (256, 64))
    eyes = cv2.warpPerspective(rgb, We, (256, 64)); me = GB.eye_mask(We, lm, K, rv, tv, (256, 64))
    eo, _ = GB.lg_redirect(eyes, GB.cam_gaze_to_norm(GB.norm_to_cam_gaze(np.zeros(2), Rf), Re))
    return GB.paste_back(rgb, eo, We, me)[:, :, ::-1].copy()


def run(name):
    if name == "input": return [f for f in F], 0.0
    if name == "current": pipe = O.Pipeline(); fn = pipe.process
    elif name == "lg": fn = lg_frame
    elif name.startswith("lock"): L = IrisLock(O.LANDMARKER, **LOCKS.get(name, {})); print("calibrated on", L.calibrate([F[i] for i in cal]), "frames", flush=True); fn = L.process
    out, t = [], 0.
    for f in F:
        t0 = time.time(); out.append(fn(f)); t += time.time() - t0
    return out, t / len(F) * 1000


def iris_uv(f):
    p = LK.landmarks(f)
    return None if p is None else np.array([g["uv"] for g in LK._eye_geom(p)]).mean(0)   # both eyes averaged


def judge(f):
    rgb = f[:, :, ::-1].copy(); H, W = rgb.shape[:2]; p = LK.landmarks(f)
    if p is None: return None
    K = np.array([[0.85 * W, 0, W / 2], [0, 0.85 * W, H / 2], [0, 0, 1.]])
    ok, rv, tv = cv2.solvePnP(O.ANCHORS, p[O.MP68][O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    Wf, _, _, _ = GB.normaliser(rv, tv, K, "face", 500, (128, 128))
    return np.degrees(WB.judge3(rgb, rv, tv, K)), Wf, rgb


def sharp(f, p):
    m = np.zeros(f.shape[:2], np.uint8)
    for e in EYES: cv2.fillPoly(m, [p[e["lid"]].astype(np.int32)], 1)
    return cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)[m > 0].var()


res = {}; OUTS = {}
for v in ["input"] + VER:
    out, ms = run(v); OUTS[v] = out
    sub = list(rd)[::2]
    uv = np.array([u for u in (iris_uv(out[i]) for i in sub) if u is not None])
    J = [judge(out[i]) for i in sub]; g = np.array([j[0] for j in J if j is not None])
    gc = np.array([j[0] for j in (judge(F[i]) for i in cal) if j is not None]).mean(0)   # what REAL camera contact looks like to the judge
    sh, lp = [], []
    for i in sub[::4]:
        p = LK.landmarks(F[i])
        if p is None: continue
        sh.append(sharp(out[i], p) / max(sharp(F[i], p), 1e-6)); j = judge(F[i])
        if v != "input": lp.append(GB.lpips_ssim(F[i][:, :, ::-1].copy(), out[i][:, :, ::-1].copy(), j[1])[0])
    res[v] = dict(iris_std_u=float(uv[:, 0].std()), iris_std_v=float(uv[:, 1].std()), judge_std_yaw=float(g[:, 1].std()), judge_std_pitch=float(g[:, 0].std()),
                  contact_err=float(np.mean(np.hypot(*(g - gc).T))), sharp_pct=float(np.mean(sh) * 100), lpips=float(np.mean(lp)) if lp else 0., ms=ms)
    print(v, {k: round(x, 4) for k, x in res[v].items()}, flush=True)
for v in VER:
    res[v]["leak_iris_pct"] = 100 * float(np.hypot(res[v]["iris_std_u"], res[v]["iris_std_v"]) / np.hypot(res["input"]["iris_std_u"], res["input"]["iris_std_v"]))
    res[v]["leak_judge_pct"] = 100 * float(np.hypot(res[v]["judge_std_yaw"], res[v]["judge_std_pitch"]) / np.hypot(res["input"]["judge_std_yaw"], res["input"]["judge_std_pitch"]))
json.dump(res, open(f"{D}/results.json", "w"), indent=1)
print(f"\n{'version':9s} {'leak(iris)':>10s} {'leak(judge)':>11s} {'contact err':>11s} {'sharp %':>8s} {'LPIPS':>6s} {'ms/frame':>8s}")
for v in VER: r = res[v]; print(f"{v:9s} {r['leak_iris_pct']:9.0f}% {r['leak_judge_pct']:10.0f}% {r['contact_err']:10.2f}° {r['sharp_pct']:7.0f}% {r['lpips']:6.3f} {r['ms']:8.0f}")
print(f"{'input':9s} {'100%':>10s} {'100%':>11s} {res['input']['contact_err']:10.2f}° {'100%':>8s}")
# side-by-side video + eye strips at 6 reading moments
h, w = F[0].shape[:2]; cols = ["input"] + VER; sc = .5
vw = cv2.VideoWriter(f"{D}/compare.mp4", cv2.VideoWriter_fourcc(*"mp4v"), S["fps"], (int(w * sc) * len(cols), int(h * sc)))
for i in range(len(F)):
    row = []
    for c in cols:
        im = cv2.resize(OUTS[c][i], (int(w * sc), int(h * sc))); cv2.putText(im, c, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2); row.append(im)
    vw.write(np.hstack(row))
vw.release()
strips = []
for i in np.linspace(rd.start + 10, rd.stop - 10, 6).astype(int):
    p = LK.landmarks(F[i])
    if p is None: continue
    e = p[[33, 133, 362, 263]]; x0, x1 = e[:, 0].min(), e[:, 0].max(); cx, cy = (x0 + x1) / 2, e[:, 1].mean(); hw = (x1 - x0) * .72; hh = hw * .28
    tiles = []
    for c in cols:
        t = cv2.resize(OUTS[c][i][int(cy - hh):int(cy + hh), int(cx - hw):int(cx + hw)], (440, 122), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, c, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2); tiles.append(np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=255))
    strips.append(np.hstack(tiles))
cv2.imwrite(f"{D}/eyes_reading.jpg", np.vstack(strips)); print("saved", f"{D}/compare.mp4", f"{D}/eyes_reading.jpg")
