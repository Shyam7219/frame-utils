"""EyeLock data pilot - shared code, inlined at the top of every pilot Kaggle CPU kernel (make_kernels.py).

Same FAZE two-eye patch as every other source (train/kaggle_tabletgaze/tg_template.py, train/build_gi4e.py):
MediaPipe 478 landmarks -> 68-pt subset -> solvePnP(ANCHORS) -> normalised camera (focal 1300, distance 600, 256x64) on the
eye midpoint. Labels in FAZE space: (pitch, yaw) of -(Rn @ g), g = unit vector eye-midpoint -> target, camera-look = (0, 0);
head = (asin(hm[1,2]), atan2(hm[0,2], hm[2,2])), hm = Rn @ Rh. npz layout = trainer layout: <grp>_jpg (object array of JPEG
bytes, BGR) + <grp>_y (N,4 float32: gaze pitch, yaw, head pitch, yaw, radians).
Estimator = our training ResNet18 (eyelock-gazenet/gaze_best.pt). judge2 (resnet18_gaze.onnx) is never used.
"""
import os, sys, re, io, json, math, glob, time, random, subprocess, zipfile
import numpy as np, cv2, requests
try: import mediapipe
except ImportError: subprocess.run("pip -q install 'mediapipe>=0.10.30'", shell=True)
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
import torch, torchvision, torch.nn as nn

T = os.environ.get("PILOT_T", "/kaggle/temp"); W = os.environ.get("PILOT_W", "/kaggle/working"); os.makedirs(T, exist_ok=True); os.makedirs(W, exist_ok=True)
random.seed(0); np.random.seed(0)
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334, 293, 301, 168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
POSE_IDX = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45]
ANCHORS = np.array([[0.058, -7.607, -15.698], [-0.104, 8.648, -22.131], [-0.245, 23.375, -31.46], [-0.377, 35.094, -36.403], [-12.362, 46.712, -14.983], [-7.142, 49.088, -18.295], [-0.204, 50.279, -19.509], [6.81, 49.12, -18.351], [12.066, 46.734, -15.024], [-46.256, -1.648, 2.872], [-19.015, 1.53, -3.102], [19.168, 1.497, -2.837], [46.102, -1.379, 3.066]])
EAR_IDX = [(33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)]
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)

if not os.path.exists(f"{T}/lm.task"):
    subprocess.run(f"wget -q -O {T}/lm.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", shell=True, check=True)
LMK = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=f"{T}/lm.task"), running_mode=vision.RunningMode.IMAGE, num_faces=1))
_gp = (glob.glob("/kaggle/input/**/gaze_best.pt", recursive=True) + [os.environ.get("PILOT_GAZE", "")])[0]
GN = torchvision.models.resnet18(); GN.fc = nn.Linear(512, 2); GN.load_state_dict(torch.load(_gp, map_location="cpu")); GN.eval(); torch.set_num_threads(os.cpu_count() or 4)


def pitchyaw(v): v = v / np.linalg.norm(v); return np.array([math.asin(np.clip(v[1], -1, 1)), math.atan2(v[0], v[2])], np.float32)


def K_hfov(w, h, hfov_deg): f = (w / 2.) / math.tan(math.radians(hfov_deg / 2)); return np.array([[f, 0, w / 2.], [0, f, h / 2.], [0, 0, 1.]])


def ear(p, i): a, b, c, d, e, f = (p[k] for k in i); return (np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d) + 1e-6)


def normalise(rgb, K):
    """rgb uint8 HxWx3 + camera K -> dict(patch RGB 64x256, Rn, Rh, g_o (camera mm), head (2,), eye_px, ear) or None."""
    H, Wd = rgb.shape[:2]; r = LMK.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not r.face_landmarks: return None
    p = np.array([[q.x * Wd, q.y * H] for q in r.face_landmarks[0]], np.float32); p68 = p[MP68]
    ok, rvec, tvec = cv2.solvePnP(ANCHORS, p68[POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok: return None
    Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
    fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    Rn = np.stack([right, down, fwd]); Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(K)
    hm = Rn @ Rh
    return dict(patch=cv2.warpPerspective(rgb, Wn, (256, 64)), Rn=Rn, Rh=Rh, g_o=g_o, head=np.array([math.asin(np.clip(hm[1, 2], -1, 1)), math.atan2(hm[0, 2], hm[2, 2])], np.float32),
                eye_px=float((np.linalg.norm(p[33] - p[133]) + np.linalg.norm(p[362] - p[263])) / 2), ear=float(min(ear(p, EAR_IDX[0]), ear(p, EAR_IDX[1]))))


def label_from_target(tgt_cam, n):   # camera-space 3D target (mm) -> FAZE (pitch, yaw)
    g = np.asarray(tgt_cam, float) - n["g_o"]; g /= np.linalg.norm(g); return pitchyaw(-(n["Rn"] @ g))


def estimate(patches):   # list of RGB 64x256 uint8 -> (N,2) radians, our training estimator
    out = []
    for i in range(0, len(patches), 256):
        X = np.stack([((q.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1) for q in patches[i:i + 256]])
        with torch.no_grad(): out.append(GN(torch.from_numpy(X)).numpy())
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def agreement(lab, est):   # radians (N,2) each -> corr per axis, bias (median est - lab, deg), MAE deg
    lab, est = np.asarray(lab, float), np.asarray(est, float)
    if len(lab) < 3: return dict(n=len(lab))
    c = [float(np.corrcoef(lab[:, k], est[:, k])[0, 1]) for k in (0, 1)]
    return dict(n=len(lab), corr=[round(x, 3) for x in c], bias_deg=np.degrees(np.median(est - lab, 0)).round(2).tolist(),
                mae_deg=round(float(np.degrees(np.abs(est - lab)).mean()), 2))


def gate(ag, cmin=0.8, bmax=10.0): return bool(ag.get("corr") and min(ag["corr"]) >= cmin and max(abs(b) for b in ag["bias_deg"]) <= bmax)


def jpg(patch_rgb): return cv2.imencode(".jpg", patch_rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def save_groups(path, groups):   # groups: {grp: (list of jpg bytes, (N,4) array, optional extra dict)}
    z = {}
    for g, v in groups.items():
        if not len(v[0]): continue
        z[g + "_jpg"] = np.array(v[0], dtype=object); z[g + "_y"] = np.asarray(v[1], np.float32)
        for k, a in (v[2] if len(v) > 2 else {}).items(): z[g + "_" + k] = np.asarray(a)
    np.savez(path, **z); return sum(len(v[0]) for v in groups.values())


def montage(patches, path, n=24):   # visual check, Kaggle output only (private) - never committed to git
    if not len(patches): return
    sel = [patches[i] for i in np.linspace(0, len(patches) - 1, min(n, len(patches))).astype(int)]
    rows = [np.concatenate(sel[i:i + 4] + [np.zeros_like(sel[0])] * (4 - len(sel[i:i + 4])), 1) for i in range(0, len(sel), 4)]
    cv2.imwrite(path, np.concatenate(rows, 0)[:, :, ::-1])


def drive(fid, out, tries=4):   # public Google Drive file (large-file confirm built in)
    for a in range(tries):
        try:
            with requests.get(f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t", stream=True, timeout=300) as r:
                r.raise_for_status()
                if "text/html" in r.headers.get("content-type", ""): raise RuntimeError("Drive returned HTML (quota / permission)")
                with open(out, "wb") as f:
                    for ch in r.iter_content(1 << 22): f.write(ch)
            return os.path.getsize(out)
        except Exception as e: print("drive retry", fid, a, e, flush=True); time.sleep(20)
    return 0


def stats(rows, key):
    v = np.array([r[key] for r in rows], float)
    return dict(median=round(float(np.median(v)), 1), p10=round(float(np.percentile(v, 10)), 1), p90=round(float(np.percentile(v, 90)), 1)) if len(v) else {}


def write_report(rep):
    json.dump(rep, open(f"{W}/report.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("REPORT", json.dumps(rep, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))[:4000], flush=True)


# ===== build_ava.py =====
"""AVA-256 (Meta Codec Avatars, CC BY-NC 4.0) -> pilot sample. Kaggle CPU kernel body.

Each capture has GAZ_g001..g009 segments: the subject holds gaze on one target camera per segment (target ids, e.g. 400349, are NOT
among the 80 released calibrated cameras -> no geometric label). g010 = head circles (moving head) -> skipped. Expression
words in the segment name (squint/blink/wink) -> eye-openness filter (EAR) drops closed / squinted frames.
So labels here are our estimator's (pseudo, LOOKS-type). The pilot checks what the data can still give: (1) same person, same head
pose, ~9 held gaze directions per camera = near-pairs; (2) estimator consistency inside a segment (subject holds gaze) vs spread
between segments. Gate: median within-segment std <= 3 deg, between-target spread >= 5 deg, face rate >= 0.9.
Only small range reads (remotezip) - one probe frame per camera to pick the 2 most frontal cameras, then GAZ frames only.
"""
subprocess.run("pip -q install remotezip pillow-avif-plugin", shell=True)
from remotezip import RemoteZip
from PIL import Image
try: import pillow_avif  # noqa: F401  (registers AVIF in PIL)
except ImportError: pass
B = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256/4TB/"
CAPS = os.environ.get("AVA_CAPS", "20230405--1635--AAN112,20230831--0814--ADL311").split(","); NCAM = int(os.environ.get("AVA_NCAM", "2")); EAR_MIN = float(os.environ.get("AVA_EAR", "0.18"))
rep = dict(dataset="AVA-256", captures=[c.split("--")[-1] for c in CAPS], licence="CC BY-NC 4.0", label="pseudo (our estimator) - no geometric gaze targets")
t0 = time.time(); rows = []; tried = 0
def rgb_of(data): return np.ascontiguousarray(np.array(Image.open(io.BytesIO(data)).convert("RGB")))
def K_of(cal, w, h):   # calibration is for the full-res sensor; the 4TB tier is downscaled (4096 -> w)
    Kf = np.array(cal["K"]).T; s = max(w, h) / 4096.; K = Kf.copy(); K[:2] *= s; K[2] = [0, 0, 1]; return K
for cap in CAPS:
    base = B + cap + "/decoder/"
    try:
        cal = {k["cameraId"]: k for k in requests.get(base + "camera_calibration.json", timeout=60).json()["KRT"]}
        fl = [l.split(",") for l in requests.get(base + "frame_list.csv", timeout=60).text.splitlines()[1:] if l]
    except Exception as e: rep.setdefault("errors", []).append(f"{cap}: {e}"); continue
    gaz = [(s, f) for s, f in fl if s.startswith("GAZ_") and "head_circles" not in s]
    probe = gaz[len(gaz) // 2][1]; score = {}
    for cid in sorted(cal):   # one frame per camera: keep frontal faces (small head pose) with big eyes
        try:
            with RemoteZip(base + f"image/cam{cid}.zip") as z:
                hv = set(z.namelist()); n = next((x for x in (f"cam{cid}/{int(probe):06d}.avif", f"cam{cid}/{int(probe)}.avif") if x in hv), None)
                if n is None: continue
                im = rgb_of(z.read(n))
        except Exception as e: continue
        q = normalise(im, K_of(cal[cid], im.shape[1], im.shape[0]))
        if q is not None: score[cid] = (float(np.degrees(np.hypot(*q["head"]))), q["eye_px"])
    pick = sorted(score, key=lambda c: score[c][0])[:NCAM]
    rep.setdefault("camera_pick", {})[cap.split("--")[-1]] = {c: dict(head_deg=round(score[c][0], 1), eye_px=round(score[c][1], 1)) for c in pick}
    rep.setdefault("probe_faces", {})[cap.split("--")[-1]] = f"{len(score)}/{len(cal)}"
    for cid in pick:
        with RemoteZip(base + f"image/cam{cid}.zip") as z:
            have = set(z.namelist())
            for s, f in gaz:
                n = next((x for x in (f"cam{cid}/{int(f):06d}.avif", f"cam{cid}/{int(f)}.avif") if x in have), None)
                if n is None: continue
                tried += 1; im = rgb_of(z.read(n)); q = normalise(im, K_of(cal[cid], im.shape[1], im.shape[0]))
                if q is None: continue
                rows.append(dict(pid=cap.split("--")[-1], cam=cid, seg=s[:8], **q))
        print("ava", cap, cid, len(rows), "/", tried, flush=True)
rep.update(people=len({r["pid"] for r in rows}), frames=len(rows), face_rate=round(len(rows) / max(tried, 1), 3), eye_px=stats(rows, "eye_px"))
if rows:
    keep = [r for r in rows if r["ear"] >= EAR_MIN]; rep["ear_dropped"] = len(rows) - len(keep); rep["frames_open_eyes"] = len(keep)
    E = estimate([r["patch"] for r in keep])
    within, meds = [], {}
    for key in sorted({(r["pid"], r["cam"], r["seg"]) for r in keep}):
        ii = [i for i, r in enumerate(keep) if (r["pid"], r["cam"], r["seg"]) == key]
        if len(ii) >= 3: within.append(float(np.degrees(np.hypot(*E[ii].std(0))))); meds.setdefault(key[:2], []).append(np.median(E[ii], 0))
    spread = [float(np.degrees(np.hypot(*np.std(v, 0)))) for v in meds.values() if len(v) >= 3]
    rep["within_segment_std_deg"] = dict(median=round(float(np.median(within)), 2), p90=round(float(np.percentile(within, 90)), 2)) if within else None
    rep["between_target_spread_deg"] = [round(x, 1) for x in spread]
    rep["est_range_deg"] = dict(pitch=np.degrees(np.percentile(E[:, 0], [5, 95])).round(1).tolist(), yaw=np.degrees(np.percentile(E[:, 1], [5, 95])).round(1).tolist())
    rep["near_camera_frames(est<4deg)"] = int((np.degrees(np.hypot(E[:, 0], E[:, 1])) < 4).sum())
    rep["gate_pass"] = bool(within and spread and np.median(within) <= 3 and min(spread) >= 5 and rep["face_rate"] >= 0.9)
    groups = {}
    for i, r in enumerate(keep): g = groups.setdefault("av" + r["pid"], ([], [])); g[0].append(jpg(r["patch"])); g[1].append([E[i, 0], E[i, 1], r["head"][0], r["head"][1]])
    rep["saved_frames"] = save_groups(f"{W}/ava_sample.npz", groups); montage([r["patch"] for r in keep], f"{W}/montage.jpg")
rep["runtime_s"] = round(time.time() - t0); write_report(rep)
