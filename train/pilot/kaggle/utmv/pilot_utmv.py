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


# ===== build_utmv.py =====
"""UT Multi-view Gaze (Sugano et al. CVPR'14; non-commercial scientific use, cite) -> pilot sample. Kaggle CPU kernel body.

Sample = zip 1 of 5 (s00-09, 3.8 GB) -> subjects UT_SUBJ (default s00,s01,s02) x 160 gaze targets x 8 cameras, raw images.
Fully calibrated: cparams/<cam>.txt = PMVS 3x4 P (world = camera 0), monitor.txt = monitor pose (t, R), gazedata.csv = target per
image in monitor coordinates. Label = exact geometry: target -> world -> camera, origin = our eye midpoint from PnP with the TRUE K.
Units/format of monitor.txt + gazedata.csv are parsed defensively and printed (first rows) so a unit mismatch is visible; the
estimator gate (corr >= 0.8, |bias| <= 10 deg) catches a wrong mapping.
"""
SUBJ = os.environ.get("UT_SUBJ", "s00,s01,s02").split(","); STEP = int(os.environ.get("UT_STEP", "1")); CAMS = [int(c) for c in os.environ.get("UT_CAMS", "0,1,2,3,4,5,6,7").split(",")]
ZIP = "1t2PFa_sYNJiLquNcAey3Pz5xRv6Wge2g"
rep = dict(dataset="UTMultiview", subjects=SUBJ, licence="non-commercial scientific use, cite Sugano et al. CVPR 2014")
t0 = time.time(); sz = drive(ZIP, f"{T}/ut.zip"); rep["zip_bytes"] = sz; rep["dl_s"] = round(time.time() - t0)
if not sz: rep["blocked"] = "Google Drive download failed"; write_report(rep); sys.exit(0)
zf = zipfile.ZipFile(f"{T}/ut.zip"); NL = zf.namelist(); rep["zip_entries"] = len(NL); rep["zip_head"] = NL[:12]
IDX = {}
for n in NL:   # zip root folder name is unknown -> index by the path from the subject folder on, with and without extension
    m = re.search(r"(s\d\d/.*)$", n)
    if m: IDX[m.group(1)] = n; IDX.setdefault(os.path.splitext(m.group(1))[0], n)
def find(key): return IDX.get(key)
def nums(txt): return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)]
rows, tried, fmt = [], 0, {}
for s in SUBJ:
    mon, gzd = find(f"{s}/raw/monitor.txt"), find(f"{s}/raw/gazedata.csv")
    if not mon or not gzd: rep.setdefault("missing", []).append(s); continue
    mt, gt = zf.read(mon).decode(errors="ignore"), zf.read(gzd).decode(errors="ignore")
    fmt[s] = dict(monitor_head=mt[:300], gaze_head=gt.splitlines()[:3])
    mv = nums(mt); tm, Rm = np.array(mv[:3]), np.array(mv[3:12]).reshape(3, 3)
    G = [nums(l) for l in gt.splitlines() if nums(l)]
    for i in range(0, 160, STEP):
        if i >= len(G): break
        gp = np.array((G[i] + [0, 0, 0])[:3]) if len(G[i]) <= 3 else np.array(G[i][-3:])   # x, y[, z] monitor coords (last 3 if an index column leads)
        tw = Rm @ gp + tm
        for c in CAMS:
            pf, imf = find(f"{s}/raw/img{i:03d}/cparams/{c:08d}.txt"), find(f"{s}/raw/img{i:03d}/images/{c:08d}")   # image key without extension
            if not pf or not imf: continue
            tried += 1; P = np.array(nums(zf.read(pf).decode(errors="ignore"))[-12:]).reshape(3, 4)
            K, Rc, Ch = cv2.decomposeProjectionMatrix(P)[:3]; K = K / K[2, 2]; C = (Ch[:3] / Ch[3]).ravel()
            im = cv2.imdecode(np.frombuffer(zf.read(imf), np.uint8), cv2.IMREAD_COLOR)
            if im is None: continue
            q = normalise(np.ascontiguousarray(im[:, :, ::-1]), K)
            if q is None: continue
            tc = Rc @ (tw - C)   # world -> this camera (mm)
            rows.append(dict(pid=s, img=i, cam=c, lab=label_from_target(tc, q), size=im.shape[:2], **q))
        if i % 20 == 0: print("ut", s, i, len(rows), "/", tried, flush=True)
rep["format_samples"] = fmt
rep.update(people=len({r["pid"] for r in rows}), frames=len(rows), face_rate=round(len(rows) / max(tried, 1), 3), eye_px=stats(rows, "eye_px"), image_size=list(rows[0]["size"]) if rows else None)
if rows:
    E = estimate([r["patch"] for r in rows]); lab = np.array([r["lab"] for r in rows])
    rep["label_range_deg"] = dict(pitch=np.degrees(np.percentile(lab[:, 0], [5, 95])).round(1).tolist(), yaw=np.degrees(np.percentile(lab[:, 1], [5, 95])).round(1).tolist())
    rep["agree_all"] = agreement(lab, E); rep["gate_pass"] = gate(rep["agree_all"])
    inr = np.hypot(lab[:, 0], lab[:, 1]) <= np.radians(25); rep["agree_within_25deg"] = agreement(lab[inr], E[inr])
    rep["per_camera"] = {c: agreement(lab[[r["cam"] == c for r in rows]], E[[r["cam"] == c for r in rows]]) for c in CAMS}
    rep["camera_look_frames(label<4deg)"] = int((np.degrees(np.hypot(lab[:, 0], lab[:, 1])) < 4).sum())
    groups = {}
    for i, r in enumerate(rows): g = groups.setdefault("ut" + r["pid"], ([], [])); g[0].append(jpg(r["patch"])); g[1].append([lab[i, 0], lab[i, 1], r["head"][0], r["head"][1]])
    rep["saved_frames"] = save_groups(f"{W}/utmv_sample.npz", groups); montage([r["patch"] for r in rows], f"{W}/montage.jpg")
rep["runtime_s"] = round(time.time() - t0); write_report(rep)
