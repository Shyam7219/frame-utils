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


# ===== train/personal/build_personal.py =====
"""Shyam-only personal data -> trainer npz (Kaggle CPU kernel body; train/pilot/pilot_common.py is inlined above by make_personal_kernels.py).

Input  : dataset eyelock-shyam-personal (bench/personal_record.py sessions): <session>/frames/*.jpg (1280x720 FaceTime HD, white screen)
         + labels.jsonl {f, t, seg, kind, dot, screen}; kind = cam | head_cam (looking INTO the lens) | dot | read | head_dot (screen) | down.
         Uploaded with --dir-mode zip: Kaggle may show <session>/ dirs or <session>.zip files; both handled.
Camera : same convention as the unified stress set (same Mac camera): f = 640 / tan(40 deg)  ->  K_hfov(1280, 720, 80)  (SP_HFOV).
Patch  : pilot_common.normalise = the FAZE two-eye 256x64 patch every other source uses (MediaPipe -> PnP -> focal 1300, 600 mm).
Labels : FAZE (pitch, yaw, head pitch, head yaw) radians, the trainer layout.
         cam/head_cam  = exact geometry: target = camera centre -> label_from_target([0,0,0]) = (0, 0) by construction.
         read/dot/head_dot/down = our TRAINING estimator (eyelock-gazenet gaze_best.pt; never a held-out judge) minus the session's
         estimator bias on its own cam frames (median est on cam frames should be 0). dot frames: replaced by a per-session linear fit
         est ~ dot position (denoised) when the fit correlates (|r| >= 0.5 per axis).
Pitch  : FAZE convention = looking DOWN is NEGATIVE pitch. The screen is below the camera, so read/dot frames must have est pitch <
         cam frames, and lower dots must give lower pitch (corr(dot_y, pitch) < 0). report.json["pitch_sign_check"] says
         "consistent" or "inverted" -> if inverted, fine-tune with PITCH_SIGN=-1 (train_resynth applies it to sp* labels only).
Drops  : no face; hand over the face (MediaPipe HandLandmarker box overlaps the face box, e.g. phone in 20261231-1354); blink (EAR < 0.12);
         eye size outlier (< 0.6 or > 1.6 x session median).
Split  : EVAL  (spev, never trained, never selected on) = every frame of SP_EVAL_SESS (default 20261230-2308 + 20261231-1401).
           Note: the last 30 % of 1401 (t > 95 s) has NO read frames (recording plan order), so the whole dim-light session is held out:
           it is also a different lighting condition = an honest test, and it is the session the local reading gate was tested on.
         VAL   (spva, checkpoint selection) = every 5th 10 s block (SP_VAL_FRAC 0.2) of SP_VAL_SESS (20261231-1354); SP_VAL_GAP 2 s each side dropped.
         TRAIN (sp)   = everything else.
Output (/kaggle/working, attach this kernel's output to the fine-tune kernel as kernel_sources):
  sp_personal.npz : groups sp<sess> (train) + spva<sess> (val): _jpg (JPEG bytes, BGR) + _y (N,4) + _t, _kind
  sp_pairs.npz    : groups spp<sess>: REAL pairs input (screen frame) -> target (that session's camera-look frame with the nearest head
                    pose, |head diff| < 6 deg, target estimator within 10 deg of the camera, target re-aligned by phase correlation,
                    shift <= 6 px): _jpg, _tjpg, _y, _ty  (train sessions only)
  spev_raw/<sess>.zip : raw eval frames shyam_eval scores (sel = read/cam/run), for accounts without the raw dataset
  spev.npz        : eval patches (spev<sess>; scoring reads the full frames itself, this is for inspection)
  report.json     : counts per session/kind, face rate, drops, estimator bias, pitch sign check, dot-fit quality, split sizes
  montage_*.jpg   : visual check (Kaggle output only, never committed)
"""
KIND_C = {"cam": 0, "head_cam": 1, "dot": 2, "read": 3, "head_dot": 4, "down": 5}
CAMK = ("cam", "head_cam"); SCREENK = ("dot", "read", "head_dot")
HF = float(os.environ.get("SP_HFOV", "80")); SP_MAX = int(os.environ.get("SP_MAX", "0"))   # SP_MAX>0: frames per session (smoke)
EVAL_SESS = set(x for x in os.environ.get("SP_EVAL_SESS", "20261230-2308,20261231-1401").split(",") if x)
VAL_SESS, VAL_FRAC = os.environ.get("SP_VAL_SESS", "20261231-1354"), float(os.environ.get("SP_VAL_FRAC", "0.2"))
VAL_GAP = float(os.environ.get("SP_VAL_GAP", "2"))   # s of frames next to each val block dropped from train (15 fps neighbours = leakage)
HEAD_TOL, MAXSHIFT, MAXTDEV = math.radians(6), 6.0, 10.0
rep = dict(dataset="eyelock-shyam-personal", hfov=HF, eval_sessions=sorted(EVAL_SESS), val=dict(session=VAL_SESS, frac=VAL_FRAC))
t0 = time.time()


def sessions():
    roots = [os.environ["SP_RAW"]] if os.environ.get("SP_RAW") else ["/kaggle/input"]
    L = [l for r in roots for l in glob.glob(f"{r}/**/labels.jsonl", recursive=True)]
    if not any(re.search(r"20\d{6}-\d{4}", l) for l in L):   # dir-mode zip upload not auto-extracted: unzip <session>.zip
        for z in sorted(glob.glob("/kaggle/input/**/2026*.zip", recursive=True)):
            d = f"{T}/sp_raw/{os.path.basename(z)[:-4]}"
            if not os.path.exists(d): zipfile.ZipFile(z).extractall(d)
        L += glob.glob(f"{T}/sp_raw/**/labels.jsonl", recursive=True)
    S = {}
    skip = set(x for x in os.environ.get("SP_SKIP", "20261231-1351").split(",") if x)   # 1351 = 32-frame aborted run (cam only)
    for l in sorted(L):
        m = re.search(r"(20\d{6}-\d{4})", l)
        if m and m.group(1) not in S and m.group(1) not in skip: S[m.group(1)] = os.path.dirname(l)
    return S


HANDS = None
try:
    if not os.path.exists(f"{T}/hand.task"):
        _r = requests.get("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", timeout=120); _r.raise_for_status()
        open(f"{T}/hand.task", "wb").write(_r.content)
    HANDS = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=f"{T}/hand.task"), running_mode=vision.RunningMode.IMAGE, num_hands=2))
except Exception as e:
    rep["hand_check"] = f"disabled: {e}"


def hand_on_face(rgb, face_box):
    if HANDS is None: return False
    r = HANDS.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))); H, Wd = rgb.shape[:2]
    x0, y0, x1, y1 = face_box
    for h in (r.hand_landmarks or []):
        p = np.array([[q.x * Wd, q.y * H] for q in h]); a0, b0 = p.min(0); a1, b1 = p.max(0)
        if a0 < x1 and a1 > x0 and b0 < y1 and b1 > y0: return True
    return False


S = sessions(); rep["sessions_found"] = sorted(S); rows = []; drop = {}
if not S: rep["blocked"] = "no labels.jsonl / session zip found under /kaggle/input"; write_report(rep); sys.exit(0)
for sess, d in sorted(S.items()):
    lab = [json.loads(l) for l in open(f"{d}/labels.jsonl")]
    if SP_MAX: lab = [lab[i] for i in np.linspace(0, len(lab) - 1, min(SP_MAX, len(lab))).astype(int)]
    dr = drop.setdefault(sess, dict(tried=0, no_face=0, hand=0, blink=0, eye_size=0)); srow = []
    for r in lab:
        dr["tried"] += 1; im = cv2.imread(f"{d}/frames/{r['f']}")
        if im is None: dr["no_face"] += 1; continue
        rgb = np.ascontiguousarray(im[:, :, ::-1]); h, w = rgb.shape[:2]; K = K_hfov(w, h, HF); q = normalise(rgb, K)
        if q is None: dr["no_face"] += 1; continue
        fb = LMK.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks[0]
        fp = np.array([[z.x * w, z.y * h] for z in fb]); face_box = (*fp.min(0), *fp.max(0))
        if hand_on_face(rgb, face_box): dr["hand"] += 1; continue
        if q["ear"] < 0.12: dr["blink"] += 1; continue
        srow.append(dict(sess=sess, f=r["f"], t=float(r["t"]), seg=int(r["seg"]), kind=r["kind"], dot=r.get("dot"), **q))
    if srow:
        med = np.median([x["eye_px"] for x in srow]); keep = [x for x in srow if 0.6 * med <= x["eye_px"] <= 1.6 * med]
        dr["eye_size"] = len(srow) - len(keep); rows += keep
    dr["kept"] = len([x for x in rows if x["sess"] == sess]); print("session", sess, dr, f"{time.time() - t0:.0f}s", flush=True)
rep["drops"] = drop; rep["face_rate"] = {s: round(1 - v["no_face"] / max(1, v["tried"]), 3) for s, v in drop.items()}
if not rows: rep["blocked"] = "no usable frames"; write_report(rep); sys.exit(0)

E = estimate([r["patch"] for r in rows]); lab = np.zeros((len(rows), 2), np.float32)
rep["estimator_bias_deg"] = {}; rep["dot_fit"] = {}; pchk = {}
for sess in sorted({r["sess"] for r in rows}):
    I = np.array([i for i, r in enumerate(rows) if r["sess"] == sess]); kinds = np.array([rows[i]["kind"] for i in I])
    C = I[np.isin(kinds, CAMK)]; O = I[~np.isin(kinds, CAMK)]
    bias = np.median(E[C], 0) if len(C) else np.zeros(2, np.float32); rep["estimator_bias_deg"][sess] = dict(n_cam=int(len(C)), bias=np.degrees(bias).round(2).tolist())
    for i in C: lab[i] = label_from_target(np.zeros(3), rows[i])
    lab[O] = E[O] - bias
    D = np.array([i for i in O if rows[i]["kind"] == "dot" and rows[i]["dot"] is not None])
    if len(D) >= 12:   # per-session linear map screen position -> gaze (denoises the dot labels)
        P = np.array([rows[i]["dot"] for i in D], float); fit = {}
        for ax, col in ((0, 1), (1, 0)):   # pitch ~ dot y, yaw ~ dot x
            r_ = float(np.corrcoef(P[:, col], lab[D, ax])[0, 1]); c = np.polyfit(P[:, col], lab[D, ax], 1); fit[("pitch", "yaw")[ax]] = dict(r=round(r_, 3), slope_deg=round(float(np.degrees(c[0])), 2))
            if abs(r_) >= 0.5: lab[D, ax] = np.polyval(c, P[:, col])
        rep["dot_fit"][sess] = fit
        pchk[sess] = dict(corr_doty_pitch=fit["pitch"]["r"])
    S_ = np.array([i for i in O if rows[i]["kind"] in SCREENK])
    if len(S_) and len(C): pchk.setdefault(sess, {})["screen_minus_cam_pitch_deg"] = round(float(np.degrees(np.median(E[S_, 0]) - np.median(E[C, 0]))), 2)
v = [x.get("screen_minus_cam_pitch_deg") for x in pchk.values() if x.get("screen_minus_cam_pitch_deg") is not None]
cdy = [x.get("corr_doty_pitch") for x in pchk.values() if x.get("corr_doty_pitch") is not None]
rep["pitch_sign_check"] = dict(per_session=pchk, verdict=("consistent" if (v and np.median(v) < 0 and (not cdy or np.median(cdy) < 0)) else
                                                           "inverted" if (v and np.median(v) > 0 and (not cdy or np.median(cdy) > 0)) else "unclear"),
                               rule="FAZE: looking down = negative pitch; screen is below the camera -> screen-minus-cam < 0 and corr(dot_y, pitch) < 0")
Y = np.array([[lab[i, 0], lab[i, 1], r["head"][0], r["head"][1]] for i, r in enumerate(rows)], np.float32)

tmax = {s: max(r["t"] for r in rows if r["sess"] == s) for s in {r["sess"] for r in rows}}
def split(r):
    if r["sess"] in EVAL_SESS: return "spev"
    if r["sess"] != VAL_SESS: return "sp"
    # interleaved 10 s blocks (every 5th = val): the recording plan puts all read frames in the first ~70 %, so a time-tail val split
    # had 0 read frames (checked: last 20 % of 1354 = cam/dot/head_dot/down only). Frames < VAL_GAP s from a val block edge are dropped.
    B = 10.0; b = int(r["t"] // B); per = max(2, round(1 / VAL_FRAC))
    if b % per == per - 1: return "spva"
    if (b + 1) % per == per - 1 and r["t"] > (b + 1) * B - VAL_GAP: return "gap"
    if b % per == 0 and b > 0 and r["t"] < b * B + VAL_GAP: return "gap"
    return "sp"
groups, ev = {}, {}
rep["val_gap_dropped"] = sum(split(r) == "gap" for r in rows)
for i, r in enumerate(rows):
    if split(r) == "gap": continue
    g = split(r) + r["sess"].replace("-", ""); tgt = ev if g.startswith("spev") else groups
    G = tgt.setdefault(g, ([], [], dict(t=[], kind=[])))
    G[0].append(jpg(r["patch"])); G[1].append(Y[i]); G[2]["t"].append(r["t"]); G[2]["kind"].append(KIND_C[r["kind"]])
rep["split"] = {g: dict(n=len(v[0]), kinds={k: int((np.array(v[2]["kind"]) == c).sum()) for k, c in KIND_C.items()}) for g, v in {**groups, **ev}.items()}
rep["saved_train_val"] = save_groups(f"{W}/sp_personal.npz", groups); rep["saved_eval"] = save_groups(f"{W}/spev.npz", ev)


def align(a, b):   # shift b onto a (global translation, same as train_resynth._align)
    g = lambda x: cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(g(a), g(b), cv2.createHanningWindow((256, 64), cv2.CV_32F))
    return cv2.warpAffine(b, np.float32([[1, 0, -dx], [0, 1, -dy]]), (256, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), float(np.hypot(dx, dy))
pairs, pst = {}, dict(kept=0, no_head_match=0, shift=0, tdev=0)
for sess in sorted({r["sess"] for r in rows}):
    I = [i for i, r in enumerate(rows) if r["sess"] == sess and split(r) == "sp"]
    C = np.array([i for i in I if rows[i]["kind"] in CAMK], int)
    if not len(C): continue
    dev = np.degrees(np.hypot(*(E[C] - np.median(E[C], 0)).T))   # cam frames where he did not really look into the lens
    Ct = C[dev < MAXTDEV]; pst["tdev"] += len(C) - len(Ct)
    if not len(Ct): continue
    HC = np.array([rows[i]["head"] for i in Ct])
    for i in I:
        if rows[i]["kind"] not in SCREENK: continue
        hd = np.abs(HC - rows[i]["head"]).max(1); k = int(np.argmin(hd))
        if hd[k] >= HEAD_TOL: pst["no_head_match"] += 1; continue
        j = int(Ct[k]); bb, sh_ = align(rows[i]["patch"], rows[j]["patch"])
        if sh_ > MAXSHIFT: pst["shift"] += 1; continue
        G = pairs.setdefault("spp" + sess.replace("-", ""), ([], [], dict(tjpg=[], ty=[])))
        G[0].append(jpg(rows[i]["patch"])); G[1].append(Y[i]); G[2]["tjpg"].append(jpg(bb)); G[2]["ty"].append(Y[j]); pst["kept"] += 1
z = {}
for g, v in pairs.items():
    z[g + "_jpg"] = np.array(v[0], dtype=object); z[g + "_y"] = np.asarray(v[1], np.float32)
    z[g + "_tjpg"] = np.array(v[2]["tjpg"], dtype=object); z[g + "_ty"] = np.asarray(v[2]["ty"], np.float32)
if z: np.savez(f"{W}/sp_pairs.npz", **z)
rep["pairs"] = pst
for k in ("read", "cam"):
    montage([r["patch"] for r in rows if r["kind"] == k], f"{W}/montage_{k}.jpg")

# spev_raw: the exact eval-frame subset bench/unified/shyam_eval.py scores (same select() rule, N = SCORE_SHYAM_N 160), as <sess>.zip
# (labels.jsonl with r["sel"] + frames/) so accounts without the raw eyelock-shyam-personal dataset (acc1/acc4) score identical frames.
N_EV = int(os.environ.get("SCORE_SHYAM_N", "160")); ev_items = []
for sess, d in sorted(S.items()):
    if sess not in EVAL_SESS: continue
    for r in (json.loads(l) for l in open(f"{d}/labels.jsonl")): ev_items.append(dict(r, sess=sess, _d=d))
pick = lambda L, n: [L[i] for i in np.linspace(0, len(L) - 1, min(n, len(L))).astype(int)] if L else []
sel = {}
RS = {x["sess"] for x in ev_items if x["kind"] == "read"}   # cam only from sessions with read frames: else detector learns session/lighting
for k, L in (("read", pick([x for x in ev_items if x["kind"] == "read"], N_EV)), ("cam", pick([x for x in ev_items if x["kind"] in CAMK and x["sess"] in RS], N_EV))):
    for x in L: sel.setdefault((x["sess"], x["f"]), []).append(k)
runs, cur = [], []
for x in sorted([x for x in ev_items if x["kind"] == "read"], key=lambda z: (z["sess"], float(z["t"]))):
    if cur and (x["sess"] != cur[-1]["sess"] or float(x["t"]) - float(cur[-1]["t"]) > 0.15): runs.append(cur); cur = []
    cur.append(x)
if cur: runs.append(cur)
for x in (max(runs, key=len)[:60] if runs else []): sel.setdefault((x["sess"], x["f"]), []).append("run")
os.makedirs(f"{W}/spev_raw", exist_ok=True); rep["spev_raw"] = {}
for sess in sorted({x["sess"] for x in ev_items}):
    X = [x for x in ev_items if x["sess"] == sess and (sess, x["f"]) in sel]
    with zipfile.ZipFile(f"{W}/spev_raw/{sess}.zip", "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("labels.jsonl", "".join(json.dumps({**{k: v for k, v in x.items() if k not in ("_d", "sess")}, "sel": sel[(sess, x["f"])]}) + "\n" for x in X))
        for x in X:
            if os.path.exists(f"{x['_d']}/frames/{x['f']}"): zf.write(f"{x['_d']}/frames/{x['f']}", f"frames/{x['f']}")
    rep["spev_raw"][sess] = {k: sum(k in sel[(sess, x["f"])] for x in X) for k in ("read", "cam", "run")}
rep["runtime_s"] = round(time.time() - t0); write_report(rep)
