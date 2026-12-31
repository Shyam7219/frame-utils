"""Evaluation sets for the unified scorecard. Each set yields samples; input-side work (pose, landmarks, judge readings on the
unedited frames, look stats) is cached once per set in logs/unified/cache/ so each candidate run only pays for its own edits.

Sets
  mpii   MPIIFaceGaze held-out people (default p11,p12,p13,p14; r11/r12 never train on them: p11/p12 = VAL, p13/p14 = LAB).
         test = PER frames per person (np.linspace over the file list, same sampling as bench/ours_bench.py).
         camref = that person's REAL camera-look frames (true gaze < 3 deg from the camera, not in test), even -> calib, odd -> ref.
  shyam  logs/lp_truth/crops.npz (Shyam, 512 GazeNeRF crops). test = 40 dots1 frames (ks12 flag = the 12 LP/GeoWarp frames);
         camref = 68 camera-look frames (calib = ref = all of them: the LP / GeoWarp protocol).
  video  logs/lp_truth/video.npz: 60 consecutive reading frames (temporal: flicker, judge jitter). Ref = shyam camera frames.
  stress logs/stress_test/raw.mp4 (head-motion recording): 4 clips x NCLIP consecutive frames (read_still, read_turns,
         read_nods, fast_shake); camref = 'camera' segment frames (even calib, odd ref). Pose: MediaPipe + PnP, f = W/2/tan40.
  sj40   data_raw/sjtest: 40 unseen SaccadeJS webcam people x 4 frames, no labels (absolute eye-contact only).
"""
import os, glob, json, math, pickle
import numpy as np, cv2, h5py
from core import *

MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
        168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]   # = eyelock_ours.MP68
ANCHORS = FACE3D[:13]                                                                          # = eyelock_ours.ANCHORS
POSE_IDX = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45]
KS = [0, 4, 7, 8, 12, 15, 16, 20, 23, 32, 36, 39]   # the 12 dots1 frames of lp_truth.py / GeoWarp step2
STRESS_CLIPS = {"read_still": 100, "read_turns": 300, "read_nods": 470, "fast_shake": 620}
CROP_JUDGED = ("shyam", "video", "stress")          # judged on the 512 crop (LP / GeoWarp protocol); others on the full frame + pose
JUDGES = {"mpii": ("sted", "eth", "l2cs"), "sj40": ("sted", "eth", "l2cs"), "shyam": ("eth", "l2cs"), "video": ("eth", "l2cs"), "stress": ("eth", "l2cs")}

_LM = {}


def lmk(rgb):
    if "L" not in _LM:
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        _LM["mp"] = mp; _LM["L"] = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=os.path.join(BD, "face_landmarker.task")), running_mode=vision.RunningMode.IMAGE, num_faces=1))
    mp = _LM["mp"]; r = _LM["L"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not r.face_landmarks: return None
    H, W = rgb.shape[:2]; return np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float64)


def pnp(p, K):
    ok, rv, tv = cv2.solvePnP(ANCHORS, p[MP68][POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    return (rv, tv) if ok else (None, None)


def Kf(W, H, f): return np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])


# ---------------------------------------------------------------- raw sample lists (id, pid, kind, loader)
def _mpii_list(pids, per):
    sup = h5py.File(os.path.join(BD, "MPIIFaceGaze_supplementary.h5"), "r"); S = []
    for pid in pids:
        g = sup[pid]; n = g["file_name"].shape[0]; gts = []
        for i in range(n):
            rv, tv = g["head_pose"][i, :3].reshape(3, 1), g["head_pose"][i, 3:].reshape(3, 1)
            _, Rf, _, go = normaliser(rv, tv, np.eye(3), "face", 500, (128, 128))   # rotation does not depend on K
            v = g["3d_gaze_target"][i] - go; gts.append(cam_gaze_to_norm(v / np.linalg.norm(v), Rf))
        gts = np.array(gts); test = list(np.linspace(0, n - 1, per).astype(int))
        pool = [i for i in np.where(np.hypot(*gts.T) < 3.0)[0] if i not in set(test)]
        pool = [pool[k] for k in np.linspace(0, len(pool) - 1, min(40, len(pool))).astype(int)]
        for kind, idx in (("test", test), ("calib", pool[0::2]), ("ref", pool[1::2])):
            for i in idx:
                S.append(dict(id=f"mpii/{pid}/{int(i)}", pid=pid, kind=kind, src=("mpii", pid, int(i))))
    return S


def _load_mpii(pid, i, _h=[]):
    if not _h: _h.append(h5py.File(os.path.join(BD, "MPIIFaceGaze_supplementary.h5"), "r"))
    g = _h[0][pid]; img = cv2.imread(os.path.join(BD, "MPIIFaceGaze", g["file_name"][i].decode()))
    fx, fy, cx, cy = g["camera_parameters"][i]; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    rgb = cv2.undistort(img, K, g["distortion_parameters"][i])[:, :, ::-1].copy()
    rv, tv = g["head_pose"][i, :3].reshape(3, 1), g["head_pose"][i, 3:].reshape(3, 1)
    _, Rf, _, go = normaliser(rv, tv, K, "face", 500, (128, 128)); v = g["3d_gaze_target"][i] - go
    return rgb, K, rv, tv, cam_gaze_to_norm(v / np.linalg.norm(v), Rf)


_T = {}


def _npz(path):
    if path not in _T: _T[path] = np.load(path, allow_pickle=True)
    return _T[path]


def _dec(b): return cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), 1), cv2.COLOR_BGR2RGB)


_VID = {}


def _stress_frames():
    if "F" not in _VID:
        cap = cv2.VideoCapture(os.path.join(ROOT, "logs", "stress_test", "raw.mp4")); F = []
        while True:
            ok, f = cap.read()
            if not ok: break
            F.append(f)
        _VID["F"] = F
    return _VID["F"]


def sample_list(name, pids=("p11", "p12", "p13", "p14"), per=100, nclip=45):
    if name == "mpii": return _mpii_list(pids, per)
    if name == "shyam":
        T = _npz(os.path.join(ROOT, "logs", "lp_truth", "crops.npz")); S = []
        for i, sg in enumerate(T["seg"]):
            if sg == "dots1": S.append(dict(id=f"shyam/{i}", pid="shyam", kind="test", src=("shyam", i), ks12=int(T["dot"][i]) in KS))
            elif sg.startswith("camera"):
                S.append(dict(id=f"shyam/{i}/c", pid="shyam", kind="calib", src=("shyam", i))); S.append(dict(id=f"shyam/{i}", pid="shyam", kind="ref", src=("shyam", i)))
        return S
    if name == "video":
        V = _npz(os.path.join(ROOT, "logs", "lp_truth", "video.npz"))
        return [dict(id=f"video/{int(f)}", pid="shyam", kind="test", src=("video", n), seq="reading", t=n / 19.4) for n, f in enumerate(V["frame"])]
    if name == "stress":
        S = []; seg = json.load(open(os.path.join(ROOT, "logs", "stress_test", "segments.json")))["seg"]; fps = 22.238
        for c, a in STRESS_CLIPS.items():
            S += [dict(id=f"stress/{f}", pid="shyam_stress", kind="test", src=("stress", f), seq=c, t=f / fps) for f in range(a, a + nclip)]
        cam = list(range(seg["camera"][0] + 10, seg["camera"][1], 2))
        S += [dict(id=f"stress/{f}", pid="shyam_stress", kind="calib" if k % 2 == 0 else "ref", src=("stress", f)) for k, f in enumerate(cam)]
        return S
    if name == "sj40":
        return [dict(id=f"sj40/{os.path.basename(f)}", pid=os.path.basename(f).split("_")[0], kind="test", src=("sj40", f))
                for f in sorted(glob.glob(os.path.join(ROOT, "data_raw", "sjtest", "*.jpg")))]
    raise ValueError(name)


# ---------------------------------------------------------------- per-sample preparation (cached)
def load(s, cache_entry=None):
    """Returns dict(full, K, rv, tv, gt, Wc, crop(or None), lmk512) - the unedited frame and its geometry."""
    kind = s["src"][0]; ce = cache_entry or {}
    if kind == "mpii":
        full, K, rv, tv, gt = _load_mpii(s["src"][1], s["src"][2]); return dict(full=full, K=K, rv=rv, tv=tv, gt=gt, Wc=W_crop512(rv, tv, K))
    if kind == "shyam":
        T = _npz(os.path.join(ROOT, "logs", "lp_truth", "crops.npz")); full = _dec(T["jpg"][s["src"][1]]); K = Kf(512, 512, 1400.)
        P = ce.get("lmk512")
        if P is None: P = np.load(os.path.join(ROOT, "logs", "geowarp", "obs_cache.npz"))["P"][s["src"][1]]   # MediaPipe on the crop (GeoWarp's cache)
        rv, tv = ce.get("pose", pnp(P, K)); return dict(full=full, K=K, rv=rv, tv=tv, gt=None, Wc=np.eye(3), crop=full, lmk512=P)
    if kind == "video":
        V = _npz(os.path.join(ROOT, "logs", "lp_truth", "video.npz")); n = s["src"][1]
        full = _dec(V["raw"][n]); crop = _dec(V["crop"][n]); K = Kf(full.shape[1], full.shape[0], full.shape[1] / 2 / math.tan(math.radians(40)))
        if "pose" in ce: rv, tv = ce["pose"]
        else: rv, tv = pnp(lmk(full), K)
        return dict(full=full, K=K, rv=rv, tv=tv, gt=None, Wc=V["W"][n], crop=crop, lmk512=ce.get("lmk512"))
    if kind == "stress":
        full = np.ascontiguousarray(_stress_frames()[s["src"][1]][:, :, ::-1]); K = Kf(1280, 720, 640 / math.tan(math.radians(40)))
        if "pose" in ce: rv, tv = ce["pose"]
        else:
            p = lmk(full); rv, tv = pnp(p, K) if p is not None else (None, None)
        d = dict(full=full, K=K, rv=rv, tv=tv, gt=None, lmk512=ce.get("lmk512"))
        if rv is not None: d["Wc"] = W_crop512(rv, tv, K); d["crop"] = cv2.warpPerspective(full, d["Wc"], (512, 512))
        return d
    if kind == "sj40":
        full = cv2.imread(s["src"][1])[:, :, ::-1].copy(); H, W = full.shape[:2]; K = Kf(W, H, 0.85 * W)
        if "pose" in ce: rv, tv = ce["pose"]
        else:
            p = lmk(full); rv, tv = pnp(p, K) if p is not None else (None, None)
        d = dict(full=full, K=K, rv=rv, tv=tv, gt=None)
        if rv is not None: d["Wc"] = W_crop512(rv, tv, K)
        return d


def eye_geom(d):
    We = W_eye256(d["rv"], d["tv"], d["K"]); mask = eye_mask(We, d["rv"], d["tv"], d["K"], (256, 64))
    _, Rf, _, _ = normaliser(d["rv"], d["tv"], d["K"], "face", 500, (128, 128)); _, Re, _, _ = normaliser(d["rv"], d["tv"], d["K"], "eyes", 1300, (256, 64))
    tgt_e = cam_gaze_to_norm(norm_to_cam_gaze(np.zeros(2), Rf), Re)
    gt_e = None if d.get("gt") is None else cam_gaze_to_norm(norm_to_cam_gaze(d["gt"], Rf), Re)
    return We, mask, tgt_e, gt_e


def crop_of(d):
    if d.get("crop") is None and d.get("Wc") is not None: d["crop"] = cv2.warpPerspective(d["full"], d["Wc"], (512, 512))
    return d.get("crop")


def read_judges(set_name, full, crop, d):
    J = {}
    if set_name in CROP_JUDGED: J["eth"], J["l2cs"] = judge_eth_crop(crop), judge_l2cs_crop(crop)
    else:
        J["sted"] = judge_sted(full, d["rv"], d["tv"], d["K"]); J["eth"] = judge_eth(full, d["rv"], d["tv"], d["K"])
        J["l2cs"] = judge_l2cs(full, d["rv"], d["tv"], d["K"])
    return {k: np.asarray(v, float) for k, v in J.items()}


def build_cache(set_name, **kw):
    key = f"{set_name}_" + "_".join(f"{k}{'-'.join(v) if isinstance(v, (list, tuple)) else v}" for k, v in sorted(kw.items()))
    path = os.path.join(CACHE, key + ".pkl")
    if os.path.exists(path): return pickle.load(open(path, "rb"))
    S = sample_list(set_name, **kw); C = {}
    for n, s in enumerate(S):
        if s["id"] in C: continue
        d = load(s); e = dict()
        if d.get("rv") is None: C[s["id"]] = None; continue
        e["pose"] = (d["rv"], d["tv"]); e["gt"] = d.get("gt")
        crop = crop_of(d)
        if crop is not None and d.get("lmk512") is None: d["lmk512"] = lmk(crop)
        e["lmk512"] = d.get("lmk512")
        We, mask, _, _ = eye_geom(d)
        e["judge_in"] = read_judges(set_name, d["full"], crop, d)
        e["look_in"] = look_stats(cv2.warpPerspective(d["full"], We, (256, 64)), mask)
        C[s["id"]] = e
        if n % 50 == 0: print(f"  cache {set_name}: {n}/{len(S)}", flush=True)
    out = dict(samples=S, entries=C); pickle.dump(out, open(path, "wb")); return out
