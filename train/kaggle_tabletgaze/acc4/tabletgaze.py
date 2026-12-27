import numpy as np
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334, 293, 301, 168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
POSE_IDX = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45]
ANCHORS = np.array([[0.058, -7.607, -15.698], [-0.104, 8.648, -22.131], [-0.245, 23.375, -31.46], [-0.377, 35.094, -36.403], [-12.362, 46.712, -14.983], [-7.142, 49.088, -18.295], [-0.204, 50.279, -19.509], [6.81, 49.12, -18.351], [12.066, 46.734, -15.024], [-46.256, -1.648, 2.872], [-19.015, 1.53, -3.102], [19.168, 1.497, -2.837], [46.102, -1.379, 3.066]])

"""TabletGaze (Rice, 51 people, public Box link) -> FAZE two-eye patches 256x64 + labels (mydots.npz format). CPU only."""
import os, re, sys, math, json, subprocess, time, numpy as np, cv2, scipy.io as sio, requests
try: import mediapipe
except ImportError: subprocess.run("pip -q install 'mediapipe>=0.10.30'", shell=True)
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
SUBJ = [int(s) for s in os.environ.get("SUBJ", "8,9,10,11,12,13,14,15,16,17,18,19,20,21").split(",") if s.strip()]; LIMIT = int(os.environ.get("LIMIT_VIDEOS", "99")); KMAX = int(os.environ.get("KMAX", "35"))
SH = "nvc48slwmrtrmnmnpmg1l0pyp5f7pbow"; BOX = "https://rice.app.box.com"; T = os.environ.get("TG_T", "/kaggle/temp"); W = os.environ.get("TG_W", "/kaggle/working"); os.makedirs(T, exist_ok=True)
FOLDERS = {51: 7578010693, 50: 7577960565, 49: 7577884153, 48: 7577823861, 47: 7577759741, 46: 7577696021, 45: 7577600405, 44: 7577538429, 43: 7577472365, 42: 7577397361, 41: 7577329637, 40: 7577242461, 39: 7577166897, 38: 7577084601, 37: 7577012905, 36: 7576938265, 35: 7576870737, 34: 7576813845, 33: 7576755737, 32: 7576688261, 31: 7576600365, 30: 7576525445, 29: 7576462781, 28: 7576387761, 27: 7576308245, 26: 7576212505, 25: 7576131369, 24: 7576040769, 23: 7575946345, 22: 7575854665, 21: 7575785053, 20: 7575719289, 19: 7575642241, 18: 7575560221, 17: 7575479253, 16: 7575396661, 15: 7575321253, 14: 7575253469, 13: 7575174965, 12: 7575107849, 11: 7575052689, 10: 7574993321, 9: 7574911693, 8: 7574835449, 7: 7574744749, 6: 7574677833, 5: 7574603589, 4: 7574553645, 3: 7574487221, 2: 7573224905, 1: 7573094321}
def dl(fid, out):
    for a in range(5):
        try:
            with requests.get(f"{BOX}/index.php?rm=box_download_shared_file&shared_name={SH}&file_id={fid}", stream=True, timeout=120) as r:
                r.raise_for_status(); open(out, "wb").write(r.content); return True
        except Exception as e: print("dl retry", fid, e, flush=True); time.sleep(10)
    return False
def files(folder):
    h = requests.get(f"{BOX}/s/{SH}/folder/{folder}", timeout=60).text
    return re.findall(r'"typedID":"(f_[0-9]+)","type":"file","id":[0-9]+,"name":"([^"]+)"', h) or [(m[0], m[1]) for m in re.findall(r'"typedID":"(f_[0-9]+)"[^}]{0,200}?"name":"([^"]+)"', h)]
dl("f_62234377821", f"{T}/gazePts.mat"); dl("f_62234379769", f"{T}/startTime.mat")
G = sio.loadmat(f"{T}/gazePts.mat")["gazePts"][0, 0]; YH, YV = G["Y_h_reg"].ravel(), G["Y_v_reg"].ravel(); ST = sio.loadmat(f"{T}/startTime.mat")["startTime"]
if not os.path.exists(f"{T}/lm.task"): subprocess.run(f"wget -q -O {T}/lm.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", shell=True, check=True)
lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=f"{T}/lm.task"), running_mode=vision.RunningMode.IMAGE, num_faces=1))
SCREEN_W, BEZEL, HFOV = 22.62, 0.8, 70.0   # cm, cm (camera above top screen edge), deg (assumed)
def pitchyaw(v): v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])], np.float32)
def patch(rgb, f):
    H, Wd = rgb.shape[:2]; r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not r.face_landmarks: return None
    p = np.array([[q.x * Wd, q.y * H] for q in r.face_landmarks[0]], np.float32); p68 = p[MP68]
    fpx = (Wd / 2.) / math.tan(math.radians(HFOV / 2)); K = np.array([[fpx, 0, Wd / 2.], [0, fpx, H / 2.], [0, 0, 1.]])
    ok, rvec, tvec = cv2.solvePnP(ANCHORS, p68[POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok: return None
    Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
    fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    Rn = np.stack([right, down, fwd]); Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(K)
    return cv2.warpPerspective(rgb, Wn, (256, 64)), Rn, Rh, g_o, d, (p[468] - (p[33] + p[133]) / 2) / max(np.linalg.norm(p[133] - p[33]), 1e-3)
stats = []
for sid in SUBJ:
    out = f"{W}/tabletgaze_{sid:02d}.npz"
    if os.path.exists(out): continue
    X, Y = [], []
    for fid, name in files(FOLDERS[sid])[:LIMIT]:
        m = re.match(r"(\d+)_(\d+)_(\d+)\.mp4", name)
        if not m: continue
        _, tr, po = map(int, m.groups())
        if not (1 <= tr <= 4 and 1 <= po <= 4): print("skip extra video", name, flush=True); continue
        st = float(ST[sid - 1, tr - 1, po - 1]); vp = f"{T}/v.mp4"
        if not dl(fid, vp): continue
        cap = cv2.VideoCapture(vp); fps = cap.get(cv2.CAP_PROP_FPS) or 30; n = cap.get(cv2.CAP_PROP_FRAME_COUNT); dur = n / fps
        D = (dur - st) / 35.; 
        if not (1.5 < D < 6): print("odd dot duration", name, dur, st, D, flush=True); D = min(max(D, 1.5), 6)
        for k in range(KMAX):
            tgt = np.array([-(YH[k] - SCREEN_W / 2) * 10, (BEZEL + YV[k]) * 10, 0.])
            for frac in (0.45, 0.65, 0.85):
                cap.set(cv2.CAP_PROP_POS_MSEC, (st + (k + frac) * D) * 1000); ok, fr = cap.read()
                if not ok: continue
                rgb = fr[:, :, ::-1]; r = patch(rgb, fps)
                if r is None: continue
                pt, Rn, Rh, g_o, d, iris = r; g = tgt - g_o; g /= np.linalg.norm(g); hm = Rn @ Rh
                y = np.concatenate([pitchyaw(-(Rn @ g)), [math.asin(np.clip(hm[1, 2], -1, 1)), math.atan2(hm[0, 2], hm[2, 2])]]).astype(np.float32)
                X.append(cv2.imencode(".jpg", pt[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()); Y.append(y); stats.append([y[0], y[1], iris[0], iris[1], d])
        cap.release(); os.remove(vp); print(f"subj {sid} {name}: D={D:.2f}s total {len(X)}", flush=True)
    if X: np.savez(out, **{f"tg{sid:02d}_jpg": np.array(X, dtype=object), f"tg{sid:02d}_y": np.stack(Y)})
    s = np.array(stats); 
    if len(s) > 50: print("SANITY corr(yaw, iris_x)=%.2f corr(pitch, iris_y)=%.2f  dist mm median=%.0f" % (np.corrcoef(s[:, 1], s[:, 2])[0, 1], np.corrcoef(s[:, 0], s[:, 3])[0, 1], np.median(s[:, 4])), flush=True)
print("ALL DONE", flush=True)
