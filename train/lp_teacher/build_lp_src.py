# Source set for the LP teacher kernel (PRIVATE Kaggle dataset only): Shyam's labelled dot sessions (data_raw/mydots_mac*).
# Per frame: GazeNeRF-normalised 512 crop (for LivePortrait + ETH judge), M = FAZE(256x64) o inv(GazeNeRF) homography
# (so the FAZE two-eye patch of an edited crop = warpPerspective(crop, M)), FAZE labels (gaze py, head py) exactly as
# train/build_mydots.py, the FAZE label of a camera look at the same head pose, and a camera flag.
# usage: .venv/bin/python train/lp_teacher/build_lp_src.py <ETH-XGaze face_model.txt>
import os, sys, json, math, glob, shutil, numpy as np, cv2
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R)
import eyelock_ours as O
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

fm = np.loadtxt(sys.argv[1])[[20, 23, 26, 29, 15, 19]]; LMK6 = [36, 39, 42, 45, 31, 35]
OUT = f"{R}/logs/lp_src_upload"; os.makedirs(OUT, exist_ok=True)
lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))
py = lambda v: np.array([math.asin(v[1] / np.linalg.norm(v)), math.atan2(v[0], v[2])], np.float32)


def gazenerf_W(p6, K):
    ok, rvec, tvec = cv2.solvePnP(fm, p6.astype(np.float64), K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(fm, p6.astype(np.float64), K, None, rvec, tvec, True)
    hR = cv2.Rodrigues(rvec)[0]; Fc = hR @ fm.T + tvec
    fc = np.mean(np.c_[Fc[:, :4].mean(1, keepdims=True), Fc[:, 4:6].mean(1, keepdims=True)], 1).reshape(3, 1)
    dist = np.linalg.norm(fc); fwd = (fc / dist).ravel(); down = np.cross(fwd, hR[:, 0]); down /= np.linalg.norm(down)
    right = np.cross(down, fwd); right /= np.linalg.norm(right); Rn = np.stack([right, down, fwd])
    return np.array([[1400., 0, 256], [0, 1400., 256], [0, 0, 1]]) @ np.diag([1, 1, 680. / dist]) @ Rn @ np.linalg.inv(K)


crop, M, Y, TY, CAM, SES = [], [], [], [], [], []
for si, sdir in enumerate(sorted(glob.glob(f"{R}/data_raw/mydots_mac*"))):
    meta = json.load(open(f"{sdir}/labels.json")); sw, shh = [c * 10 for c in meta["screen_cm"]]; above = meta["camera_above_cm"] * 10
    Wpx, Hpx = meta["screen_px"]; kept = 0
    for s in meta["samples"]:
        img = cv2.imread(f"{sdir}/frames/{s['file']}")
        if img is None: continue
        H, W = img.shape[:2]; rgb = np.ascontiguousarray(img[:, :, ::-1])
        r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not r.face_landmarks: continue
        p = np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32); p68 = p[O.MP68]
        f = (W / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])
        ok, rvec, tvec = cv2.solvePnP(O.ANCHORS, p68[O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: continue
        Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ O.ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
        fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
        Rn = np.stack([right, down, fwd]); Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(K)
        hm = Rn @ Rh; head = [math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])]
        if s["camera"]: tgt = np.zeros(3)
        else:
            u, v = s["dot_px"][0] / Wpx, s["dot_px"][1] / Hpx; tgt = np.array([(0.5 - u) * sw, above + v * shh, 0.])
        lab = lambda t: np.r_[py(-(Rn @ ((t - g_o) / np.linalg.norm(t - g_o)))), head].astype(np.float32)
        Wg = gazenerf_W(p68[LMK6], K)
        crop.append(cv2.imencode(".jpg", cv2.warpPerspective(img, Wg, (512, 512)), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        M.append((Wn @ np.linalg.inv(Wg)).astype(np.float64)); Y.append(lab(tgt)); TY.append(lab(np.zeros(3))); CAM.append(bool(s["camera"])); SES.append(si); kept += 1
    print(sdir, "kept", kept, "of", len(meta["samples"]), flush=True)
np.savez(f"{OUT}/lp_src.npz", crop=np.array(crop, dtype=object), M=np.array(M), y=np.array(Y), ty=np.array(TY), cam=np.array(CAM), ses=np.array(SES))
for f in ["eth_xgaze_resnet18.onnx", "resnet18_gaze.onnx"]: shutil.copy(f"{R}/benchdata/{f}", OUT)
json.dump({"title": "eyelock-lp-src", "id": "KUSER1/eyelock-lp-src", "licenses": [{"name": "other"}]}, open(f"{OUT}/dataset-metadata.json", "w"))
Yd = np.degrees(np.array(Y)); print("frames", len(Y), "camera", sum(CAM), "gaze pitch", Yd[:, 0].min().round(0), Yd[:, 0].max().round(0), "yaw", Yd[:, 1].min().round(0), Yd[:, 1].max().round(0))
# sanity: FAZE patch via M must match the direct FAZE patch layout (eyes at x=63/193, y=32) — eyeball it in the sheet
sheet = [cv2.warpPerspective(cv2.imdecode(np.frombuffer(crop[i], np.uint8), 1), M[i], (256, 64)) for i in np.linspace(0, len(crop) - 1, 12).astype(int)]
cv2.imwrite(f"{R}/logs/lp_src_sheet.jpg", np.vstack(sheet))
