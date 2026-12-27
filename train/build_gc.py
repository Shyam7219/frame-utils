"""GazeCapture (unofficial processed copy, streamed by gc_stream.py) -> FAZE two-eye patches + gaze labels. Research use only.

Per frame: the 224x224 face crop came from Apple's face box in the 480x640 portrait frame, so crop intrinsics = frame intrinsics
mapped through the box. Gaze label (MPII-style) = dot position (XCam, YCam cm from the camera, official) minus the eye centre from our
own head pose. Unknown per device: focal length -> labels are written for several focal scales K and axis signs; check_gc.py picks.
Only portrait frames, valid Apple face, >= 0.5 s after the dot appeared (fixation, not the saccade).

  .venv/bin/python train/build_gc.py [N_subjects|all] -> data_raw/gc_out/raw_<subject>.npz
"""
import os, sys, json, glob, math, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
G = f"{R}/data_raw/gc"; OUT = f"{R}/data_raw/gc_out"; os.makedirs(OUT, exist_ok=True)
KS = (0.6, 0.8, 1.0, 1.25, 1.6)   # focal scale candidates around f = 600 px for the 480x640 frame
_L = None


def init():
    global _L, O, mp
    import eyelock_ours as O, mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    _L = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))


def subject(s):
    if os.path.exists(f"{OUT}/raw_{s}.npz"): return s, -1
    M = f"{G}/meta/{s}"; J = lambda n: json.load(open(f"{M}/{n}.json"))
    try: info, scr, dot, face = J("info"), J("screen"), J("dotInfo"), J("appleFace")
    except Exception: return s, 0
    X, H, EO, PG, T, dev = [], [], [], [], [], info.get("DeviceName", "")
    for f in sorted(glob.glob(f"{G}/faces/{s}/*.jpg")):
        i = int(os.path.basename(f)[:5])
        if i >= len(dot["XCam"]) or scr["Orientation"][i] != 1 or not face["IsValid"][i] or dot["Time"][i] < 0.5: continue
        im = cv2.imread(f)[:, :, ::-1]; r = _L.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
        if not r.face_landmarks: continue
        p68 = np.array([[q.x * 224, q.y * 224] for q in r.face_landmarks[0]], np.float32)[O.MP68]
        bx, by, bw = face["X"][i], face["Y"][i], face["W"][i]; sc = 224 / bw; f0 = 600.0
        K = np.array([[f0 * sc, 0, (240 - bx) * sc], [0, f0 * sc, (320 - by) * sc], [0, 0, 1.]])   # frame centre (240, 320) mapped into the crop
        ok, rvec, tvec = cv2.solvePnP(O.ANCHORS, p68[O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: continue
        Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ O.ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
        fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
        Rn = np.stack([right, down, fwd]); Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(K)
        X.append(cv2.warpPerspective(np.ascontiguousarray(im), Wn, (256, 64))); hm = Rn @ Rh
        H.append([math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])]); EO.append(g_o); PG.append(Rn); T.append([dot["XCam"][i] * 10, dot["YCam"][i] * 10])
    if len(X) < 20: return s, len(X)
    X, EO, PG, T = np.stack(X), np.stack(EO), np.stack(PG), np.array(T)
    out = dict(X=X, head=np.array(H, np.float32), eye_mm=EO.astype(np.float32), dot_mm=T.astype(np.float32), device=np.array(dev))
    for k in KS:
        for sx in (1, -1):
            for sy in (1, -1):
                tgt = np.stack([sx * T[:, 0], sy * T[:, 1], np.zeros(len(T))], 1); g = tgt - EO * k; g /= np.linalg.norm(g, axis=1, keepdims=True)
                gn = -np.einsum("nij,nj->ni", PG, g)
                out[f"y{sx:+d}{sy:+d}_k{k}"] = np.stack([np.arcsin(np.clip(gn[:, 1], -1, 1)), np.arctan2(gn[:, 0], gn[:, 2])], 1).astype(np.float32)
    np.savez_compressed(f"{OUT}/raw_{s}.npz", **out); return s, len(X)


if __name__ == "__main__":
    subs = sorted(os.listdir(f"{G}/faces")); n = sys.argv[1] if len(sys.argv) > 1 else "40"
    if n != "all": subs = subs[::max(1, len(subs) // int(n))][:int(n)]   # spread over the whole set
    with ProcessPoolExecutor(max_workers=max(2, os.cpu_count() - 3), initializer=init) as ex:
        for j, (s, c) in enumerate(ex.map(subject, subs)):
            if j % 25 == 0 or c >= 0 and c < 20: print(j, s, c, flush=True)
    print("BUILD GC DONE", flush=True)
