"""Columbia Gaze (56 people x 5 head poses x 21 gaze points, 5184x3456, non-commercial) -> FAZE two-eye patches (256x64)
+ normalised gaze/head labels, same format as the MPII / mydots builders.

Camera intrinsics come from each photo's EXIF (focal length mm x focal-plane resolution px/inch).
Filename: 0001_2m_-15P_-10V_5H.jpg = 2 m away, head pose -15 deg, gaze 10 deg down/up, 5 deg left/right; 0V 0H = looking AT the camera.
Gaze label hypotheses (angle signs/frame) are NOT assumed: every variant is written and the estimator check picks one.

  .venv/bin/python train/build_columbia.py                 # convert (parallel) -> data_raw/columbia/raw_patches.npz
"""
import os, sys, re, math, glob, json, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
SRC = f"{R}/data_raw/columbia_src/Columbia Gaze Data Set"; OUT = f"{R}/data_raw/columbia"; os.makedirs(OUT, exist_ok=True)
PAT = re.compile(r"(\d{4})_(\d)m_(-?\d+)P_(-?\d+)V_(-?\d+)H\.jpg$")
_lmk = None


def init():
    global _lmk, O, mp
    import eyelock_ours as O, mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    _lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))


def intrinsics(path, W, H):
    from PIL import Image
    ex = Image.open(path).getexif(); sub = ex.get_ifd(0x8769)
    f_mm = float(sub.get(0x920A)); res = float(sub.get(0xA20E)); unit = int(sub.get(0xA210, 2))
    px_per_mm = res / (25.4 if unit == 2 else 10.0); f = f_mm * px_per_mm
    return np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]]), f_mm


def one(path):
    m = PAT.search(os.path.basename(path))
    if not m: return None
    pid, dist_m, P, V, Hh = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
    img = cv2.imread(path); H, W = img.shape[:2]; rgb = np.ascontiguousarray(img[:, :, ::-1])
    s = 0.25; small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)   # detect small, warp from full resolution
    r = _lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=small))
    if not r.face_landmarks: return dict(pid=pid, fail="no face")
    p = np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32); p68 = p[O.MP68]
    K, f_mm = intrinsics(path, W, H)
    ok, rvec, tvec = cv2.solvePnP(O.ANCHORS, p68[O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok: return dict(pid=pid, fail="pnp")
    Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ O.ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
    fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    Rn = np.stack([right, down, fwd]); Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(K)
    patch = cv2.warpPerspective(rgb, Wn, (256, 64), flags=cv2.INTER_AREA)
    hm = Rn @ Rh; head = [math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])]
    # In the normalised frame the camera sits straight ahead of the eyes, so "look at camera" = gaze (0, 0).
    # Candidate labels: (pitch, yaw) = (sv * V, sh * H) degrees, for the 4 sign choices; the estimator check decides.
    cands = {f"{sv:+d}{sh:+d}": [math.radians(sv * V), math.radians(sh * Hh)] for sv in (1, -1) for sh in (1, -1)}
    return dict(pid=pid, P=P, V=V, H=Hh, dist_mm=float(d), f_mm=f_mm, patch=patch, head=head, cands=cands)


if __name__ == "__main__":
    files = sorted(glob.glob(f"{SRC}/*/*.jpg")); print(len(files), "images", flush=True)
    rows, fails = [], {}
    with ProcessPoolExecutor(max_workers=max(2, os.cpu_count() - 2), initializer=init) as ex:
        for i, r in enumerate(ex.map(one, files, chunksize=8)):
            if r is None: continue
            if "fail" in r: fails[r["pid"]] = fails.get(r["pid"], 0) + 1; continue
            rows.append(r)
            if i % 500 == 0: print(i, "done", flush=True)
    keys = list(rows[0]["cands"])
    np.savez_compressed(f"{OUT}/raw_patches.npz", pid=np.array([r["pid"] for r in rows]), PVH=np.array([[r["P"], r["V"], r["H"]] for r in rows], np.int16),
                        dist_mm=np.array([r["dist_mm"] for r in rows], np.float32), f_mm=np.array([r["f_mm"] for r in rows], np.float32),
                        X=np.stack([r["patch"] for r in rows]), head=np.array([r["head"] for r in rows], np.float32),
                        **{f"y{k}": np.array([r["cands"][k] for r in rows], np.float32) for k in keys})
    d = np.array([r["dist_mm"] for r in rows])
    print(f"converted {len(rows)}/{len(files)} | face distance median {np.median(d):.0f} mm (filename says 2000) | failures {fails}")
