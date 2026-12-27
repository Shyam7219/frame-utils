"""GazeGene (CVPR 2025, synthetic, CC BY-NC-SA 4.0, personal use) -> FAZE two-eye patches (256x64) + labels, same format as mydots.npz.

Layout (per the dataset card): GazeGene_FaceCrops/subjectN/{imgs/*.jpg, labels/gaze_label_camera{c}.pkl, labels/complex_label_camera{c}.pkl,
camera_info.pkl, subject_label.pkl}. Units cm.

The patch geometry is the SAME as at inference: MediaPipe landmarks -> PnP with the sfm face model -> FAZE normalisation, using the crop's
intrinsics. Only the gaze label comes from GazeGene's ground truth (gaze target / gaze vector in camera coordinates).

Usage:
  python train/build_gazegene.py --inspect ROOT          # print pickle keys/shapes of the first subject (run this first)
  python train/build_gazegene.py ROOT OUT.npz [--per-cam 120] [--subjects 1-46]
"""
import os, sys, math, glob, pickle, argparse, random
import numpy as np, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)


def load(p):
    with open(p, "rb") as f: return pickle.load(f)


def describe(o, pre="", depth=0):
    if depth > 3: return
    if isinstance(o, dict):
        for k, v in list(o.items())[:30]: print(f"{pre}{k!r}: {type(v).__name__} {getattr(v, 'shape', '') or (len(v) if hasattr(v, '__len__') and not isinstance(v, str) else v)}"); describe(v, pre + "  ", depth + 1)
    elif isinstance(o, (list, tuple)) and o and not isinstance(o[0], (int, float)):
        print(f"{pre}[0] of {len(o)}:"); describe(o[0], pre + "  ", depth + 1)


def inspect(root):
    sd = sorted(glob.glob(f"{root}/**/subject*", recursive=True))[0]; print("subject dir:", sd)
    for p in sorted(glob.glob(f"{sd}/*.pkl")) + sorted(glob.glob(f"{sd}/labels/*.pkl"))[:2]:
        print("\n==", p); describe(load(p))
    im = sorted(glob.glob(f"{sd}/imgs/*.jpg"))[:3]; print("\nimages:", im, cv2.imread(im[0]).shape if im else None)


def pick(d, *names):
    for n in names:
        for k in d:
            if k.lower() == n.lower(): return d[k]
    raise KeyError(f"none of {names} in {list(d)[:20]}")


def pitchyaw(v):
    v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])], np.float32)


def build(root, out, per_cam, subj_range):
    import eyelock_ours as O, mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))
    lo, hi = subj_range; res = {}; random.seed(0)
    for sd in sorted(glob.glob(f"{root}/**/subject*", recursive=True), key=lambda s: int(''.join(c for c in os.path.basename(s) if c.isdigit()) or 0)):
        sid = int(''.join(c for c in os.path.basename(sd) if c.isdigit()))
        if not (lo <= sid <= hi) or not os.path.isdir(f"{sd}/imgs"): continue
        X, Y = [], []
        for gl in sorted(glob.glob(f"{sd}/labels/gaze_label_camera*.pkl")):
            cam = gl.split("camera")[-1].split(".")[0]; G = load(gl); C = load(gl.replace("gaze_label", "complex_label"))
            Kc = np.asarray(pick(C, "intrinsic_matrix_cropped", "cropped_intrinsic", "intrinsics_cropped", "K_cropped"), np.float64)
            names = list(pick(G, "img_path", "img_name", "image_name", "frame"))
            tgt = np.asarray(pick(G, "gaze_target", "target"), np.float64) * 10   # cm -> mm (sfm face model is mm)
            have = [i for i in range(len(names)) if os.path.exists(os.path.join(sd, "imgs", os.path.basename(str(names[i]))))]   # only fetched images
            idx = sorted(random.sample(have, min(per_cam, len(have))))
            for i in idx:
                img = cv2.imread(os.path.join(sd, "imgs", os.path.basename(str(names[i])))) if not os.path.isabs(str(names[i])) else cv2.imread(str(names[i]))
                if img is None: continue
                H, W = img.shape[:2]; rgb = np.ascontiguousarray(img[:, :, ::-1]); Ki = Kc[i] if Kc.ndim == 3 else Kc
                r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not r.face_landmarks: continue
                p = np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32); p68 = p[O.MP68]
                ok, rvec, tvec = cv2.solvePnP(O.ANCHORS, p68[O.POSE_IDX].astype(np.float64), Ki, None, flags=cv2.SOLVEPNP_SQPNP)
                if not ok: continue
                Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ O.ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
                fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
                Rn = np.stack([right, down, fwd]); Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(Ki)
                patch = cv2.warpPerspective(rgb, Wn, (256, 64)); g = tgt[i] - g_o; g /= np.linalg.norm(g); hm = Rn @ Rh
                X.append(cv2.imencode(".jpg", patch[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                Y.append(np.concatenate([pitchyaw(-(Rn @ g)), [math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])]]).astype(np.float32))
        if X:
            k = f"gg{sid:02d}"; res[k + "_jpg"] = np.array(X, dtype=object); res[k + "_y"] = np.stack(Y); lab = np.degrees(np.stack(Y)[:, :2])
            print(f"{k}: {len(X)} patches | pitch {lab[:,0].min():.0f}..{lab[:,0].max():.0f} yaw {lab[:,1].min():.0f}..{lab[:,1].max():.0f}", flush=True)
    np.savez(out, **res); print("saved", out, len(res) // 2, "subjects")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--inspect": inspect(sys.argv[2]); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--per-cam", type=int, default=120); ap.add_argument("--subjects", default="1-56")
    a = ap.parse_args(); lo, hi = map(int, a.subjects.split("-")); build(a.root, a.out, a.per_cam, (lo, hi))
