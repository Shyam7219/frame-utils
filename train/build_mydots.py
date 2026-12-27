"""Turn dot-recorder sessions into FAZE two-eye patches (256x64) + normalised gaze/head labels (same format as MPIIFaceGaze build).

Gaze target in camera coordinates (mm): camera at origin, screen plane z=0 below the camera:
  x = (u - 0.5) * screen_w,  y = camera_above + v * screen_h  (down = +y, matches OpenCV), z = 0;  camera-look target = (0,0,0)
Head pose from MediaPipe landmarks -> 68 pts -> PnP with the sfm face model (mm), intrinsics from an assumed 80 deg FOV.
"""
import os, sys, json, math, glob, numpy as np, cv2, h5py
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
import eyelock_ours as O  # MediaPipe setup, MP68, ANCHORS, POSE_IDX
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))


def pitchyaw(v):
    v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])], np.float32)


def build(session, out, group):
    meta = json.load(open(f"{session}/labels.json")); sw, shh = [c * 10 for c in meta["screen_cm"]]; above = meta["camera_above_cm"] * 10
    Wpx, Hpx = meta["screen_px"]; X, Y, keep = [], [], 0
    for s in meta["samples"]:
        img = cv2.imread(f"{session}/frames/{s['file']}"); H, W = img.shape[:2]; rgb = np.ascontiguousarray(img[:, :, ::-1])
        r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not r.face_landmarks: continue
        p = np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32); p68 = p[O.MP68]
        f = (W / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])
        ok, rvec, tvec = cv2.solvePnP(O.ANCHORS, p68[O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: continue
        Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ O.ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
        fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
        Rn = np.stack([right, down, fwd]); Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(K)
        patch = cv2.warpPerspective(rgb, Wn, (256, 64))
        if s["camera"]: tgt = np.zeros(3)
        else:
            u, v = s["dot_px"][0] / Wpx, s["dot_px"][1] / Hpx
            tgt = np.array([(0.5 - u) * sw, above + v * shh, 0.])   # mirror x: camera image is not mirrored, screen left = camera's right
        g = tgt - g_o; g /= np.linalg.norm(g); hm = Rn @ Rh
        X.append(patch); Y.append(np.concatenate([pitchyaw(-(Rn @ g)), [math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])]]).astype(np.float32)); keep += 1
    with h5py.File(out, "a") as h:
        if group in h: del h[group]
        g = h.create_group(group); g.create_dataset("pixels", data=np.stack(X), compression="lzf"); g.create_dataset("labels", data=np.stack(Y))
    lab = np.degrees(np.stack(Y)[:, :2])
    print(f"{group}: {keep}/{len(meta['samples'])} frames | gaze pitch {lab[:,0].min():.0f}..{lab[:,0].max():.0f} deg, yaw {lab[:,1].min():.0f}..{lab[:,1].max():.0f} deg")


if __name__ == "__main__":
    out = f"{R}/train/mydots_twoeye_256x64.h5"
    for i, sdir in enumerate(sorted(glob.glob(f"{R}/data_raw/mydots_mac*"))):
        build(sdir, out, f"me_mac_{i}")
