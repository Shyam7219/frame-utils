"""Build a tiny local GB_T folder so inner_gazeblind.py runs on CPU with no downloads.

usage: python smoke_setup.py <T dir> [frames_per_person]
Links ST-ED code/weights + MPII from benchdata, and writes T/patches.npz with the SAME FAZE two-eye normalisation as the
training script (function one() copied verbatim) for 8 MPII people: p00-p03 train, p11/p12 val, p13/p14 lab.
"""
import os, sys, math, numpy as np, cv2, h5py
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); BD = f"{R}/benchdata"
T = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 150; os.makedirs(T, exist_ok=True)
for src, dst in [(f"{BD}/STED-gaze", "STED-gaze"), (f"{BD}/sted_weights/206865.pt", "sted.pt"), (f"{BD}/MPIIFaceGaze_supplementary.h5", "sup.h5"),
                 (f"{BD}/sfm_face_coordinates.npy", "sfm.npy"), (f"{BD}/MPIIFaceGaze", "MPIIFaceGaze")]:
    if not os.path.lexists(f"{T}/{dst}"): os.symlink(src, f"{T}/{dst}")
open(f"{T}/MPIIFaceGaze.zip", "a").close()   # existence check only (data is already unpacked)

FACE3D = np.load(f"{T}/sfm.npy")
def pitchyaw(v):
    v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])], np.float32)
def one(a):   # verbatim from inner_twoeye.py
    fname, cam, dist, hp, tgt = a
    img = cv2.imread(f"{T}/MPIIFaceGaze/{fname}")
    if img is None: return None
    fx, fy, cx, cy = cam; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    img = cv2.undistort(img, K, dist)[:, :, ::-1]
    rvec, tvec = hp[:3].reshape(3, 1), hp[3:].reshape(3, 1); Rh, _ = cv2.Rodrigues(rvec)
    lm = (Rh @ FACE3D.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
    fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    R_ = np.stack([right, down, fwd]); C = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]])
    patch = cv2.warpPerspective(np.ascontiguousarray(img), C @ np.diag([1, 1, 600 / d]) @ R_ @ np.linalg.inv(K), (256, 64))
    g = tgt - g_o; g /= np.linalg.norm(g); hm = R_ @ Rh
    return patch.astype(np.uint8), pitchyaw(-(R_ @ g)), np.array([math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])], np.float32)
sup = h5py.File(f"{T}/sup.h5", "r"); out = {}
for pid in ("p00", "p01", "p02", "p03", "p11", "p12", "p13", "p14"):
    g = sup[pid]; n = g["file_name"].shape[0]
    r = [one((g["file_name"][i].decode(), g["camera_parameters"][i], g["distortion_parameters"][i], g["head_pose"][i], g["3d_gaze_target"][i])) for i in np.linspace(0, n - 1, N).astype(int)]
    r = [x for x in r if x is not None]
    out[f"{pid}_x"] = np.stack([x[0] for x in r]); out[f"{pid}_y"] = np.stack([np.concatenate([x[1], x[2]]) for x in r])
    print(pid, len(r), "gaze sd deg", np.degrees(out[f"{pid}_y"][:, :2].std(0)).round(1), flush=True)
np.savez(f"{T}/patches.npz", **out); print("wrote", f"{T}/patches.npz")
