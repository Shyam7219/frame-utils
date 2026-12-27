"""Build FAZE-style two-eye patches (256x64, focal 1300, distance 600) + normalised gaze/head labels from MPIIFaceGaze."""
import os, sys, math, h5py, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); BD = os.path.join(ROOT, "benchdata")
FACE3D = np.load(os.path.join(BD, "sfm_face_coordinates.npy"))


def pitchyaw(v):
    v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])], np.float32)


def one(args):
    fname, cam, dist, hp, tgt = args
    img = cv2.imread(os.path.join(BD, "MPIIFaceGaze", fname))
    if img is None: return None
    fx, fy, cx, cy = cam; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    img = cv2.undistort(img, K, dist)[:, :, ::-1]
    rvec, tvec = hp[:3].reshape(3, 1), hp[3:].reshape(3, 1); Rh, _ = cv2.Rodrigues(rvec)
    lm = (Rh @ FACE3D.T).T + tvec.T; g_o = lm[10:12].mean(0)   # between the eyes (FAZE eye patch)
    d = np.linalg.norm(g_o); fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down)
    right = np.cross(down, fwd); right /= np.linalg.norm(right); R = np.stack([right, down, fwd])
    C = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]); W = C @ np.diag([1, 1, 600 / d]) @ R @ np.linalg.inv(K)
    patch = cv2.warpPerspective(np.ascontiguousarray(img), W, (256, 64))
    g = tgt - g_o; g /= np.linalg.norm(g); n_g = pitchyaw(-(R @ g))
    hm = R @ Rh; n_h = np.array([math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])], np.float32)
    return patch.astype(np.uint8), n_g, n_h


if __name__ == "__main__":
    sup = h5py.File(os.path.join(BD, "MPIIFaceGaze_supplementary.h5"), "r")
    out = h5py.File(os.path.join(ROOT, "train", "mpii_twoeye_256x64.h5"), "w")
    with ProcessPoolExecutor(max_workers=6) as ex:
        for pid in sorted(sup.keys()):
            g = sup[pid]; n = g["file_name"].shape[0]
            jobs = [(g["file_name"][i].decode(), g["camera_parameters"][i], g["distortion_parameters"][i], g["head_pose"][i], g["3d_gaze_target"][i]) for i in range(n)]
            res = [r for r in ex.map(one, jobs, chunksize=32) if r is not None]
            grp = out.create_group(pid)
            grp.create_dataset("pixels", data=np.stack([r[0] for r in res]), compression="lzf", chunks=(1, 64, 256, 3))
            grp.create_dataset("labels", data=np.stack([np.concatenate([r[1], r[2]]) for r in res]))
            print(pid, len(res), flush=True)
    out.close()
