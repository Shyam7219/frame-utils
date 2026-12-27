# Consecutive normalised crops + warp matrices for a frame range of logs/reading_dots/raw.mp4 (for the LP flicker test).
# usage: .venv/bin/python train/lp_teacher/video_crops.py <face_model.txt> [start] [end]
import os, sys, math, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); src = open(f"{HERE}/truth_crops.py").read()
exec(src.split("want = {}")[0])                      # imports, fm, normalise (returns crop, head) — re-derive Wm below
A, B = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (150, 210)
def norm_w(img, p6, K):
    ok, rvec, tvec = cv2.solvePnP(fm, p6.astype(np.float64), K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(fm, p6.astype(np.float64), K, None, rvec, tvec, True)
    hR = cv2.Rodrigues(rvec)[0]; Fc = hR @ fm.T + tvec
    fc = np.mean(np.c_[Fc[:, :4].mean(1, keepdims=True), Fc[:, 4:6].mean(1, keepdims=True)], 1).reshape(3, 1)
    dist = np.linalg.norm(fc); fwd = (fc / dist).ravel(); down = np.cross(fwd, hR[:, 0]); down /= np.linalg.norm(down)
    right = np.cross(down, fwd); right /= np.linalg.norm(right); Rn = np.stack([right, down, fwd])
    Wm = np.array([[1400., 0, 256], [0, 1400., 256], [0, 0, 1]]) @ np.diag([1, 1, 680. / dist]) @ Rn @ np.linalg.inv(K)
    return cv2.warpPerspective(img, Wm, (512, 512)), Wm
lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=LANDMARKER),
                                                running_mode=vision.RunningMode.VIDEO, num_faces=1))
cap = cv2.VideoCapture(f"{D}/raw.mp4"); fi = -1; out = dict(frame=[], raw=[], crop=[], W=[])
while True:
    ok, fr = cap.read(); fi += 1
    if not ok or fi >= B: break
    res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr[:, :, ::-1])), int(fi * 1000 / fps))
    if fi < A or not res.face_landmarks: continue
    H, Wd = fr.shape[:2]; p = np.array([[q.x * Wd, q.y * H] for q in res.face_landmarks[0]], np.float32)
    f = (Wd / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, Wd / 2.], [0, f, H / 2.], [0, 0, 1.]])
    crop, Wm = norm_w(fr, p[MP68][LMK6], K)
    out["frame"].append(fi); out["raw"].append(cv2.imencode(".png", fr)[1].tobytes()); out["crop"].append(cv2.imencode(".png", crop)[1].tobytes()); out["W"].append(Wm)
np.savez(f"{OUT}/video.npz", frame=np.array(out["frame"]), W=np.array(out["W"]), raw=np.array(out["raw"], dtype=object), crop=np.array(out["crop"], dtype=object))
print("frames", len(out["frame"]), "from", A, "to", B)
