# Ground-truth test set from logs/reading_dots/raw.mp4 (same session, same light):
# camera-look frames (segments camera/camera2/camera3) + reading-dot frames (one settled frame per dot hop).
# Output logs/lp_truth/crops.npz : GazeNeRF-normalised 512 crops (BGR jpg) + segment + dot index + head pose.
# usage: .venv/bin/python train/lp_teacher/truth_crops.py <ETH-XGaze face_model.txt>
import os, sys, math, json
import numpy as np, cv2
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R)
from eyelock_ours import MP68, LANDMARKER
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

fm = np.loadtxt(sys.argv[1])[[20, 23, 26, 29, 15, 19]]; LMK6 = [36, 39, 42, 45, 31, 35]
D = f"{R}/logs/reading_dots"; OUT = f"{R}/logs/lp_truth"; os.makedirs(OUT, exist_ok=True)
S = json.load(open(f"{D}/segments.json")); seg = S["seg"]; fps = S["fps"]; hopf = S["hop"] * fps


def normalise(img, p6, K):
    ok, rvec, tvec = cv2.solvePnP(fm, p6.astype(np.float64), K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(fm, p6.astype(np.float64), K, None, rvec, tvec, True)
    hR = cv2.Rodrigues(rvec)[0]; Fc = hR @ fm.T + tvec
    fc = np.mean(np.c_[Fc[:, :4].mean(1, keepdims=True), Fc[:, 4:6].mean(1, keepdims=True)], 1).reshape(3, 1)
    dist = np.linalg.norm(fc); fwd = (fc / dist).ravel(); down = np.cross(fwd, hR[:, 0]); down /= np.linalg.norm(down)
    right = np.cross(down, fwd); right /= np.linalg.norm(right); Rn = np.stack([right, down, fwd])
    Wm = np.array([[1400., 0, 256], [0, 1400., 256], [0, 0, 1]]) @ np.diag([1, 1, 680. / dist]) @ Rn @ np.linalg.inv(K)
    z = (Rn @ hR)[:, 2]
    return cv2.warpPerspective(img, Wm, (512, 512)), np.array([math.asin(z[1]), math.atan2(z[0], z[2])])


want = {}   # frame -> (segment, dot index)
for name in ["camera", "camera2", "camera3"]:
    a, b = seg[name]
    for f in range(a + 10, b - 3, 3): want[f] = (name, -1)          # skip the first 0.5 s (eyes settling)
for name in ["dots1", "dots2"]:
    a, b = seg[name]
    for k in range(40):
        f = int(a + (k + 0.75) * hopf)                                 # late in each hop = eyes settled on the dot
        if f < b: want[f] = (name, k)

lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=LANDMARKER),
                                                running_mode=vision.RunningMode.IMAGE, num_faces=1))
cap = cv2.VideoCapture(f"{D}/raw.mp4"); fi = -1; rows = []
while True:
    ok, fr = cap.read(); fi += 1
    if not ok: break
    if fi not in want: continue
    H, W = fr.shape[:2]; res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr[:, :, ::-1])))
    if not res.face_landmarks: continue
    p = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]], np.float32)
    f = (W / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])
    crop, head = normalise(fr, p[MP68][LMK6], K)
    rows.append((fi, *want[fi], head, cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()))
np.savez(f"{OUT}/crops.npz", frame=np.array([r[0] for r in rows]), seg=np.array([r[1] for r in rows]), dot=np.array([r[2] for r in rows]),
         head=np.array([r[3] for r in rows]), jpg=np.array([r[4] for r in rows], dtype=object))
print("crops", len(rows), {s: sum(1 for r in rows if r[1] == s) for s in set(r[1] for r in rows)})
