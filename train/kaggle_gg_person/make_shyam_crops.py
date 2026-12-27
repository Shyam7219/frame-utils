# Build ~300 GazeNeRF-normalised 512x512 face crops (focal 1400, distance 680) of Shyam from local recordings,
# spread over head pose / light / gaze. Output: data_gg_shyam/gg_shyam.npz (jpg bytes + per-frame meta) + contact sheet.
# Head pose: solvePnP of our MediaPipe 68-point subset against the ETH-XGaze face model (6 points, as GazeNeRF).
# Private data: the output folder is uploaded ONLY as a private Kaggle dataset.
import os, sys, math, json, glob
import numpy as np, cv2
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R)
from eyelock_ours import MP68, LANDMARKER
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

FACE_MODEL = sys.argv[1]   # ETH-XGaze face_model.txt (50 x 3, mm)
OUTD = f"{R}/logs/gg_shyam_ds"; os.makedirs(OUTD, exist_ok=True)   # under logs/ (gitignored)
SRCS = ["logs/live_in_cal.mp4", "logs/stress_test/raw.mp4", "logs/reading_dots/raw.mp4",
        "logs/meet_rec2/real.mp4", "logs/meet_rec3/real.mp4", "logs/meet_rec4/real.mp4", "logs/meet_rec5/real.mp4"]
N_PICK = int(os.environ.get("N_PICK", "300"))
fm = np.loadtxt(FACE_MODEL)[[20, 23, 26, 29, 15, 19]]   # eye corners + nose corners (dlib 36,39,42,45,31,35)
LMK6 = [36, 39, 42, 45, 31, 35]


def normalise(img, p6, K):
    ok, rvec, tvec = cv2.solvePnP(fm, p6.astype(np.float64), K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(fm, p6.astype(np.float64), K, None, rvec, tvec, True)
    hR = cv2.Rodrigues(rvec)[0]; Fc = hR @ fm.T + tvec
    fc = np.mean(np.c_[Fc[:, :4].mean(1, keepdims=True), Fc[:, 4:6].mean(1, keepdims=True)], 1).reshape(3, 1)
    dist = np.linalg.norm(fc); fwd = (fc / dist).ravel(); down = np.cross(fwd, hR[:, 0]); down /= np.linalg.norm(down)
    right = np.cross(down, fwd); right /= np.linalg.norm(right); Rn = np.stack([right, down, fwd])
    Wm = np.array([[1400., 0, 256], [0, 1400., 256], [0, 0, 1]]) @ np.diag([1, 1, 680. / dist]) @ Rn @ np.linalg.inv(K)
    hm = Rn @ hR; z = hm[:, 2]
    return cv2.warpPerspective(img, Wm, (512, 512)), np.array([math.asin(z[1]), math.atan2(z[0], z[2])]), dist, Wm


lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=LANDMARKER),
                                                running_mode=vision.RunningMode.IMAGE, num_faces=2, min_face_detection_confidence=.5))
cand = []; REJ = {}; LUMA_MIN = float(os.environ.get("LUMA_MIN", "60")); BLUR_MIN = float(os.environ.get("BLUR_MIN", "30"))
for si, s in enumerate(SRCS):
    cap = cv2.VideoCapture(f"{R}/{s}"); n = int(cap.get(7)); step_ = max(1, n // 250); fi = -1; kept = 0
    while True:
        ok = cap.grab(); fi += 1
        if not ok: break
        if fi % step_: continue
        ok, fr = cap.retrieve()
        if not ok: continue
        H, W = fr.shape[:2]; res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr[:, :, ::-1])))
        if len(res.face_landmarks) != 1: continue
        p = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]], np.float32)
        f = (W / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W / 2.], [0, f, H / 2.], [0, 0, 1.]])
        crop, head, dist, Wm = normalise(fr, p[MP68][LMK6], K)
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY); c = g[150:400, 120:392]
        luma, blur = float(c.mean()), float(cv2.Laplacian(g[180:300, 100:412], cv2.CV_64F).var())
        opens = min(np.linalg.norm(p[159] - p[145]) / np.linalg.norm(p[33] - p[133]), np.linalg.norm(p[386] - p[374]) / np.linalg.norm(p[362] - p[263]))
        iris = np.r_[(p[468] - (p[33] + p[133]) / 2) / np.linalg.norm(p[33] - p[133]), (p[473] - (p[362] + p[263]) / 2) / np.linalg.norm(p[362] - p[263])]
        why = [k for k, b in (("dark", luma < LUMA_MIN), ("blur", blur < BLUR_MIN), ("closed", opens < .16), ("pose", abs(head[0]) > .75 or abs(head[1]) > .75)) if b]
        for k in why: REJ[k] = REJ.get(k, 0) + 1
        if why: continue
        cand.append(dict(src=si, frame=fi, crop=crop, head=head, luma=luma, blur=blur, iris=iris, dist=dist)); kept += 1
    print(s, "frames", n, "kept", kept, "rejects so far", REJ, flush=True)

# greedy farthest-point sampling over (head pitch, head yaw, light, iris offsets), each source guaranteed >= 15
F = np.array([np.r_[c["head"] / .15, (c["luma"] - 128) / 25, c["iris"][[0, 1]] / .08, c["iris"][[2, 3]] / .08] for c in cand])
pick = []
for si in range(len(SRCS)):
    idx = [i for i, c in enumerate(cand) if c["src"] == si]
    pick += list(np.array(idx)[np.linspace(0, len(idx) - 1, min(15, len(idx))).astype(int)]) if idx else []
d = np.min(np.linalg.norm(F[:, None] - F[pick][None], axis=-1), 1)
while len(pick) < min(N_PICK, len(cand)):
    i = int(d.argmax()); pick.append(i); d = np.minimum(d, np.linalg.norm(F - F[i], axis=1))
pick = sorted(set(pick), key=lambda i: (cand[i]["src"], cand[i]["frame"]))
jpg = [cv2.imencode(".jpg", cand[i]["crop"], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for i in pick]
meta = np.array([[cand[i]["src"], cand[i]["frame"], *cand[i]["head"], cand[i]["luma"], cand[i]["blur"], cand[i]["dist"]] for i in pick], np.float32)
np.savez(f"{OUTD}/gg_shyam.npz", jpg=np.array(jpg, dtype=object), meta=meta)
json.dump(dict(sources=SRCS, meta_cols=["src", "frame", "head_pitch", "head_yaw", "luma", "blur", "dist_mm"], n=len(pick),
               per_source=[int((meta[:, 0] == s).sum()) for s in range(len(SRCS))]), open(f"{OUTD}/dataset-info.json", "w"), indent=1)
sheet = [cv2.resize(cand[i]["crop"], (96, 96)) for i in pick[:300]]; sheet += [np.zeros_like(sheet[0])] * (-len(sheet) % 20)
cv2.imwrite(f"{R}/logs/gg_shyam_sheet.jpg", np.concatenate([np.concatenate(sheet[r:r + 20], 1) for r in range(0, len(sheet), 20)], 0))
print("picked", len(pick), "of", len(cand), "head pitch/yaw deg range", np.degrees(meta[:, 2:4].min(0)).round(0), np.degrees(meta[:, 2:4].max(0)).round(0),
      "luma", meta[:, 4].min().round(0), meta[:, 4].max().round(0))
