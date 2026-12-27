"""GI4E (U. Navarra 2012, 103 people x 12 webcam photos, 800x600; each person looks at a 4x3 screen grid) -> FAZE two-eye patches + labels.

No camera/screen geometry is published, so labels are built from TWO independent gaze estimators + the known grid layout:
  * per photo: our ResNet18 (gaze_best.pt, on the FAZE patch) and ETH-XGaze ResNet18 (face patch), both turned into camera-space gaze;
  * per person: each estimator must reproduce the grid (pitch follows the row, yaw follows the column), and the two must agree;
  * label = per-person linear fit of the mean camera-space gaze onto (row, col) -> removes per-photo estimator noise -> back to FAZE space.
Grid order (found from the data, both estimators, all 103 people): snake pattern - 02-05 top row L->R, 06-09 middle row R->L,
10-12 bottom row L->R (3 points); 01 is an extra near-centre point with no grid slot -> dropped.

  .venv/bin/python train/build_gi4e.py            -> data_raw/gi4e/gi4e_all.npz + report.json
"""
import os, sys, glob, json, math, numpy as np, cv2, torch, torchvision, torch.nn as nn, onnxruntime as ort
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
import eyelock_ours as O, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
SRC = f"{R}/data_raw/gi4e_src/images"; OUT = f"{R}/data_raw/gi4e"; os.makedirs(OUT, exist_ok=True)
FACE_CENTRE = np.array([0., 28., -6.])
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
MIN_GRID, MIN_AGREE = 0.8, 0.7
GRID = {2: (0, 0), 3: (0, 1), 4: (0, 2), 5: (0, 3), 6: (1, 3), 7: (1, 2), 8: (1, 1), 9: (1, 0), 10: (2, 0), 11: (2, 1), 12: (2, 2)}


def ang(v):   # unit vector (normalised space, FAZE convention gn = -Rn g) -> pitch, yaw
    return np.array([math.asin(np.clip(v[1], -1, 1)), math.atan2(v[0], v[2])])


def vec(a):   # inverse of ang
    p, y = a; return np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])


def main():
    lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))
    gm = torchvision.models.resnet18(); gm.fc = nn.Linear(512, 2); gm.load_state_dict(torch.load(f"{R}/train/outputs/gaze/gaze_best.pt", map_location="cpu")); gm.eval()
    ex = ort.InferenceSession(f"{R}/benchdata/eth_xgaze_resnet18.onnx", providers=["CPUExecutionProvider"])
    people = sorted({os.path.basename(f)[:3] for f in glob.glob(f"{SRC}/*.png")})
    keep, rep = {}, []
    for pid in people:
        rows = []
        for f in sorted(glob.glob(f"{SRC}/{pid}_*.png")):
            yy = int(f[-6:-4])
            if yy not in GRID: continue
            im = cv2.imread(f); H, W = im.shape[:2]; rgb = np.ascontiguousarray(im[:, :, ::-1])
            r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not r.face_landmarks: continue
            p = np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32); p68 = p[O.MP68]
            fo = 0.85 * W; K = np.array([[fo, 0, W / 2], [0, fo, H / 2], [0, 0, 1.]])
            ok, rvec, tvec = cv2.solvePnP(O.ANCHORS, p68[O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok: continue
            Rh, _ = cv2.Rodrigues(rvec)
            def norm(c, foc, size, dist):
                d = np.linalg.norm(c); fwd = c / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
                Rn = np.stack([right, down, fwd]); C = np.array([[foc, 0, size[0] / 2], [0, foc, size[1] / 2], [0, 0, 1.]])
                return Rn, cv2.warpPerspective(rgb, C @ np.diag([1, 1, dist / d]) @ Rn @ np.linalg.inv(K), size)
            lm = (Rh @ O.ANCHORS.T).T + tvec.T; Rn, patch = norm(lm[10:12].mean(0), 1300, (256, 64), 600)
            Rf, face = norm(Rh @ FACE_CENTRE + tvec.reshape(3), 960, (224, 224), 600)
            with torch.no_grad(): a = gm(torch.from_numpy(((patch.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None])).numpy()[0]
            pe, ye = ex.run(None, {"image": ((face.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
            gb = Rf.T @ np.array([-math.cos(pe) * math.sin(ye), -math.sin(pe), -math.cos(pe) * math.cos(ye)])   # camera-space gaze direction
            ga = -Rn.T @ vec(a)   # our estimator -> camera-space gaze direction
            hm = Rn @ Rh
            rows.append(dict(yy=yy, row=GRID[yy][0], col=GRID[yy][1], Rn=Rn, patch=patch, ga=ga, gb=gb, head=[math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])]))
        if len(rows) < 9: rep.append(dict(pid=pid, kept=False, why=f"faces {len(rows)}")); continue
        G = np.array([[r["row"], r["col"]] for r in rows], float)
        ca = np.array([ang(-r["ga"]) for r in rows]); cb = np.array([ang(-r["gb"]) for r in rows])   # camera-space angles (same convention both)
        def gridcorr(c): return np.corrcoef(c[:, 0], G[:, 0])[0, 1], np.corrcoef(c[:, 1], G[:, 1])[0, 1]
        A, B = gridcorr(ca), gridcorr(cb)
        agree = (np.corrcoef(ca[:, 0], cb[:, 0])[0, 1], np.corrcoef(ca[:, 1], cb[:, 1])[0, 1])
        bias = np.degrees(np.median(ca - cb, 0))
        info = dict(pid=pid, n=len(rows), grid_ours=np.round(A, 2).tolist(), grid_ethx=np.round(B, 2).tolist(), agree=np.round(agree, 2).tolist(), bias_deg=bias.round(1).tolist())
        rep.append(info); info["kept"] = False; info["_ca"], info["_cb"] = ca, cb; info["_rows"] = rows; info["_G"] = G
    np.savez(f"{OUT}/raw_est.npz", **{r["pid"] + "_a": r["_ca"] for r in rep if "_ca" in r}, **{r["pid"] + "_b": r["_cb"] for r in rep if "_cb" in r},
             **{r["pid"] + "_yy": np.array([q["yy"] for q in r["_rows"]]) for r in rep if "_rows" in r})
    if os.environ.get("RAW_ONLY"): return
    # grid sign must be the same for everyone (screen order is fixed): take the majority sign per axis, then gate on |corr| with that sign
    S = np.sign(np.nansum([np.sign(np.array(r["grid_ours"]) + np.array(r["grid_ethx"])) for r in rep if "grid_ours" in r], 0))
    print("grid sign (pitch~row, yaw~col):", S, flush=True)
    for info in rep:
        if "grid_ours" not in info: continue
        A, B = S * np.array(info["grid_ours"]), S * np.array(info["grid_ethx"])
        if min(A.min(), B.min()) < MIN_GRID or min(info["agree"]) < MIN_AGREE or np.abs(info["bias_deg"]).max() > 10: info["why"] = "grid/agree/bias"; continue
        ca, cb, rows, G = info["_ca"], info["_cb"], info["_rows"], info["_G"]; c = (ca + cb) / 2
        D = np.c_[np.ones(len(G)), G]; fit = D @ np.linalg.lstsq(D, c, rcond=None)[0]   # per-person smooth grid -> camera-space angles
        info["fit_resid_deg"] = np.degrees(np.sqrt(((c - fit) ** 2).mean(0))).round(2).tolist()
        info["range_deg"] = np.degrees(np.ptp(fit, 0)).round(1).tolist()
        g = "gi" + info["pid"]
        Y = np.array([np.r_[ang(-r["Rn"] @ (-vec(fit[i]))), r["head"]] for i, r in enumerate(rows)], np.float32)   # camera gaze -> FAZE label
        keep[g + "_jpg"] = np.array([cv2.imencode(".jpg", r["patch"][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for r in rows], dtype=object)
        keep[g + "_y"] = Y; info["kept"] = True
    for info in rep:
        for k in [k for k in info if k.startswith("_")]: del info[k]
        print(info, flush=True)
    np.savez(f"{OUT}/gi4e_all.npz", **keep); json.dump(rep, open(f"{OUT}/report.json", "w"), indent=0)
    print("KEPT", sum(r["kept"] for r in rep), "/", len(rep), "people,", sum(len(v) for k, v in keep.items() if k.endswith("_y")), "frames", flush=True)


if __name__ == "__main__":
    main()
