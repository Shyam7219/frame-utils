"""Lab test: OUR two-eye model vs Locked Gaze's two-eye model, on held-out MPIIFaceGaze people (p13, p14).
Same alignment, same targets, same eye-region compositing, same two judges as bench/gaze_bench.py.
usage: python bench/ours_bench.py models_ours/twoeye.onnx      (DEGRADE=1 -> bad-conditions variant, bench/ours_results_deg.json)
"""
import sys, os, json, math
import numpy as np, cv2, h5py, onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gaze_bench as GB

OURS = ort.InferenceSession(sys.argv[1] if len(sys.argv) > 1 else os.path.join(GB.ROOT, "models_ours", "twoeye.onnx"), providers=["CPUExecutionProvider"])
PIDS = ["p13", "p14"]; PER = int(os.environ.get("PER_SUBJECT", 60))
J3 = ort.InferenceSession(os.path.join(GB.ROOT, "benchdata", "eth_xgaze_resnet18.onnx"), providers=["CPUExecutionProvider"])   # 2nd, independent judge (ETH-XGaze data)


def judge3_gaze(img_rgb, rvec, tvec, K):
    """ETH-XGaze ResNet18 on its own normalisation (face centre, f 960, 600 mm, 224 px); its output is already pitch/yaw in our
    normalised convention (vector = -pitchyaw_to_vec), and its rotation equals the face normaliser's, so it compares to gt/tgt directly."""
    W, _, _, _ = GB.normaliser(rvec, tvec, K, "face", 960, (224, 224))
    f = cv2.warpPerspective(img_rgb, W, (224, 224)).astype(np.float32) / 255
    x = ((f - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    return J3.run(None, {"image": x})[0][0].astype(float)


def ours_redirect(eye_rgb, target_py):
    y = cv2.cvtColor(eye_rgb, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
    x = (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
    out, est = OURS.run(None, {"image": x, "target": np.array([target_py], np.float32)})
    out = (out[0].transpose(1, 2, 0) + 1) * 127.5
    out = (out - out.mean((0, 1))) / (out.std((0, 1)) + 1e-6) * eye_rgb.std((0, 1)) + eye_rgb.mean((0, 1))   # undo equalisation colours
    return np.clip(out, 0, 255).astype(np.uint8), est[0]


DEG = os.environ.get("DEGRADE", "0") == "1"   # bad-conditions variant: same frames, webcam-like damage, same for LG and ours


def degrade(rgb, k, rng):
    if k == 0: return cv2.GaussianBlur(rgb, (0, 0), 1.6)                                                     # soft focus
    if k == 1: return np.clip(rgb + rng.normal(0, 9, rgb.shape), 0, 255).astype(np.uint8)                     # sensor noise
    if k == 2: return cv2.imdecode(cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 25])[1], cv2.IMREAD_UNCHANGED)   # call compression
    return np.clip(rgb * 0.5 + rng.normal(0, 5, rgb.shape), 0, 255).astype(np.uint8)                          # dim room


def main():
    sup = h5py.File(os.path.join(GB.BD, "MPIIFaceGaze_supplementary.h5"), "r"); rng = np.random.default_rng(1); rows = []
    for pid in PIDS:
        g = sup[pid]; n = g["file_name"].shape[0]
        for i in np.linspace(0, n - 1, PER).astype(int):
            img = cv2.imread(os.path.join(GB.BD, "MPIIFaceGaze", g["file_name"][i].decode()))
            fx, fy, cx, cy = g["camera_parameters"][i]; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
            rgb = cv2.undistort(img, K, g["distortion_parameters"][i])[:, :, ::-1].copy()
            if DEG: rgb = degrade(rgb, (i + len(rows)) % 4, rng)
            rvec, tvec = g["head_pose"][i, :3].reshape(3, 1), g["head_pose"][i, 3:].reshape(3, 1)
            Wf, Rf, lm, go_f = GB.normaliser(rvec, tvec, K, "face", 500, (128, 128)); We, Re, _, _ = GB.normaliser(rvec, tvec, K, "eyes", 1300, (256, 64))
            gt_cam = g["3d_gaze_target"][i] - go_f; gt_cam /= np.linalg.norm(gt_cam); gt_f = GB.cam_gaze_to_norm(gt_cam, Rf)
            eyes = cv2.warpPerspective(rgb, We, (256, 64)); me = GB.eye_mask(We, lm, K, rvec, tvec, (256, 64))
            j1_in, j3_in = GB.judge1_gaze(rgb, Wf), judge3_gaze(rgb, rvec, tvec, K)
            for k, tgt_f in enumerate([np.zeros(2)] + [np.radians([rng.uniform(-20, 20), rng.uniform(-25, 25)]) for _ in range(2)]):
                tgt_e = GB.cam_gaze_to_norm(GB.norm_to_cam_gaze(tgt_f, Rf), Re)
                row = dict(kind="camera" if k == 0 else "random", gt=gt_f.tolist(), tgt=tgt_f.tolist(), j1_in=np.asarray(j1_in).tolist(), j3_in=j3_in.tolist())
                for name, fn in (("lg", GB.lg_redirect), ("ours", ours_redirect)):
                    eo, _ = fn(eyes, tgt_e); out = GB.paste_back(rgb, eo, We, me)
                    row[f"{name}_j1"] = GB.judge1_gaze(out, Wf).tolist(); row[f"{name}_lpips"], row[f"{name}_ssim"] = GB.lpips_ssim(rgb, out, Wf)
                    row[f"{name}_j3"] = judge3_gaze(out, rvec, tvec, K).tolist()
                rows.append(row)
    tg = np.array([r["tgt"] for r in rows]); cam = np.array([r["kind"] == "camera" for r in rows]); res = {}
    for name in ("lg", "ours"):
        e = np.array([GB.ang_err(a, b) for a, b in zip([r[f"{name}_j1"] for r in rows], tg)])
        res[name] = dict(eye_contact_err=float(e[cam].mean()), redirect_err=float(e.mean()),
                         lpips=float(np.mean([r[f"{name}_lpips"] for r in rows])), ssim=float(np.mean([r[f"{name}_ssim"] for r in rows])))
    # extra judges: ETH-XGaze absolute, and the CHANGE measure for both judges (judge(out) - judge(in) must equal tgt - gt):
    # a judge's fixed per-person bias cancels, so this can resolve errors well below the judges' ~6 deg absolute floor
    gt = np.array([r["gt"] for r in rows])
    for jn in ("j1", "j3"):
        jin = np.array([r[f"{jn}_in"] for r in rows]); res[f"floor_{jn}"] = float(np.mean([GB.ang_err(a, b) for a, b in zip(jin, gt)]))
        for name in ("lg", "ours"):
            jo = np.array([r[f"{name}_{jn}"] for r in rows])
            ea = np.array([GB.ang_err(a, b) for a, b in zip(jo, tg)]); er = np.array([GB.ang_err(g + (o - i), t) for g, o, i, t in zip(gt, jo, jin, tg)])
            if jn == "j3": res[name].update(eye_contact_err_j3=float(ea[cam].mean()), redirect_err_j3=float(ea.mean()))
            res[name].update(**{f"eye_contact_change_{jn}": float(er[cam].mean()), f"redirect_change_{jn}": float(er.mean())})
    res["n"] = len(rows); print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, "ours_results_deg.json" if DEG else "ours_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
