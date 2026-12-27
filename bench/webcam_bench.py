"""Unseen-people webcam test: OUR model vs Locked Gaze on SaccadeJS HELD-OUT participants (cheap laptop webcams, never trained on).
Eye contact only (target = camera), so no gaze labels are needed. Head pose from MediaPipe + PnP on the same 3D face model the
lab test uses (eyelock_ours.ANCHORS == sfm_face_coordinates[:13]); webcam focal assumed 0.85 x width. Same eye-region paste-back,
same two independent judges (ST-ED EvalNet, ETH-XGaze) as the lab test.
usage: python bench/webcam_bench.py models_ours/twoeye.onnx     -> bench/webcam_results.json
"""
import sys, os, json, glob, math
import numpy as np, cv2, onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import gaze_bench as GB, eyelock_ours as O, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
OURS = ort.InferenceSession(sys.argv[1] if len(sys.argv) > 1 else os.path.join(GB.ROOT, "models_ours", "twoeye.onnx"), providers=["CPUExecutionProvider"])
J3 = ort.InferenceSession(os.path.join(GB.BD, "eth_xgaze_resnet18.onnx"), providers=["CPUExecutionProvider"])
FR = sorted(glob.glob(os.path.join(GB.ROOT, "data_raw", "sjtest", "*.jpg")))


def ours_redirect(eye_rgb, target_py):
    y = cv2.cvtColor(eye_rgb, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
    x = (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
    out, _ = OURS.run(None, {"image": x, "target": np.array([target_py], np.float32)})
    out = (out[0].transpose(1, 2, 0) + 1) * 127.5
    out = (out - out.mean((0, 1))) / (out.std((0, 1)) + 1e-6) * eye_rgb.std((0, 1)) + eye_rgb.mean((0, 1))
    return np.clip(out, 0, 255).astype(np.uint8), None


def judge3(img, rvec, tvec, K):
    W, _, _, _ = GB.normaliser(rvec, tvec, K, "face", 960, (224, 224))
    f = cv2.warpPerspective(img, W, (224, 224)).astype(np.float32) / 255
    return J3.run(None, {"image": ((f - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)})[0][0].astype(float)


def main():
    lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))
    rows = []
    for fn in FR:
        rgb = cv2.imread(fn)[:, :, ::-1].copy(); H, W = rgb.shape[:2]
        r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not r.face_landmarks: continue
        p = np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float32)[O.MP68]
        K = np.array([[0.85 * W, 0, W / 2], [0, 0.85 * W, H / 2], [0, 0, 1.]])
        ok, rvec, tvec = cv2.solvePnP(O.ANCHORS, p[O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: continue
        Wf, Rf, lm, _ = GB.normaliser(rvec, tvec, K, "face", 500, (128, 128)); We, Re, _, _ = GB.normaliser(rvec, tvec, K, "eyes", 1300, (256, 64))
        eyes = cv2.warpPerspective(rgb, We, (256, 64)); me = GB.eye_mask(We, lm, K, rvec, tvec, (256, 64))
        tgt_e = GB.cam_gaze_to_norm(GB.norm_to_cam_gaze(np.zeros(2), Rf), Re)
        row = dict(frame=os.path.basename(fn), j1_in=np.asarray(GB.judge1_gaze(rgb, Wf)).tolist(), j3_in=judge3(rgb, rvec, tvec, K).tolist())
        for name, f in (("lg", GB.lg_redirect), ("ours", ours_redirect)):
            eo, _ = f(eyes, tgt_e); out = GB.paste_back(rgb, eo, We, me)
            row[f"{name}_j1"] = np.asarray(GB.judge1_gaze(out, Wf)).tolist(); row[f"{name}_j3"] = judge3(out, rvec, tvec, K).tolist()
            row[f"{name}_lpips"], _ = GB.lpips_ssim(rgb, out, Wf)
        rows.append(row)
    z = np.zeros(2); res = dict(n_frames=len(rows), n_people=len({r["frame"].split("_")[0] for r in rows}))
    for name in ("lg", "ours"):
        e1 = np.array([GB.ang_err(r[f"{name}_j1"], z) for r in rows]); e3 = np.array([GB.ang_err(r[f"{name}_j3"], z) for r in rows])
        res[name] = dict(eye_contact_j1=float(e1.mean()), eye_contact_j3=float(e3.mean()), eye_contact_j1_median=float(np.median(e1)),
                         eye_contact_j3_median=float(np.median(e3)), lpips=float(np.mean([r[f"{name}_lpips"] for r in rows])))
    res["before_edit"] = dict(j1=float(np.mean([GB.ang_err(r["j1_in"], z) for r in rows])), j3=float(np.mean([GB.ang_err(r["j3_in"], z) for r in rows])))
    print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(HERE, "webcam_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
