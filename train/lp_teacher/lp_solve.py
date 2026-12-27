# LivePortrait teacher, judge-guided: per frame, solve the eyeball-keypoint offset (dx, dy) so that the independent
# ETH-XGaze estimator reads the rendered gaze as "at camera" (0,0). Then paste only the eye region back into
# the real frame (keeps real skin/sharpness). Local Mac only; personal use; nothing uploaded.
# usage: PYTORCH_ENABLE_MPS_FALLBACK=1 ext/lpvenv/bin/python train/lp_teacher/lp_solve.py [N]
import sys, os, json, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, cv2, torch, onnxruntime as ort
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{R}/ext/LivePortrait")
from src.config.inference_config import InferenceConfig
from src.live_portrait_wrapper import LivePortraitWrapper

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
PAD = int(os.environ.get("LP_PAD", "104"))   # >0 reflect-pad the 512 crop; <0 crop in (eyes get more LP pixels)
LID = float(os.environ.get("LP_LID", "0.5"))  # lid hold: kp13 y += LID*dy (kp13 = upper-lid opening; stops the stare)
EYE_KP, ITERS = [11, 15], 4
OUT = f"{R}/logs/lp_solve" + os.environ.get("LP_TAG", ""); os.makedirs(OUT, exist_ok=True)
J3 = ort.InferenceSession(f"{R}/benchdata/eth_xgaze_resnet18.onnx", providers=["CPUExecutionProvider"])
CROP = int(round(224 / ((960 / 600) / (1400 / 680))))


def gaze(rgb):  # degrees (pitch, yaw); (0,0) = looking at camera
    o = (512 - CROP) // 2; f = cv2.resize(rgb[o:o + CROP, o:o + CROP], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return np.degrees(J3.run(None, {"image": ((f - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)})[0][0])


cfg = InferenceConfig(); cfg.flag_use_half_precision = False
W = LivePortraitWrapper(cfg)
z = np.load(f"{R}/logs/gg_shyam_upload/gg_shyam.npz", allow_pickle=True)
idx = np.linspace(0, len(z["jpg"]) - 1, N).astype(int)


class Face:
    def __init__(s, rgb):
        s.rgb = rgb
        s.big = cv2.copyMakeBorder(rgb, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT) if PAD >= 0 else rgb[-PAD:512 + PAD, -PAD:512 + PAD].copy()
        x = W.prepare_source(s.big); s.f = W.extract_feature_3d(x); s.ki = W.get_kp_info(x); s.xs = W.transform_keypoint(s.ki)

    def render(s, dx, dy):
        k2 = dict(s.ki); e = s.ki["exp"].clone(); e[:, EYE_KP, 0] += dx; e[:, EYE_KP, 1] += dy; e[:, 13, 1] += LID * dy; k2["exp"] = e
        o = W.parse_output(W.warp_decode(s.f, s.xs, W.stitching(s.xs, W.transform_keypoint(k2)))["out"])[0]
        if PAD < 0:   # output covers the inner crop: put it back into the real 512 frame
            full = s.rgb.copy(); n = 512 + 2 * PAD
            full[-PAD:512 + PAD, -PAD:512 + PAD] = cv2.resize(o, (n, n), interpolation=cv2.INTER_AREA); return full
        sc = o.shape[0] / s.big.shape[0]; a, b = int(round(PAD * sc)), int(round((PAD + 512) * sc))
        return cv2.resize(o[a:b, a:b], (512, 512), interpolation=cv2.INTER_CUBIC)


def paste(real, rec, edit):  # eye-only paste: where the edit changed the render, take the edit; elsewhere keep real
    d = np.abs(edit.astype(np.float32) - rec.astype(np.float32)).max(2)
    m = cv2.GaussianBlur(cv2.dilate((d > 12).astype(np.float32), np.ones((25, 25))), (0, 0), 9)
    m[300:] = 0; m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
    mu_r, mu_e = real.reshape(-1, 3).mean(0), rec.reshape(-1, 3).mean(0)          # global colour match render->real
    e2 = np.clip(edit.astype(np.float32) + (mu_r - mu_e), 0, 255)
    return (m * e2 + (1 - m) * real).astype(np.uint8)


res, rows, t0 = [], [], time.time()
for i in idx:
    real = cv2.cvtColor(cv2.imdecode(np.frombuffer(z["jpg"][i], np.uint8), 1), cv2.COLOR_BGR2RGB)
    F = Face(real); rec = F.render(0, 0); g0 = gaze(rec)
    p = np.zeros(2); h = 0.01                       # measure d(pitch,yaw)/d(dx,dy) per frame with 2 probe renders
    J = np.stack([(gaze(F.render(h, 0)) - g0) / h, (gaze(F.render(0, -h)) - g0) / -h], 1)
    g = g0.copy(); best = (np.linalg.norm(g0), p.copy(), rec, g0)
    for _ in range(ITERS):
        step = np.linalg.lstsq(J, -g, rcond=None)[0]; step = np.clip(step, -0.03, 0.03)
        p2 = np.clip(p + step, -0.045, 0.045); im = F.render(*p2); g2 = gaze(im)
        dp, dg = p2 - p, g2 - g
        if np.linalg.norm(dp) > 1e-6: J += np.outer(dg - J @ dp, dp) / (dp @ dp)
        p, g = p2, g2
        if np.linalg.norm(g) < best[0]: best = (np.linalg.norm(g), p.copy(), im, g.copy())
        if np.linalg.norm(g) < 1.5: break
    _, p, edit, g = best
    pst = paste(real, rec, edit); gp = gaze(pst)
    r = dict(i=int(i), real=gaze(real).round(1).tolist(), recon=g0.round(1).tolist(), edit=g.round(1).tolist(),
             pasted=gp.round(1).tolist(), offset=p.round(4).tolist())
    res.append(r); print(r, flush=True)
    sh = lambda im: cv2.resize(im[110:330, 70:442], (372, 220))
    rows.append(np.hstack([sh(real), sh(rec), sh(edit), sh(pst)]))
    cv2.imwrite(f"{OUT}/f{i:03d}.png", cv2.cvtColor(np.hstack([real, pst]), cv2.COLOR_RGB2BGR))

for k in range(0, len(rows), 10):
    cv2.imwrite(f"{OUT}/grid{k // 10}.jpg", cv2.cvtColor(np.vstack(rows[k:k + 10]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
nrm = lambda k: np.median([np.linalg.norm(r[k]) for r in res])
summ = {k: round(float(nrm(k)), 1) for k in ["real", "recon", "edit", "pasted"]}
summ["sec_per_frame"] = round((time.time() - t0) / N, 1)
json.dump(dict(summary=summ, frames=res), open(f"{OUT}/result.json", "w"), indent=1)
print("median degrees from camera:", summ, "| grid cols: real | LP recon | LP edit | eye-pasted into real")
