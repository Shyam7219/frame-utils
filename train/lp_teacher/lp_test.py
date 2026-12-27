# LivePortrait pupil-edit teacher test (local, Mac MPS). Personal use only; nothing uploaded.
# For N of Shyam's GazeNeRF-normalised 512 crops: LP reconstruction + pupil-offset sweep on the eyeball
# keypoints, then gaze of each output by the independent ETH-XGaze ResNet18 ONNX.
# usage: ext/lpvenv/bin/python train/lp_teacher/lp_test.py [N] [pad]
import sys, os, json, time
import numpy as np, cv2, torch, onnxruntime as ort
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LP = f"{R}/ext/LivePortrait"; sys.path.insert(0, LP)
from src.config.inference_config import InferenceConfig
from src.live_portrait_wrapper import LivePortraitWrapper

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
PAD = int(sys.argv[2]) if len(sys.argv) > 2 else 104
OUT = f"{R}/logs/lp_test"; os.makedirs(OUT, exist_ok=True)
EYE_KP = [11, 15]                       # LP implicit keypoints that carry the eyeballs (as used by AdvancedLivePortrait)
SWEEP = [-0.03, -0.02, -0.01, 0.01, 0.02, 0.03]   # offset on exp[..., 1] (vertical)

J3 = ort.InferenceSession(f"{R}/benchdata/eth_xgaze_resnet18.onnx", providers=["CPUExecutionProvider"])
CROP = int(round(224 / ((960 / 600) / (1400 / 680))))


def gaze(rgb):  # rgb 512 normalised crop -> (pitch, yaw) rad; (0,0) = camera
    o = (512 - CROP) // 2; f = cv2.resize(rgb[o:o + CROP, o:o + CROP], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return J3.run(None, {"image": ((f - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)})[0][0]


cfg = InferenceConfig(); cfg.flag_use_half_precision = False; cfg.flag_force_cpu = os.environ.get("LP_CPU", "1") == "1"  # MPS crashes on macOS 14 + torch 2.15
W = LivePortraitWrapper(cfg)
z = np.load(f"{R}/logs/gg_shyam_upload/gg_shyam.npz", allow_pickle=True)
idx = np.linspace(0, len(z["jpg"]) - 1, N).astype(int)


def render(rgb512):
    big = cv2.copyMakeBorder(rgb512, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT)
    x = W.prepare_source(big)
    f_s = W.extract_feature_3d(x); ki = W.get_kp_info(x); x_s = W.transform_keypoint(ki)
    outs = {}
    for d in [0.0] + SWEEP:
        k2 = dict(ki); e = ki["exp"].clone(); e[:, EYE_KP, 1] += d; k2["exp"] = e
        x_d = W.stitching(x_s, W.transform_keypoint(k2))
        o = W.parse_output(W.warp_decode(f_s, x_s, x_d)["out"])[0]      # 512 for the padded canvas
        s = o.shape[0] / big.shape[0]; a, b = int(round(PAD * s)), int(round((PAD + 512) * s))
        outs[d] = cv2.resize(o[a:b, a:b], (512, 512), interpolation=cv2.INTER_CUBIC)
    return outs


rows, res, t0 = [], [], time.time()
for i in idx:
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(z["jpg"][i], np.uint8), 1), cv2.COLOR_BGR2RGB)
    outs = render(rgb)
    g = {"real": np.degrees(gaze(rgb)).round(1).tolist()}
    g.update({f"{d:+.2f}": np.degrees(gaze(o)).round(1).tolist() for d, o in outs.items()})
    res.append(dict(i=int(i), head_deg=np.degrees(z["meta"][i, 2:4]).round(1).tolist(), gaze=g))
    sh = lambda im: cv2.resize(im[96:416, 48:464], (312, 240))
    rows.append(np.hstack([sh(rgb)] + [sh(outs[d]) for d in [0.0] + SWEEP]))
    print(i, g, flush=True)

cv2.imwrite(f"{OUT}/grid.jpg", cv2.cvtColor(np.vstack(rows[:10]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
if len(rows) > 10: cv2.imwrite(f"{OUT}/grid2.jpg", cv2.cvtColor(np.vstack(rows[10:]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)
print("cols: real | recon | " + " | ".join(f"{d:+.2f}" for d in SWEEP), "| sec/img", round((time.time() - t0) / N, 2))
