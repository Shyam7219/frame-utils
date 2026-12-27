# Independent gaze check on pulled teacher renders: ptgaze ETH-XGaze ResNet18 (benchdata/eth_xgaze_resnet18.onnx),
# a different network from the VGG estimator used inside the kernel. 512 crops are GazeNeRF-normalised
# (focal 1400 @ 680 mm); this model wants ETH 224 crops (focal 960 @ 600 mm) -> centre crop 288 px, resize to 224.
# usage: .venv/bin/python train/kaggle_gg_person/indep_check.py <test_raw512.npz>
import sys, os, json
import numpy as np, cv2, onnxruntime as ort
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J3 = ort.InferenceSession(f"{R}/benchdata/eth_xgaze_resnet18.onnx", providers=["CPUExecutionProvider"])
CROP = int(round(224 / ((960 / 600) / (1400 / 680))))   # 288 px of the 512 crop


def gaze(rgb):
    o = (512 - CROP) // 2; f = cv2.resize(rgb[o:o + CROP, o:o + CROP], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return J3.run(None, {"image": ((f - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)})[0][0]


z = np.load(sys.argv[1]); out = {}
G = {k: np.stack([gaze(im) for im in z[k]]) for k in z.files if k != "frame"}
for k, g in G.items():
    out[k] = dict(mean_deg=np.degrees(g.mean(0)).round(1).tolist(), dist_from_camera_deg_mean=float(np.degrees(np.linalg.norm(g, axis=1)).mean()),
                  dist_from_camera_deg_median=float(np.degrees(np.median(np.linalg.norm(g, axis=1)))))
    if k != "real": out[k]["vs_real_deg_mean"] = float(np.degrees(np.linalg.norm(g - G["real"], axis=1)).mean())
print(json.dumps(out, indent=1))
