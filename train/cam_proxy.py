"""Fast eye-contact proxy (same as the trainer's 'cam' val metric): redirect held-out MPII people (p13, p14) to the camera,
measure with our ResNet18 estimator how far the gaze CHANGE misses the needed change. Degrees. Not the lab judge.
usage: .venv/bin/python train/cam_proxy.py ckpt.pt [...]"""
import sys, os, numpy as np, torch, h5py, cv2, torchvision, torch.nn as nn
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/train")
from export_onnx import Redirector
torch.set_num_threads(os.cpu_count())
GN = torchvision.models.resnet18(); GN.fc = nn.Linear(512, 2); GN.load_state_dict(torch.load(f"{R}/train/outputs/gaze/gaze_best.pt", map_location="cpu")); GN.eval()
mu, sd = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
est = lambda x: GN(((x.clamp(-1, 1) + 1) / 2 - mu) / sd)
def prep(x):
    y = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0]); return (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
f = h5py.File(f"{R}/train/mpii_twoeye_256x64.h5", "r"); rng = np.random.default_rng(0); X, Y = [], []
for p in ("p13", "p14"):
    idx = np.sort(rng.choice(len(f[p]["labels"]), 150, replace=False)); X.append(np.stack([prep(x) for x in f[p]["pixels"][idx]])); Y.append(f[p]["labels"][idx])
X, Y = torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y).astype(np.float32))
for ck in sys.argv[1:]:
    m = Redirector(ck).eval(); errs = []
    with torch.no_grad():
        for i in range(0, len(X), 50):
            x = X[i:i + 50]; out, _ = m(x, torch.zeros(len(x), 2))
            d = est(out) - est(x) - (0 - Y[i:i + 50, :2]); errs.append(np.degrees(np.hypot(d[:, 0], d[:, 1]).numpy()))
    print(f"{os.path.basename(ck)}: cam proxy {np.concatenate(errs).mean():.2f} deg", flush=True)
