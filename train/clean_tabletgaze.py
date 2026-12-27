"""Clean TabletGaze labels with our gaze estimator (ResNet18, 5.2 deg on unseen MPII people).

Why: the converter's labels are noisy (estimator-vs-label correlation 0.5 vs 0.9+ on MPII / mydots) because dot timing drifts
(D = (video length - start) / 35 is too long when the recording runs on) and the tablet geometry (bezel, FOV) is assumed.
Per person: shift the gaze labels by the median (prediction - label) offset (fixes geometry bias), then keep only frames whose
corrected label agrees with the prediction within THR degrees (drops frames labelled with the wrong dot).
Head-pose columns (y[:, 2:]) are untouched.

  python train/clean_tabletgaze.py [IN_DIR] [OUT_DIR] [THR_DEG]
"""
import sys, os, glob, json
import numpy as np, cv2, torch, torchvision, torch.nn as nn

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = sys.argv[1] if len(sys.argv) > 1 else f"{R}/data_raw/tabletgaze"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{R}/data_raw/tabletgaze_clean"
THR = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(os.cpu_count())
m = torchvision.models.resnet18(); m.fc = nn.Linear(512, 2)
m.load_state_dict(torch.load(f"{R}/train/outputs/gaze/gaze_best.pt", map_location="cpu")); m.eval()
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def pred(J):
    out = []
    for i in range(0, len(J), 256):
        X = np.stack([((cv2.imdecode(np.frombuffer(b, np.uint8), 1)[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1) for b in J[i:i + 256]])
        with torch.no_grad(): out.append(m(torch.from_numpy(X)).numpy())
    return np.concatenate(out)


def vec(py):
    return np.stack([np.cos(py[:, 0]) * np.sin(py[:, 1]), np.sin(py[:, 0]), np.cos(py[:, 0]) * np.cos(py[:, 1])], 1)


rep = {}
for f in sorted(glob.glob(f"{IN}/tabletgaze_*.npz")):
    o = f"{OUT}/{os.path.basename(f)}"
    if os.path.exists(o): continue
    z = np.load(f, allow_pickle=True); k = [x[:-2] for x in z.files if x.endswith("_y")][0]
    J, Y = z[k + "_jpg"], z[k + "_y"].astype(np.float32)
    P = pred(J)
    bias = np.median(P - Y[:, :2], 0)
    Yc = Y.copy(); Yc[:, :2] += bias
    err = np.degrees(np.arccos(np.clip((vec(P) * vec(Yc[:, :2])).sum(1), -1, 1)))
    keep = err < THR
    c0 = np.mean([np.corrcoef(P[:, i], Y[:, i])[0, 1] for i in (0, 1)])
    c1 = np.mean([np.corrcoef(P[keep, i], Yc[keep, i])[0, 1] for i in (0, 1)])
    np.savez(o, **{k + "_jpg": J[keep], k + "_y": Yc[keep]})
    rep[k] = dict(n=int(len(J)), kept=int(keep.sum()), bias_deg=np.degrees(bias).round(2).tolist(), corr_before=round(float(c0), 3), corr_after=round(float(c1), 3))
    print(k, rep[k], flush=True)
json.dump(rep, open(f"{OUT}/clean_report.json", "w"), indent=1)
if rep:
    n = sum(r["n"] for r in rep.values()); kp = sum(r["kept"] for r in rep.values())
    print(f"TOTAL kept {kp}/{n} ({kp / n:.0%}) | corr before {np.mean([r['corr_before'] for r in rep.values()]):.3f} after {np.mean([r['corr_after'] for r in rep.values()]):.3f}")
