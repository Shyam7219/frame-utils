"""Quality gate for GazeCapture labels: which axis signs + focal scale make the dot-based labels agree with our gaze estimator,
per person and pooled. Writes nothing unless --write (then: per person corr >= 0.8 and |bias| <= 10 deg, like EOTT)."""
import os, sys, glob, json, numpy as np, torch, torchvision, torch.nn as nn, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{R}/data_raw/gc_out"
m = torchvision.models.resnet18(); m.fc = nn.Linear(512, 2); m.load_state_dict(torch.load(f"{R}/train/outputs/gaze/gaze_best.pt", map_location="cpu")); m.eval()
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
def est(X):
    with torch.no_grad(): return np.concatenate([m(torch.from_numpy(((X[i:i + 256].astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))).numpy() for i in range(0, len(X), 256)])
files = sorted(glob.glob(f"{D}/raw_*.npz")); Z = {os.path.basename(f)[4:-4]: np.load(f) for f in files}; P = {s: est(z["X"]) for s, z in Z.items()}
keys = [k for k in next(iter(Z.values())).files if k.startswith("y")]
print(f"{len(Z)} people, {sum(len(p) for p in P.values())} frames")
rows = []
for k in keys:
    Q = np.concatenate([P[s] for s in Z]); Y = np.concatenate([Z[s][k] for s in Z])
    c = [np.corrcoef(Q[:, i], Y[:, i])[0, 1] for i in (0, 1)]; sl = [np.polyfit(Y[:, i], Q[:, i], 1)[0] for i in (0, 1)]
    rows.append((min(c), k, c, sl, np.degrees(np.median(Q - Y, 0))))
rows.sort(key=lambda r: -r[0])
for r in rows[:8]: print(f"  {r[1]:14s} corr pitch {r[2][0]:.3f} yaw {r[2][1]:.3f} | slope {r[3][0]:.2f} {r[3][1]:.2f} | bias {r[4][0]:+.1f} {r[4][1]:+.1f} deg")
best = rows[0][1]; per = []
for s in Z:
    Y = Z[s][best]; Q = P[s]; c = min(np.corrcoef(Q[:, i], Y[:, i])[0, 1] for i in (0, 1)); b = np.degrees(np.median(Q - Y, 0))
    per.append((s, len(Y), round(float(c), 3), b.round(1).tolist(), str(Z[s]["device"])))
ok = [p for p in per if p[2] >= 0.8 and max(abs(x) for x in p[3]) <= 10]
print(f"best {best}: per-person pass {len(ok)}/{len(per)}; median corr {np.median([p[2] for p in per]):.3f}")
for p in sorted(per, key=lambda p: p[2])[:6]: print("   worst", p)
if "--write" in sys.argv:
    for s, n, c, b, dev in ok:
        z = Z[s]; g = "gc" + s; J = np.array([cv2.imencode(".jpg", x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for x in z["X"]], dtype=object)
        np.savez(f"{D}/gc_{s}.npz", **{g + "_jpg": J, g + "_y": np.concatenate([z[best], z["head"]], 1).astype(np.float32)})
    json.dump(dict(best=best, per=per, kept=[p[0] for p in ok]), open(f"{D}/report.json", "w"), indent=1); print("written", len(ok))
