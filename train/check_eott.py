"""Quality gate for EOTT (after build_eott.py). For each person: which tracker->camera axis signs and which clock offset make the
Tobii labels agree best with our gaze estimator? A correct reading must peak near offset 0 and reach MPII-unseen-level agreement
(trusted unseen MPII person p13: yaw corr 0.95, pitch 0.86; Columbia in-range: yaw 0.89, pitch 0.66).

  .venv/bin/python train/check_eott.py P_01 [P_02 ...]
"""
import os, sys, numpy as np, torch, torchvision, torch.nn as nn
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{R}/data_raw/eott"
m = torchvision.models.resnet18(); m.fc = nn.Linear(512, 2); m.load_state_dict(torch.load(f"{R}/train/outputs/gaze/gaze_best.pt", map_location="cpu")); m.eval()
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
for pid in ([] if "--write" in sys.argv else [a for a in sys.argv[1:] if a.startswith("P_")]):
    z = np.load(f"{D}/raw_{pid}.npz"); X = z["X"]
    with torch.no_grad():
        P = np.concatenate([m(torch.from_numpy(((X[i:i + 256].astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))).numpy() for i in range(0, len(X), 256)])
    rows = []
    for k in [f for f in z.files if f.startswith("y")]:
        var, off = k.split("_off"); ok = z["ok_off" + off]; Y = z[k][ok]; Q = P[ok]
        if ok.sum() < 30: continue
        cp, cy = np.corrcoef(Q[:, 0], Y[:, 0])[0, 1], np.corrcoef(Q[:, 1], Y[:, 1])[0, 1]
        rows.append((min(cp, cy), var, float(off), cp, cy, int(ok.sum()), np.degrees(np.std(Y, 0))))
    rows.sort(reverse=True)
    print(f"== {pid}: {len(X)} patches")
    for r in rows[:6]: print(f"  signs {r[1]} offset {r[2]:+.2f}s  corr pitch {r[3]:.3f} yaw {r[4]:.3f}  n={r[5]}  label spread pitch {r[6][0]:.1f} yaw {r[6][1]:.1f} deg")
    best = rows[0]; same = [r for r in rows if r[1] == best[1]]
    print("  offset curve for best signs:", " ".join(f"{r[2]:+.2f}:{r[0]:.2f}" for r in sorted(same, key=lambda r: r[2])))


def finalize(pid, P, z, X, signs=None, min_corr=0.8, max_bias=10.0):
    """Write the trainer file for one person using the best clock offset for the fixed axis signs; drop the person if agreement is weak."""
    import cv2, json
    best = None
    for k in [f for f in z.files if f.startswith("y") and (signs is None or f.startswith(signs + "_off"))]:
        off = k.split("_off")[1]; ok = z["ok_off" + off]
        if ok.sum() < 30: continue
        c = min(np.corrcoef(P[ok, 0], z[k][ok, 0])[0, 1], np.corrcoef(P[ok, 1], z[k][ok, 1])[0, 1])
        if best is None or c > best[0]: best = (c, k, off)
    rep = dict(pid=pid, corr=round(float(best[0]), 3) if best else None, offset=best[2] if best else None)
    if not best or best[0] < min_corr: rep["kept"] = False; print("  DROP", rep); return rep
    ok = z["ok_off" + best[2]]; s = np.where(ok)[0]; bias = np.degrees(np.median(P[s] - z[best[1]][s], 0)); rep["signs"] = best[1].split("_off")[0]
    if np.abs(bias).max() > max_bias: rep.update(kept=False, bias_deg=bias.round(1).tolist()); print("  DROP (bias)", rep); return rep
    g = "et" + pid.replace("P_", "")
    J = np.array([cv2.imencode(".jpg", X[i][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for i in s], dtype=object)
    np.savez(f"{D}/eott_{pid}.npz", **{g + "_jpg": J, g + "_y": np.concatenate([z[best[1]][s], z["head"][s]], 1).astype(np.float32)})
    rep.update(kept=True, n=int(len(s)), bias_deg=np.degrees(np.median(P[s] - z[best[1]][s], 0)).round(1).tolist()); print("  KEEP", rep); return rep


if "--write" in sys.argv:
    import json
    for pid in [a for a in sys.argv[1:] if a.startswith("P_")]:
        z = np.load(f"{D}/raw_{pid}.npz"); X = z["X"]
        with torch.no_grad():
            P = np.concatenate([m(torch.from_numpy(((X[i:i + 256].astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))).numpy() for i in range(0, len(X), 256)])
        r = finalize(pid, P, z, X); open(f"{D}/report.jsonl", "a").write(json.dumps(r) + "\n")
