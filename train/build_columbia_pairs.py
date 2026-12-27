"""Columbia Gaze EXACT pairs: for every person and head pose, each of the 20 gaze photos is paired with the SAME person's
(0V, 0H) photo at the SAME head pose (= looking straight into the camera). 56 people x 5 head poses x 20 = 5,600 pairs.

Input: data_raw/columbia/columbia_<pid>.npz written by check_columbia.py (FAZE two-eye patches 256x64, labels
[gaze pitch, gaze yaw, head pitch, head yaw] in radians, sign variant '+1-1' chosen by the estimator check).
Those files hold the (0,0) photos, but not which head pose a row belongs to, so the trainer could only make near-pairs
across head poses. Rows are in sorted-filename order; this script re-reads the filenames from data_raw/columbia_src and
checks every row's gaze label against its filename (V, H) before trusting the head-pose grouping.

Output: data_raw/columbia_pairs/cg_exact_pairs.npz in the teacher-pair format inner_twoeye.py reads for lp_pairs.npz:
  cx<pid>_jpg  (source patch jpg bytes)    cx<pid>_tjpg (camera-look patch, same person + head pose)
  cx<pid>_y    (4: source labels)          cx<pid>_ty   (4: target labels; gaze exactly 0, 0)
  extra: cx<pid>_PVH (int16: head pose, gaze V, gaze H in Columbia degrees), cx<pid>_shift_px (eye misalignment src vs tgt),
         cx<pid>_tdev (estimator: how far the target's gaze is from the person's own camera-look median, deg)
The file name deliberately does NOT match the 'columbia_*.npz' / 'lp_pairs.npz' globs, so no current run picks it up by accident.

  .venv/bin/python train/build_columbia_pairs.py            # ~4 min CPU (8 cores)
"""
import os, re, sys, glob, json, numpy as np, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{R}/data_raw/columbia"; SRC = f"{R}/data_raw/columbia_src/Columbia Gaze Data Set"; OUT = f"{R}/data_raw/columbia_pairs"
PAT = re.compile(r"(\d{4})_(\d)m_(-?\d+)P_(-?\d+)V_(-?\d+)H\.jpg$")
dec = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]


def shift(a, b):   # eye-region misalignment between two patches (phase correlation on gray), px
    g = lambda x: cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(g(a), g(b), cv2.createHanningWindow((256, 64), cv2.CV_32F)); return float(np.hypot(dx, dy))


def estimator():
    import torch, torchvision, torch.nn as nn
    m = torchvision.models.resnet18(); m.fc = nn.Linear(512, 2)
    m.load_state_dict(torch.load(f"{R}/train/outputs/gaze/gaze_best.pt", map_location="cpu")); m.eval()
    MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
    def run(X):
        with torch.no_grad():
            return np.concatenate([m(torch.from_numpy(((X[i:i + 128].astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))).numpy()
                                   for i in range(0, len(X), 128)])
    return run


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); est = estimator()
    files = sorted(glob.glob(f"{D}/columbia_*.npz")); out, rep = {}, {"people": 0, "pairs": 0, "label_mismatch": 0, "per_pose": {}}
    allP, allY, allH, allS, allT, allYaw, allPose = [], [], [], [], [], [], []
    for f in files:
        z = np.load(f, allow_pickle=True); g = [k[:-2] for k in z.files if k.endswith("_y")][0]; pid = g[2:]
        J, Y = z[g + "_jpg"], z[g + "_y"].astype(np.float32)
        names = sorted(os.listdir(f"{SRC}/{pid}")) if os.path.isdir(f"{SRC}/{pid}") else []
        pvh = np.array([[int(m.group(3)), int(m.group(4)), int(m.group(5))] for m in map(PAT.search, names) if m], np.int16)
        assert len(pvh) == len(Y), f"{pid}: {len(pvh)} files vs {len(Y)} rows (a failed photo would shift the order)"
        bad = np.abs(Y[:, :2] - np.radians(pvh[:, 1:] * [1, -1])).max(1) > 1e-4   # '+1-1': pitch = V, yaw = -H
        rep["label_mismatch"] += int(bad.sum()); assert not bad.any(), f"{pid}: gaze labels do not match filenames"
        X = np.stack([dec(b) for b in J]); P = est(X)
        cam = (pvh[:, 1] == 0) & (pvh[:, 2] == 0); bias = np.median(P[cam], 0)   # this person's own 'looking at camera' estimate
        src, tgt = [], []
        for hp in sorted(set(pvh[:, 0].tolist())):
            t = np.where((pvh[:, 0] == hp) & cam)[0]; assert len(t) == 1, f"{pid} P={hp}: {len(t)} camera photos"
            for s in np.where((pvh[:, 0] == hp) & ~cam)[0]: src.append(s); tgt.append(t[0])
        src, tgt = np.array(src), np.array(tgt)
        tdev = np.degrees(np.linalg.norm(P[tgt] - bias, axis=1)).astype(np.float32)
        sh = np.array([shift(X[s], X[t]) for s, t in zip(src, tgt)], np.float32)
        ty = Y[tgt].copy(); ty[:, :2] = 0
        k = "cx" + pid
        out.update({k + "_jpg": J[src], k + "_tjpg": J[tgt], k + "_y": Y[src], k + "_ty": ty, k + "_PVH": pvh[src],
                    k + "_shift_px": sh, k + "_tdev": tdev})
        rep["people"] += 1; rep["pairs"] += len(src)
        allP.append(pvh); allY.append(Y); allH.append(sh); allT.append(tdev[::20])
        allYaw.append(np.c_[np.degrees(P[:, 1] - bias[1]), np.degrees(Y[:, 1])]); allPose.append(np.degrees(Y[:, 2:]))
    np.savez(f"{OUT}/cg_exact_pairs.npz", **out)
    pvh, Y, H = np.concatenate(allP), np.concatenate(allY), np.concatenate(allH); T = np.concatenate(allT)
    hdeg = np.degrees(Y[:, 2:])
    for hp in sorted(set(pvh[:, 0].tolist())):
        s = pvh[:, 0] == hp
        rep["per_pose"][int(hp)] = dict(head_pitch_deg=round(float(hdeg[s, 0].mean()), 1), head_yaw_deg=round(float(hdeg[s, 1].mean()), 1),
                                        head_yaw_sd=round(float(hdeg[s, 1].std()), 1))
    py = np.concatenate(allYaw); rep["estimator_vs_label_yaw_corr"] = round(float(np.corrcoef(py[:, 0], py[:, 1])[0, 1]), 3)
    rep["head_yaw_vs_P_corr"] = round(float(np.corrcoef(hdeg[:, 1], pvh[:, 0])[0, 1]), 3)
    rep["gaze_yaw_vs_H_corr"] = round(float(np.corrcoef(np.degrees(Y[:, 1]), pvh[:, 2])[0, 1]), 3)
    rep["shift_px"] = dict(median=round(float(np.median(H)), 2), p90=round(float(np.percentile(H, 90)), 2), over_4px=int((H > 4).sum()))
    rep["target_estimator_dev_deg"] = dict(median=round(float(np.median(T)), 2), p90=round(float(np.percentile(T, 90)), 2), over_8deg=int((T > 8).sum()), n=int(len(T)))
    json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1); print(json.dumps(rep, indent=1))
    print("wrote", f"{OUT}/cg_exact_pairs.npz", f"{os.path.getsize(f'{OUT}/cg_exact_pairs.npz') / 1e6:.0f} MB")
