"""SaccadeJS raw -> verified trainer files.

Label model = real screen geometry, fitted per person from 144 fixation dots (like EOTT, but screen size / camera offset /
distance are LEARNED instead of measured):
    target_mm = (sx*(x%-.5)*SW + xoff,  y%*SW*aspect + above,  0)     camera at the origin, screen in the camera plane
    eye_mm    = D * (eye direction from our own face tracking, per frame)  -> head motion is handled per frame
    gaze      = unit(target_mm - eye_mm)
SW, above, xoff, D are fitted (robust soft-L1) to the MEAN of two independent estimators (ours + ETH-XGaze); aspect comes
from the participant's browser window; the screen-x sign sx is fixed for the whole population (majority vote).
Gates per person (nothing kept on trust):
  * both estimators must follow the fitted geometry: corr >= MIN_EACH per axis, mean of the two >= MIN_MEAN;
  * median residual <= MAX_RES deg; fitted geometry physically plausible (inside the bounds, not stuck on one);
  * frames where BOTH estimators are > OUTLIER deg from the geometry are dropped (looked away / tracker failure).
Writes data_raw/saccadejs/sj/sj_<shard>.npz (keys sj<pid>_jpg / sj<pid>_y, held-out people as sh<pid>) + report.json.
  .venv/bin/python train/finalize_saccadejs.py
"""
import os, sys, glob, json, csv, numpy as np
from scipy.optimize import least_squares
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{R}/data_raw/saccadejs"; RAW = f"{D}/raw"; OUT = f"{D}/sj"; os.makedirs(OUT, exist_ok=True)
MIN_EACH, MIN_MEAN, MAX_RES, OUTLIER, SHARD = 0.7, 0.8, 4.0, 6.0, 100
LO, HI = np.array([150, -80, -200, 250.]), np.array([700, 150, 200, 1200.])
HELD = {l.split(",")[1] for l in open(f"{D}/saccadejs-heldout-videos-index.csv").read().split("\n")[1:] if l}
PART = {r["participant"]: r for r in csv.DictReader(open(f"{D}/participants.csv"))}


def unit(v): return v / np.linalg.norm(v, axis=1, keepdims=True)
def cam_ang(g): v = -g; return np.stack([np.arcsin(np.clip(v[:, 1], -1, 1)), np.arctan2(v[:, 0], v[:, 2])], 1)   # same convention as ca/cb


def gaze(th, t, fwd, asp, sx):
    SW, above, xoff, Dd = th
    tgt = np.stack([sx * (t[:, 0] / 100 - .5) * SW + xoff, t[:, 1] / 100 * SW * asp + above, np.zeros(len(t))], 1)
    return unit(tgt - Dd * fwd)


def fit(z, pid, sx):
    t, c, fwd = z["tgt"], (z["ca"] + z["cb"]) / 2, z["Rn"][:, 2, :]
    p = PART.get(pid, {}); asp = float(p.get("screen_height") or 9) / float(p.get("screen_width") or 16)
    r = least_squares(lambda th: (cam_ang(gaze(th, t, fwd, asp, sx)) - c).ravel(), x0=[340, 15, 0, 550], bounds=(LO, HI),
                      loss="soft_l1", f_scale=np.radians(2), x_scale=[100, 30, 50, 150], diff_step=1e-3)
    return r, gaze(r.x, t, fwd, asp, sx)


def corr2(a, b): return [float(np.corrcoef(a[:, k], b[:, k])[0, 1]) for k in (0, 1)]


def main():
    for f in glob.glob(f"{OUT}/sj_*.npz") + glob.glob(f"{OUT}/sx_*.npz"): os.remove(f)
    pids = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{RAW}/*.npz") if not f.endswith(".tmp.npz"))
    Z = {}
    for p in pids:
        z = np.load(f"{RAW}/{p}.npz", allow_pickle=True)
        if "empty" not in z.files: Z[p] = z
    # population screen-x sign from the first 60 people (whichever sign fits better more often)
    votes = [np.sign(fit(Z[p], p, -1)[0].cost - fit(Z[p], p, 1)[0].cost) for p in list(Z)[:60]]   # +1 -> sx=+1 fits better
    SX = 1 if np.sum(votes) > 0 else -1
    print(f"people with data {len(Z)} / {len(pids)} | screen-x sign {SX} (votes {int(np.sum(np.array(votes) > 0))}+ / {int(np.sum(np.array(votes) < 0))}-)", flush=True)
    rep, buf, shard = [], {}, 0
    xb, xs = {}, 0
    def xflush():
        nonlocal xb, xs
        if xb: np.savez(f"{OUT}/sx_{xs:03d}.npz", **xb); xs += 1; xb = {}
    def flush():
        nonlocal buf, shard
        if buf: np.savez(f"{OUT}/sj_{shard:03d}.npz", **buf); shard += 1; buf = {}
    for pid, z in Z.items():
        r, g = fit(z, pid, SX); pc = cam_ang(g)
        co, ce = corr2(pc, z["ca"]), corr2(pc, z["cb"]); res = np.degrees(np.linalg.norm(pc - (z["ca"] + z["cb"]) / 2, axis=1))
        s = dict(pid=pid, heldout=pid in HELD, n=len(pc), geo=r.x.round(0).tolist(), corr_ours=np.round(co, 3).tolist(), corr_ethx=np.round(ce, 3).tolist(),
                 res_med=round(float(np.median(res)), 2), range_deg=np.degrees(np.ptp(pc, 0)).round(1).tolist())
        on_bound = np.any(np.isclose(r.x, LO, rtol=0, atol=1) | np.isclose(r.x, HI, rtol=0, atol=1))
        why = [w for w, bad in (("corr", min(co + ce) < MIN_EACH or min((co[0] + ce[0]) / 2, (co[1] + ce[1]) / 2) < MIN_MEAN),
                                ("residual", s["res_med"] > MAX_RES), ("geometry", on_bound)) if bad]
        if why:
            s.update(kept=False, why=why); rep.append(s)
            # appearance-only reserve (round 7): dot labels failed, but if the two estimators agree with EACH OTHER the frames are
            # still real faces with a usable gaze reading -> label = mean estimator reading, trainer turns its label loss off (sx*)
            ag = corr2(z["ca"], z["cb"]); dd = np.degrees(np.linalg.norm(z["ca"] - z["cb"], axis=1))
            ok = dd < 6   # per frame: both independent estimators within 6 deg of each other
            if ok.sum() >= 50 and np.degrees(np.abs(np.median(z["ca"] - z["cb"], 0))).max() <= 10 and pid not in HELD:
                c = (z["ca"] + z["cb"]) / 2
                v = np.stack([np.cos(c[:, 0]) * np.sin(c[:, 1]), np.sin(c[:, 0]), np.cos(c[:, 0]) * np.cos(c[:, 1])], 1)   # = -g (camera space)
                gn = np.einsum("nij,nj->ni", z["Rn"], v)
                lab = np.stack([np.arcsin(np.clip(gn[:, 1], -1, 1)), np.arctan2(gn[:, 0], gn[:, 2])], 1)
                xb[f"sx{pid}_jpg"] = z["jpg"][ok]; xb[f"sx{pid}_y"] = np.concatenate([lab, z["head"]], 1)[ok].astype(np.float32); s["reserve"] = int(ok.sum())
                if sum(q.endswith("_y") for q in xb) >= SHARD: xflush()
            continue
        ra = np.degrees(np.linalg.norm(z["ca"] - pc, axis=1)); rb = np.degrees(np.linalg.norm(z["cb"] - pc, axis=1)); keep = ~((ra > OUTLIER) & (rb > OUTLIER))
        gn = -np.einsum("nij,nj->ni", z["Rn"], g)   # camera gaze -> FAZE-normalised label (gn = -Rn g)
        lab = np.stack([np.arcsin(np.clip(gn[:, 1], -1, 1)), np.arctan2(gn[:, 0], gn[:, 2])], 1)
        Y = np.concatenate([lab, z["head"]], 1)[keep].astype(np.float32)
        if keep.sum() < 20: s.update(kept=False, why=["outliers"]); rep.append(s); continue   # all frames dropped -> empty person crashed training
        s.update(kept=True, frames=int(keep.sum())); rep.append(s)
        k = ("sh" if pid in HELD else "sj") + pid; buf[k + "_jpg"] = z["jpg"][keep]; buf[k + "_y"] = Y
        if sum(q.endswith("_y") for q in buf) >= SHARD: flush()
    flush(); xflush(); json.dump(rep, open(f"{D}/report.json", "w"))
    kept = [s for s in rep if s["kept"]]
    print("KEPT", len(kept), "/", len(rep), "people,", sum(s["frames"] for s in kept), "frames | held-out kept", sum(s["heldout"] for s in kept), flush=True)
    for key in ("res_med", "range_deg", "corr_ours", "corr_ethx", "geo"):
        if kept: a = np.array([s[key] for s in kept], float); print(f"  {key}: median {np.median(a, 0).round(2)}  p10 {np.percentile(a, 10, 0).round(2)}  p90 {np.percentile(a, 90, 0).round(2)}")
    print("  appearance-only reserve (sx):", sum(1 for x in rep if x.get("reserve")), "people,", sum(x.get("reserve", 0) for x in rep), "frames")
    from collections import Counter; print("  drop reasons:", Counter(w for s in rep if not s["kept"] for w in s["why"]))


if __name__ == "__main__":
    main()
