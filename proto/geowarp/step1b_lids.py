# Step 1b: data-driven lid model. For every upper/lower lid contour point j (MediaPipe), fit its eye-local displacement
# (px) as a linear function of the iris displacement (dx, dy) from the camera-look position, on dots2 + camera frames
# (dots1 = test frames are held out). Also re-fits the camera-look target with the chosen iris estimator.
# usage: .venv/bin/python proto/geowarp/step1b_lids.py [ref|mix|mp]
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
method = sys.argv[1] if len(sys.argv) > 1 else "ref"
T, img = load_truth(); seg = T["seg"]; N = len(seg)
C = np.load(f"{OUT}/obs_cache.npz"); P = C["P"]; U = json.load(open(f"{OUT}/user.json"))
cam = [i for i in range(N) if seg[i].startswith("camera")]
fit = [i for i in range(N) if seg[i] == "dots2"] + cam
obs = {i: observe(img(i), P[i], U["rho"], method) for i in fit}
out = dict(method=method, c_local=[], lid_B=[], lid_r2=[])
for e in range(2):
    S = np.array([obs[i][e].s for i in fit])
    iris = np.array([obs[i][e].to_local(obs[i][e].c) for i in fit]) * S[:, None]
    cl = np.median(np.array([obs[i][e].to_local(obs[i][e].c) for i in cam]), 0); out["c_local"].append(cl.tolist())
    X = np.c_[iris - cl * S[:, None]]                                       # iris displacement from camera look (px)
    lids = np.array([np.r_[obs[i][e].to_local(obs[i][e].up), obs[i][e].to_local(obs[i][e].lo)] for i in fit]) * S[:, None, None]  # (n, 18, 2)
    Y = lids - lids[[fit.index(i) for i in cam]].mean(0)
    Xa = np.c_[X, np.ones(len(X))]; lam = float(os.environ.get('GW_LAM', '0.05')) * len(X)
    B = np.linalg.solve(Xa.T @ Xa + np.diag([lam, lam, 0]), Xa.T @ Y.reshape(len(X), -1))     # ridge (3, 36)
    pred = Xa @ B; r2 = 1 - ((Y.reshape(len(X), -1) - pred) ** 2).sum(0) / ((Y.reshape(len(X), -1) - Y.reshape(len(X), -1).mean(0)) ** 2).sum(0)
    out["lid_B"].append(B[:2].reshape(2, 18, 2).tolist())     # [dx|dy][point][x|y]
    out["lid_r2"].append(np.round(r2.reshape(18, 2), 2).tolist())
    Bm = B[:2].reshape(2, 18, 2)
    print(f"eye {e} target {cl.round(4)}  iris disp range px x {np.ptp(X[:, 0]):.1f} y {np.ptp(X[:, 1]):.1f}")
    print("  upper-lid y per iris dy (apex pts 3..5):", Bm[1, 3:6, 1].round(2), " per iris dx:", Bm[0, 3:6, 1].round(2))
    print("  upper-lid x per iris dx (pts 2..6):", Bm[0, 2:7, 0].round(2))
    print("  lower-lid y per iris dy (apex):", Bm[1, 12:15, 1].round(2), " r2 upper y:", np.round(r2.reshape(18, 2)[1:8, 1], 2))
U.update(lid_model=out, c_local=out["c_local"], method=method)
json.dump(U, open(f"{OUT}/user.json", "w"), indent=1)
