# Step 3: re-verification. (a) judge agreement on the step-2 frames, (b) forced UPWARD-move stress test (the dots in this
# recording sit near the camera, so step 2 barely moved the iris vertically), (c) seam check at the ROI border,
# (d) gain diagnostic with the final estimator (labelled diagnostic, not used for the headline number).
# usage: .venv/bin/python proto/geowarp/step3_verify.py
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
T, img = load_truth(); seg = T["seg"]; N = len(seg)
C = np.load(f"{OUT}/obs_cache.npz"); P = C["P"]; U = json.load(open(f"{OUT}/user.json")); c1, c2 = np.array(U["c1"]), np.array(U["c2"])
pick = [i for i, (s, k) in enumerate(zip(seg, T["dot"])) if s == "dots1" and k in KS]
res = {}
# (a) agreement: per-frame improvement by judge1 vs judge2
F = json.load(open(f"{OUT}/step2_frames.json"))["frames"]["full_ref"]
imp1 = np.array([r["before_j1"] - r["after_j1"] for r in F]); imp2 = np.array([r["before_j2"] - r["after_j2"] for r in F])
res["agreement"] = dict(improve_j1=imp1.round(1).tolist(), improve_j2=imp2.round(1).tolist(), corr=round(float(np.corrcoef(imp1, imp2)[0, 1]), 2),
                        both_improve=int(((imp1 > 0) & (imp2 > 0)).sum()), only_one=int(((imp1 > 0) ^ (imp2 > 0)).sum()), n=len(F))
print("agreement", res["agreement"], flush=True)
# (b) upward stress: iris forced up by k px from where it is (camera-look x kept), lids on (data model) vs off
zm = lambda im: cv2.resize(im[180:250, 150:370], (440, 140), interpolation=cv2.INTER_CUBIC)
rows = []; up = {}
for i in [pick[0], pick[6], pick[10]]:
    rgb = img(i); obs = observe(rgb, P[i], U["rho"], "ref"); base = [judge1(rgb), judge2(rgb)]
    row = [zm(rgb)]; up[int(T["dot"][i])] = {}
    for k in [2, 4, 6, 8]:
        for lids in [True, False]:
            tg = [ob.c + np.array([0, -k]) for ob in obs]
            out = apply(rgb, obs, tg, U, lids=lids)
            a1, a2 = judge1(out), judge2(out)
            up[int(T["dot"][i])][f"up{k}px_lids{int(lids)}"] = dict(d_pitch_j1=round(float(a1[0] - base[0][0]), 2), d_pitch_j2=round(float(a2[0] - base[1][0]), 2),
                                                                   d_yaw_j1=round(float(a1[1] - base[0][1]), 2), d_yaw_j2=round(float(a2[1] - base[1][1]), 2))
            if k in (4, 8): row.append(zm(out))
    rows.append(np.hstack(row))
cv2.imwrite(f"{OUT}/upward_stress.jpg", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
res["upward"] = up; print("upward", json.dumps(up), flush=True)
# (c) seam: output must equal input on the ROI border ring (field = identity there)
mx = 0
for i in pick:
    rgb = img(i); obs = observe(rgb, P[i], U["rho"], "ref"); tg = [ob.to_img(U["c_local"][e]) for e, ob in enumerate(obs)]
    out = apply(rgb, obs, tg, U)
    for e, ob in enumerate(obs):
        *_, (xa, ya, xb, yb) = warp_eye(rgb, ob, ob.c, tg[e], U, e)
        ring = np.ones((yb - ya, xb - xa), bool); ring[2:-2, 2:-2] = False
        mx = max(mx, float(np.abs(out[ya:yb, xa:xb].astype(int) - rgb[ya:yb, xa:xb].astype(int))[ring].max()))
res["seam_max_abs_diff_on_roi_border"] = mx; print("seam", mx, flush=True)
# (d) gain diagnostic with the final estimator
gd = {}
for gain in [1.0, 1.5, 2.0]:
    e1, e2 = [], []
    for i in pick:
        rgb = img(i); obs = observe(rgb, P[i], U["rho"], "ref")
        tg = [ob.c + gain * (ob.to_img(U["c_local"][e]) - ob.c) for e, ob in enumerate(obs)]
        out = apply(rgb, obs, tg, U); e1.append(np.linalg.norm(judge1(out) - c1)); e2.append(np.linalg.norm(judge2(out) - c2))
    gd[f"gain{gain}"] = dict(j1=round(float(np.median(e1)), 2), j2=round(float(np.median(e2)), 2)); print("gain", gain, gd[f"gain{gain}"], flush=True)
res["gain_diag"] = gd
json.dump(res, open(f"{OUT}/step3.json", "w"), indent=1)
