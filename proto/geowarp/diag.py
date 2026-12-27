# Diagnostics on the 12 dots1 frames (NOT a tuning loop for the final number):
#  (a) self-consistency: re-measure the iris on the OUTPUT, compare with the requested target
#  (b) glint 1.0 (rides with the iris) vs 0.5 (physical: cornea centre moves ~half as far)
#  (c) shift-gain sweep: does a larger-than-geometric shift reach the judge floor? (tells target error vs appearance cue)
# usage: .venv/bin/python proto/geowarp/diag.py
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
T, img = load_truth(); seg = T["seg"]; N = len(seg)
C = np.load(f"{OUT}/obs_cache.npz"); P = C["P"]; U = json.load(open(f"{OUT}/user.json")); c1, c2 = np.array(U["c1"]), np.array(U["c2"])
cam = [i for i in range(N) if seg[i].startswith("camera")]
pick = [i for i, (s, k) in enumerate(zip(seg, T["dot"])) if s == "dots1" and k in KS]
u = dict(U); u["b_u"], u["b_l"] = 1.0, 0.0
u["c_local"] = np.median(np.array([[o.to_local(o.c) for o in observe(img(i), P[i], U["rho"], "mix")] for i in cam]), 0)
res = {}
for gain in [1.0, 1.5, 2.0]:
    for gl in [1.0, 0.5]:
        e1, e2, sc, e1v, e2v = [], [], [], [], []
        for i in pick:
            rgb = img(i); obs = observe(rgb, P[i], u["rho"], "mix")
            tg = [ob.c + gain * (ob.to_img(u["c_local"][e]) - ob.c) for e, ob in enumerate(obs)]
            out = apply(rgb, obs, tg, u, glint=gl)
            a1, a2 = judge1(out), judge2(out); e1.append(np.linalg.norm(a1 - c1)); e2.append(np.linalg.norm(a2 - c2)); e1v.append(a1 - c1); e2v.append(a2 - c2)
            if gain == 1.0 and gl == 1.0:   # self-consistency: what does the estimator see on the output?
                po = landmarks(out); ob2 = observe(out, po, u["rho"], "mix")
                for e in range(2):
                    got = ob2[e].to_local(ob2[e].c) * ob2[e].s; want = np.asarray(u["c_local"][e]) * ob2[e].s; was = obs[e].to_local(obs[e].c) * obs[e].s
                    sc.append(dict(req=np.linalg.norm(want - was), resid=np.linalg.norm(want - got), mp_resid=float(np.linalg.norm(np.asarray(u["c_local"][e]) * ob2[e].s - ob2[e].to_local(ob2[e].iris_mp) * ob2[e].s))))
        k = f"gain{gain}_glint{gl}"
        res[k] = dict(j1=round(float(np.median(e1)), 2), j2=round(float(np.median(e2)), 2),
                      j1_mean_pitch_yaw=np.mean(e1v, 0).round(2).tolist(), j2_mean_pitch_yaw=np.mean(e2v, 0).round(2).tolist())
        if sc: res["selfcheck_px"] = dict(requested_median=round(float(np.median([s["req"] for s in sc])), 2),
                                          residual_after_median=round(float(np.median([s["resid"] for s in sc])), 2),
                                          mediapipe_only_residual_median=round(float(np.median([s["mp_resid"] for s in sc])), 2))
        print(k, res[k], flush=True)
print("selfcheck", res["selfcheck_px"])
json.dump(res, open(f"{OUT}/diag.json", "w"), indent=1)
