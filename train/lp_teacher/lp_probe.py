# Probe: which LP expression keypoints move the eyelids. Renders frame 246 with an upward pupil offset plus
# lid offsets on candidate keypoints; saves a strip to look at. Local only.
import sys, os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, cv2
sys.argv = [sys.argv[0], "1"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lp_solve.py")).read().split("res, rows, t0")[0])
real = cv2.cvtColor(cv2.imdecode(np.frombuffer(z["jpg"][246], np.uint8), 1), cv2.COLOR_BGR2RGB)
F = Face(real)
def rend(mods):
    k2 = dict(F.ki); e = F.ki["exp"].clone()
    for kp, ax, v in mods: e[:, kp, ax] += v
    k2["exp"] = e
    o = W.parse_output(W.warp_decode(F.f, F.xs, W.stitching(F.xs, W.transform_keypoint(k2)))["out"])[0]
    sc = o.shape[0] / F.big.shape[0]; a, b = int(round(PAD * sc)), int(round((PAD + 512) * sc))
    return cv2.resize(o[a:b, a:b], (512, 512))[130:300, 60:452]
up = [(11, 1, -0.02), (15, 1, -0.02)]
tiles = [("recon", []), ("pupil up", up)]
for kp in [1, 2, 13, 16]:
    for v in [-0.015, 0.015]:
        tiles.append((f"up+k{kp} {v:+}", up + [(kp, 1, v)]))
ims = []
for name, m in tiles:
    t = rend(m).copy(); cv2.putText(t, name, (5, 20), 0, 0.6, (255, 255, 0), 2); ims.append(t)
g = np.vstack([np.hstack(ims[i:i + 5]) for i in range(0, 10, 5)])
cv2.imwrite(f"{R}/logs/lp_solve/probe.jpg", cv2.cvtColor(g, cv2.COLOR_RGB2BGR))
