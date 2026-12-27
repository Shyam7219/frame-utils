# Per-frame CPU time (min and median of 30 repeats; the machine was shared, so min is the fair number).
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
T, img = load_truth(); seg = T["seg"]; U = json.load(open(f"{OUT}/user.json"))
C = np.load(f"{OUT}/obs_cache.npz"); P = C["P"]
i = [k for k, (s, d) in enumerate(zip(seg, T["dot"])) if s == "dots1" and d == 0][0]; rgb = img(i)
def tm(f, n=30):
    v = []
    for _ in range(n): t = time.perf_counter(); f(); v.append((time.perf_counter() - t) * 1000)
    return round(min(v), 2), round(float(np.median(v)), 2)
obs = observe(rgb, P[i], U["rho"], "ref"); tg = [ob.to_img(U["c_local"][e]) for e, ob in enumerate(obs)]
r = dict(landmarks_512crop=tm(lambda: landmarks(rgb)), limbus_fit_2eyes=tm(lambda: observe(rgb, P[i], U["rho"], "ref")),
         warp_fill_composite_2eyes=tm(lambda: apply(rgb, obs, tg, U)), warp_no_glint=tm(lambda: apply(rgb, obs, tg, U, glint=1.0)),
         load_avg=os.getloadavg())
print(r); json.dump(r, open(f"{OUT}/timing.json", "w"), indent=1)
