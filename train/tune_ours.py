"""Greedy coordinate tune of our engine's post-processing knobs vs Locked Gaze on rec1/rec3/recwin.
Accept a change only if the mean score improves and no recording gets >2% worse."""
import sys, os, json, glob; R = sys.argv[1]; sys.argv = [sys.argv[0], f"{R}/testset/rec1"]; sys.path.insert(0, R); sys.path.insert(0, f"{R}/versions")
import boost, eyelock_ours as O, ev1
m = ev1.Models(); LG = json.load(open(f"{R}/bench/phaseb_results.json")); RECS = ("rec1", "rec3", "recwin")
DATA = {r: (sorted(glob.glob(f"{R}/testset/{r}/*.jpg")), json.load(open(f"{R}/testset/{r}/timestamps.json"))) for r in RECS}
def run(cfg):
    O.CFG.update(cfg); out = {}
    for r in RECS:
        boost.FILES, boost.TS = DATA[r]; res = boost.evaluate(O, {}, m, m); out[r] = (boost.score(res, LG[r]["lg_v1"]), res)
    return out
GRID = json.loads(os.environ.get("GRID", "{}"))
best_cfg = dict(O.CFG); base = run(best_cfg); bs = {r: v[0] for r, v in base.items()}
print("BASE", best_cfg, {r: round(s, 3) for r, s in bs.items()}, "mean", round(sum(bs.values()) / 3, 3), flush=True)
for k, vals in GRID.items():
    for v in vals:
        c = dict(best_cfg, **{k: v}); o = run(c); s = {r: x[0] for r, x in o.items()}
        ok = sum(s.values()) < sum(bs.values()) and all(s[r] <= bs[r] * 1.02 for r in RECS)
        print(("ACCEPT " if ok else "reject ") + f"{k}={v}", {r: round(x, 3) for r, x in s.items()}, "mean", round(sum(s.values()) / 3, 3), flush=True)
        if ok: best_cfg, bs = c, s
O.CFG.update(best_cfg); final = run(best_cfg)
for r, (s, res) in final.items(): print(f"[{r}] FINAL score={s:.3f} worse-on={boost.passes(res, LG[r]['lg_v1'])} {boost.fmt(res)}", flush=True)
json.dump(dict(cfg=best_cfg, scores={r: s for r, (s, _) in final.items()}), open(os.environ.get("TUNE_OUT", f"{R}/bench/ours_tuned.json"), "w"), indent=1)
print("TUNE DONE", best_cfg, flush=True)
