import sys, os, json, glob; R = sys.argv[1]; sys.path.insert(0, R); sys.path.insert(0, f"{R}/versions")
sys.argv = [sys.argv[0], f"{R}/testset/rec1"]
import boost, eyelock_ours as O, ev1
m = ev1.Models(); LG = json.load(open(f"{R}/bench/phaseb_results.json")); out = {}
for rec in ("rec1", "rec3", "recwin"):
    boost.FILES = sorted(glob.glob(f"{R}/testset/{rec}/*.jpg")); boost.TS = json.load(open(f"{R}/testset/{rec}/timestamps.json"))
    r = boost.evaluate(O, {}, m, m); lg = LG[rec]["lg_v1"]; out[rec] = r
    print(f"[{rec}] OURS vs LG v1: score={boost.score(r, lg):.3f} (1.0=equal, lower=better) worse-on={boost.passes(r, lg)}  {boost.fmt(r)}", flush=True)
json.dump(out, open(f"{R}/bench/ours_scorecard.json", "w"), indent=1)
