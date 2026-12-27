import sys, os, json, glob; R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "versions")); sys.path.insert(0, os.path.join(R, "bench"))
import boost, eyelock_flow as F, ev1
m = ev1.Models()
LG = json.load(open(os.path.join(R, "bench", "phaseb_results.json")))
out = {}
for strength in (1.0, 1.4):
    F.CFG["strength"] = strength
    for rec in ("rec1", "rec3", "recwin"):
        boost.FILES = sorted(glob.glob(f"{R}/testset/{rec}/*.jpg")); boost.TS = json.load(open(f"{R}/testset/{rec}/timestamps.json"))
        r = boost.evaluate(F, {}, m, m); lg = LG[rec]["lg_v1"]
        out[f"{rec}@{strength}"] = r
        print(f"[{rec}] strength {strength}: score vs LG v1 = {boost.score(r, lg):.3f} worse-on={boost.passes(r, lg)}  {boost.fmt(r)}", flush=True)
json.dump(out, open(os.path.join(R, "bench", "flow_results_ethx.json"), "w"), indent=1)
