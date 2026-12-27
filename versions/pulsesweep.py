import sys, json, glob; sys.path.insert(0, 'versions')
import boost, ev32, ev42l as E
m = E.Models(); recs = {}
for rec in ("rec1", "rec3"):
    boost.FILES = sorted(glob.glob(f"testset/{rec}/*.jpg")); boost.TS = json.load(open(f"testset/{rec}/timestamps.json"))
    recs[rec] = (list(boost.FILES), list(boost.TS), boost.evaluate(ev32, dict(polish=True), m, m))
base_t = dict(E.TUNE)
for name, kv in [("slow grain", dict(grain_corr=.95)), ("less grain", dict(eye_grain=.5)), ("more steady", dict(eye_ema=.8)),
                 ("all three", dict(grain_corr=.95, eye_grain=.5, eye_ema=.8))]:
    for rec, (F, T, b) in recs.items():
        boost.FILES, boost.TS = F, T; E.TUNE.clear(); E.TUNE.update(base_t); E.TUNE.update(kv)
        r = boost.evaluate(E, dict(polish=True), m, m)
        print(f"{name:12s} [{rec}] pulse={r['pulse']:.2f} (v3.2 {b['pulse']:.2f}) score={boost.score(r, b):.3f} fails={boost.passes(r, b)}", flush=True)
