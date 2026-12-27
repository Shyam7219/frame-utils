import sys, json, glob; sys.path.insert(0, 'versions')
import boost, ev32, ev43, ev44
m = ev44.Models()
KNOWN = {"rec1": dict(lock=0.414, vib_iris=0.846, vib_px=0.794, ghost=18.528, sharp_err=0.595, colour=8.842, size_err=0.133, pulse=1.40, ms=41.),
         "rec3": dict(lock=0.530, vib_iris=0.789, vib_px=0.845, ghost=32.216, sharp_err=0.765, colour=11.797, size_err=0.105, pulse=1.10, ms=55.)}
for rec in ("recwin", "rec3", "rec1"):
    boost.FILES = sorted(glob.glob(f"testset/{rec}/*.jpg")); boost.TS = json.load(open(f"testset/{rec}/timestamps.json"))
    base = KNOWN.get(rec) or boost.evaluate(ev32, dict(polish=True), m, m)
    if rec == "recwin": print(f"[{rec}] v3.2: {boost.fmt(base)}", flush=True)
    for n, M in (("v4.3", ev43), ("v4.4", ev44)):
        if rec != "recwin" and n == "v4.3": continue
        r = boost.evaluate(M, dict(polish=True), m, m)
        print(f"[{rec}] {n}: score={boost.score(r, base):.3f} fails={boost.passes(r, base)} {boost.fmt(r)}", flush=True)
