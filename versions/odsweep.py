import sys, json, glob; sys.path.insert(0, 'versions')
import boost, ev5 as E, ev32
m = E.Models()
BASE = {"rec1": dict(lock=0.414, vib_iris=0.846, vib_px=0.794, ghost=18.528, sharp_err=0.595, colour=8.842, size_err=0.133, ms=41.),
        "rec2": json.load(open('testset/rec2_scores.json'))["v3.2"]}
for od in [1.0, 1.5, 2.0, 2.5, 3.0]:
    for rec in ("rec1", "rec2"):
        boost.FILES = sorted(glob.glob(f"testset/{rec}/*.jpg")); boost.TS = json.load(open(f"testset/{rec}/timestamps.json"))
        E.TUNE.update(od_pitch=od, od_yaw=od)
        r = boost.evaluate(E, dict(polish=True), m, m)
        print(f"overdrive {od:.1f} [{rec}] score={boost.score(r, BASE[rec]):.3f} fails={boost.passes(r, BASE[rec])} {boost.fmt(r)}", flush=True)
