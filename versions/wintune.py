import sys, json, glob, copy; sys.path.insert(0, 'versions')
import boost, ev32, ev44 as E
m = E.Models()
def setrec(r): boost.FILES = sorted(glob.glob(f"testset/{r}/*.jpg")); boost.TS = json.load(open(f"testset/{r}/timestamps.json"))
setrec("recwin"); base = boost.evaluate(ev32, dict(polish=True), m, m)
KNOWN = {"rec1": dict(lock=0.414, vib_iris=0.846, vib_px=0.794, ghost=18.528, sharp_err=0.595, colour=8.842, size_err=0.133, pulse=1.40, ms=41.),
         "rec3": dict(lock=0.530, vib_iris=0.789, vib_px=0.845, ghost=32.216, sharp_err=0.765, colour=11.797, size_err=0.105, pulse=1.10, ms=55.)}
best = dict(E.TUNE); cur = boost.evaluate(E, dict(polish=True), m, m, best); cs = boost.score(cur, base); cb = boost.passes(cur, base)
print(f"start v4.4 [recwin] score={cs:.3f} fails={cb}", flush=True)
for knob, vals in [("grain_corr", [.93, .97]), ("eye_grain", [.4, .6]), ("eye_ema", [.85, .9]), ("skin_ema", [.6]), ("core_blur", [1.5])]:
    for v in vals:
        t = dict(best); t[knob] = v; E.TUNE.clear(); E.TUNE.update(t)
        r = boost.evaluate(E, dict(polish=True), m, m); s = boost.score(r, base); b = boost.passes(r, base)
        ok = set(b) <= set(cb) and s < cs - .002 or (len(b) < len(cb) and s < cs + .03)
        print(f"{knob}={v}: score={s:.3f} fails={b} {'ACCEPT' if ok else ''} vib_px={r['vib_px']:.3f} ghost={r['ghost']:.1f}", flush=True)
        if ok: best, cs, cb, cur = t, s, b, r
print("BEST", json.dumps({k: best[k] for k in ('grain_corr','eye_grain','eye_ema','skin_ema','core_blur')}), f"recwin score={cs:.3f} fails={cb}", flush=True)
E.TUNE.clear(); E.TUNE.update(best)
for rec in ("rec1", "rec3"):
    setrec(rec); r = boost.evaluate(E, dict(polish=True), m, m)
    print(f"confirm [{rec}] score={boost.score(r, KNOWN[rec]):.3f} fails={boost.passes(r, KNOWN[rec])}", flush=True)
json.dump(best, open("testset/wintune_best.json", "w"))
