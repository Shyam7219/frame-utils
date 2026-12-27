import sys, json, glob, math, cv2, numpy as np; sys.path.insert(0, 'versions')
import boost, evdiag as E
m = E.Models()
VARIANTS = [("current v4.1", {}), ("no eye-size limit", dict(size_cap=False)), ("no look-away fade", dict(no_fade=True)),
            ("no size limit + no fade", dict(size_cap=False, no_fade=True))]
for rec in ("rec1", "rec2"):
    boost.FILES = sorted(glob.glob(f"testset/{rec}/*.jpg")); boost.TS = json.load(open(f"testset/{rec}/timestamps.json"))
    # frame-by-frame engagement log for current settings
    class FT:
        now = 0.; perf_counter = staticmethod(lambda: FT.now)
    E.time = FT; E.TUNE.update(size_cap=True, no_fade=False)
    p = E.Pipeline(m, 1.0, "max", True); fade_p = []; fade_y = []; capk = []; ang = []
    for f_, t in zip(boost.FILES, boost.TS):
        if not (10 <= t < 20 or 25 <= t < 30): continue
        FT.now = t; p.process(cv2.imread(f_))
        if p.status != "corrected": continue
        pitch, yaw, pa, ya = p.features.diag; fade_p.append(pa); fade_y.append(ya); capk.append(getattr(p, "diag_k", 1.)); ang.append((math.degrees(pitch), math.degrees(yaw)))
    ang = np.array(ang)
    print(f"[{rec}] during eye movements: real gaze pitch {np.abs(ang[:,0]).mean():.0f}° (max {np.abs(ang[:,0]).max():.0f}°), yaw {np.abs(ang[:,1]).mean():.0f}° (max {np.abs(ang[:,1]).max():.0f}°)")
    print(f"[{rec}] look-away fade active (handing back to real eyes): up-down {100*np.mean(np.array(fade_p)>.05):.0f}% of frames (avg {np.mean(fade_p):.2f}), left-right {100*np.mean(np.array(fade_y)>.05):.0f}% (avg {np.mean(fade_y):.2f})")
    print(f"[{rec}] eye-size limit cut vertical correction in {100*np.mean(np.array(capk)<.99):.0f}% of frames (avg kept {np.mean(capk):.2f})", flush=True)
    for name, kv in VARIANTS:
        E.TUNE.update(size_cap=True, no_fade=False); E.TUNE.update(kv)
        r = boost.evaluate(E, dict(polish=True), m, m)
        print(f"[{rec}] {name:26s} lock={r['lock']:.3f}  size_err={r['size_err']:.3f}  vib_iris={r['vib_iris']:.3f}", flush=True)
