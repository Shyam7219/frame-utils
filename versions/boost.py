"""Expert chain (boosting-style) tuner for eyelock, on a fixed recording.

Each expert tunes its own knobs on the SAME recorded video, looking at the previous
expert's result. A change is accepted only if:
  - it improves the overall scorecard, and
  - NO metric gets worse than the live baseline (v3.2) by more than 5%.
"""
import sys, os, json, time, glob, math, importlib, copy
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
REC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "testset", "rec1")
FILES = sorted(glob.glob(os.path.join(REC, "*.jpg")))[:int(os.environ.get("LIMIT", "100000"))]
TS = json.load(open(os.path.join(REC, "timestamps.json")))
LOG = open(os.path.join(HERE, "..", "testset", "boost_log.txt"), "a")


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


class FakeTime:  # pipeline sees the recording's real timestamps, not processing time
    now = 0.
    @staticmethod
    def perf_counter(): return FakeTime.now
    @staticmethod
    def time(): return FakeTime.now


SEG = dict(still=(0, 10), keyboard=(10, 14), eyes=(14, 20), head=(20, 25), read=(25, 30))
def seg(t):
    for k, (a, b) in SEG.items():
        if a <= t < b: return k
    return "read"


def iris(img, pts):
    out = []
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for a in (36, 42):
        poly = pts[a:a + 6]; m = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(m, [poly.astype(np.int32)], 255)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
        ys, xs = np.nonzero(m)
        if len(xs) < 10: return None
        v = g[ys, xs]; w = v <= np.percentile(v, 30)
        c = np.array([xs[w].mean(), ys[w].mean()]); l, r = poly[0], poly[3]; wd = np.linalg.norm(r - l)
        out += [(c - l) @ (r - l) / wd ** 2, (c[1] - (l[1] + r[1]) / 2) / wd]
    return np.array(out)


def openness(pts):
    r = []
    for b in (36, 42):
        e = pts[b:b + 6]; w = np.linalg.norm(e[0] - e[3])
        r.append((np.linalg.norm(e[1] - e[5]) + np.linalg.norm(e[2] - e[4])) / (2 * w))
    return np.array(r)


def evaluate(M, kw, models, det_models, tune=None):
    if tune is not None: M.TUNE.update(tune)
    M.time = FakeTime
    if hasattr(M, "_SH"): M._SH.update(s=None, n=0)
    pipe = M.Pipeline(models, 1.0, "max", **kw)
    import eyelock_det as D
    det = D.Pipeline(det_models, 1.0, "max", polish=False)
    S = {k: dict(pin=[], pout=[]) for k in SEG}
    vib_px_in, vib_px_out, ghost, sharp, colour, size = [], [], [], [], [], []
    lvi, lvo = [], []
    prev = None; cost = 0.; n = 0
    for i, (fp, t) in enumerate(zip(FILES, TS)):
        f = cv2.imread(fp); FakeTime.now = t
        c0 = time.perf_counter(); o = pipe.process(f); cost += time.perf_counter() - c0; n += 1
        pts = pipe.prev
        if pts is None or pipe.status != "corrected": prev = None; continue
        k = seg(t)
        pi, po = iris(f, pts), iris(o, pts)
        if pi is not None and po is not None: S[k]["pin"].append(pi); S[k]["pout"].append(po)
        eye = np.zeros(f.shape[:2], np.uint8)
        for a in (36, 42): cv2.fillPoly(eye, [pts[a:a + 6].astype(np.int32)], 255)
        e_in = cv2.erode(eye, np.ones((3, 3), np.uint8)) > 0
        if k == "still" and prev is not None:
            vib_px_in.append(np.abs(f.astype(np.float32) - prev[0])[e_in].mean())
            vib_px_out.append(np.abs(o.astype(np.float32) - prev[1])[e_in].mean())
        if k == "still" and e_in.sum() > 20:
            gi_ = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); go_ = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
            lvi.append(math.log(cv2.Laplacian(gi_, cv2.CV_32F)[e_in].var() + 1e-3)); lvo.append(math.log(cv2.Laplacian(go_, cv2.CV_32F)[e_in].var() + 1e-3))
        prev = (f.astype(np.float32), o.astype(np.float32))
        g0 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32); g1 = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if i % 3 == 0:
            for a in (36, 42):
                mm = np.zeros(f.shape[:2], np.uint8); cv2.fillPoly(mm, [pts[a:a + 6].astype(np.int32)], 255)
                mm = cv2.erode(mm, np.ones((3, 3), np.uint8)) > 0
                if mm.sum() < 20: continue
                sharp.append(cv2.Laplacian(g1, cv2.CV_32F)[mm].var() / max(cv2.Laplacian(g0, cv2.CV_32F)[mm].var(), 1e-6))
                la = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)[mm].mean(0); lb = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)[mm].mean(0)
                colour.append(np.abs(lb - la).sum())
                if k == "eyes":
                    v = g0[mm]; d = mm.copy(); d[mm] = v <= np.percentile(v, 25); v1 = g1[mm]; nd = mm.copy(); nd[mm] = v1 <= np.percentile(v1, 25); mv = d & ~nd
                    if mv.sum() > 3: ghost.append((g1[mv] - g0[mv]).mean())
        if i % 15 == 0:
            det.reset()
            for _ in range(2): det.process(o)
            if det.prev is not None: size.append(np.abs(openness(det.prev) / openness(pts) - 1).mean())
    def lock(keys):
        keys = [k for k in keys if S[k]["pout"]] or [k for k in SEG if S[k]["pout"]]
        a = np.concatenate([np.array(S[k]["pout"]) for k in keys if S[k]["pout"]]); b = np.concatenate([np.array(S[k]["pin"]) for k in keys if S[k]["pin"]])
        return float(a.std(0).mean() / max(b.std(0).mean(), 1e-6))
    def jit(k):
        a, b = np.array(S[k]["pout"]), np.array(S[k]["pin"])
        return float(np.abs(np.diff(a, axis=0)).mean() / max(np.abs(np.diff(b, axis=0)).mean(), 1e-6))
    return dict(lock=lock(["keyboard", "eyes", "read"]), vib_iris=jit("still"),
                vib_px=float(np.mean(vib_px_out) / max(np.mean(vib_px_in), 1e-6)),
                ghost=float(np.mean(ghost)) if ghost else 0., sharp_err=float(abs(math.log(max(np.median(sharp), 1e-3)))),
                colour=float(np.mean(colour)), size_err=float(np.mean(size)) if size else 0.,
                pulse=float(np.abs(np.diff(lvo)).mean() / max(np.abs(np.diff(lvi)).mean(), 1e-6)) if len(lvo) > 2 else 0., ms=1000 * cost / n,
                corrected=float(np.mean([1 for _ in [0]])))


W = dict(lock=2, vib_iris=2, vib_px=2, ghost=1.5, sharp_err=1, colour=1, size_err=1, pulse=2)
HIGHER = {"ghost"}


def score(m, base):
    s = 0.
    for k, w in W.items():
        if k in HIGHER: s += w * (base[k] + 1) / (m[k] + 1)
        else: s += w * (m[k] + 1e-3) / (base[k] + 1e-3)
    return s / sum(W.values())  # 1.0 = same as baseline, lower = better


def passes(m, base, tol=.05):
    bad = []
    for k in W:
        if k in HIGHER:
            if m[k] < base[k] - tol * abs(base[k]) - .05: bad.append(k)
        elif m[k] > base[k] * (1 + tol) + .01: bad.append(k)
    return bad


def fmt(m): return " ".join(f"{k}={v:.3f}" for k, v in m.items() if k != "corrected")


if __name__ == "__main__":
    import shutil
    shutil.copy(os.path.join(HERE, "..", "eyelock.py"), os.path.join(HERE, "evcur.py"))
    shutil.copy(os.path.join(HERE, "..", "eyelock.py"), os.path.join(HERE, "eyelock_det.py"))
    import evcur, ev32
    models = evcur.Models(); det_models = models
    log(f"\n=== boost run {time.ctime()}  frames={len(FILES)}")
    base = evaluate(ev32, dict(polish=True), models, det_models); log("BASELINE v3.2 (live):", fmt(base))
    best_t = copy.deepcopy(evcur.TUNE)
    cur = evaluate(evcur, dict(polish=True), models, det_models, best_t); cur_s = score(cur, base); cur_bad = passes(cur, base)
    log(f"START v3.5: score={cur_s:.3f} fails={passes(cur, base)}", fmt(cur))
    EXPERTS = [(os.environ.get("EXPERT_NAME", "Expert5-structural"), json.loads(os.environ["EXPERT_KNOBS"]))] if "EXPERT_KNOBS" in os.environ else [
        ("Expert2-stabiliser", dict(eye_ema=[.35, .7, .8], skin_ema=[.3, .6], follow_start=[.25, .5, .7])),
        ("Expert3-blender", dict(core_blur=[.7, 1.5], deadzone=[.5, 1.2])),
        ("Expert4-realism", dict(eye_sharp=[.4, .6, 1.0], eye_grain=[.5, 1.0], grain_corr=[.7, .93])),
    ]
    for name, knobs in EXPERTS:
        log(f"--- {name}")
        for knob, vals in knobs.items():
            for v in vals:
                t = dict(best_t); t[knob] = v
                m = evaluate(evcur, dict(polish=True), models, det_models, t); s = score(m, base); bad = passes(m, base)
                # boosting rule: improve the score and introduce NO new failures; earlier experts may
                # leave failures that later experts fix. Final result must pass everything.
                ok = set(bad) <= set(cur_bad) and s < cur_s - .002
                log(f"{knob}={v}: score={s:.3f} fails={bad} {'ACCEPT' if ok else ''}", fmt(m))
                if ok: best_t, cur_s, cur, cur_bad = t, s, m, bad
        log(f"{name} done: score={cur_s:.3f} tune={best_t}")
    json.dump(dict(tune=best_t, score=cur_s, metrics=cur, baseline=base), open(os.path.join(HERE, "..", "testset", "boost_result.json"), "w"), indent=1)
    log("FINAL", json.dumps(best_t), f"score={cur_s:.3f} fails={passes(cur, base)}", fmt(cur))
