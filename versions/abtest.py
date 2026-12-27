import sys, time, cv2, numpy as np
sys.path.insert(0, sys.argv[1])
import ev1, ev32, ev34
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 20
mods = [("v1", ev1, dict()), ("v3.2", ev32, dict(polish=True)), ("v3.4", ev34, dict(polish=True))]
pipes = [(n, M.Pipeline(M.Models(), 1.0, "max", **kw)) for n, M, kw in mods]
cap = ev32.open_camera(1)
for _ in range(10): cap.read()
time.sleep(2)
def iris_pos(img, pts):
    out = []
    for a in (36, 42):
        poly = pts[a:a + 6]; m = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(m, [poly.astype(np.int32)], 255)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ys, xs = np.nonzero(m); v = g[ys, xs]; thr = np.percentile(v, 30); w = (v <= thr)
        if w.sum() < 3: return None
        c = np.array([xs[w].mean(), ys[w].mean()])
        l, r = poly[0], poly[3]; width = np.linalg.norm(r - l)
        out.append(np.array([(c - l) @ (r - l) / width ** 2, (c[1] - (l[1] + r[1]) / 2) / width]))
    return np.concatenate(out)
rec = {n: dict(j=[], pos=[], ok=0, sh=[], gh=[]) for n, _ in pipes}; rec["original"] = dict(j=[], pos=[], ok=0, sh=[], gh=[])
prev = {}; n = 0; t0 = time.time()
while time.time() - t0 < SECS:
    ok, f = cap.read()
    if not ok: continue
    outs = {"original": f}
    for name, p in pipes:
        outs[name] = p.process(f); rec[name]["ok"] += p.status == "corrected"
    pts = pipes[2][1].prev
    if pts is None: prev = {}; continue
    reg = np.zeros(f.shape[:2], np.uint8)
    for a in (36, 42): cv2.fillPoly(reg, [pts[a:a + 6].astype(np.int32)], 255)
    reg = cv2.dilate(reg, np.ones((41, 41), np.uint8)) > 0
    n += 1
    for name, o in outs.items():
        layer = o.astype(np.float32) - f
        if name in prev: rec[name]["j"].append(np.abs(layer - prev[name])[reg].mean())
        prev[name] = layer
        ip = iris_pos(o, pts)
        if ip is not None: rec[name]["pos"].append(ip)
        g0 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32); g1 = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for a in (36, 42):
            mm = np.zeros(f.shape[:2], np.uint8); cv2.fillPoly(mm, [pts[a:a + 6].astype(np.int32)], 255); mm = cv2.erode(mm, np.ones((3, 3), np.uint8)) > 0
            if mm.sum() < 20: continue
            rec[name]["sh"].append(cv2.Laplacian(g1, cv2.CV_32F)[mm].var() / max(cv2.Laplacian(g0, cv2.CV_32F)[mm].var(), 1e-6))
            v = g0[mm]; d = mm.copy(); d[mm] = v <= np.percentile(v, 25); v1 = g1[mm]; nd = mm.copy(); nd[mm] = v1 <= np.percentile(v1, 25); mv = d & ~nd
            if mv.sum() > 3: rec[name]["gh"].append((g1[mv] - g0[mv]).mean())
print(f"frames {n}")
print(f"{'version':9s} {'corrected':>9s} {'overlay/flicker':>16s} {'eye-move L-R':>13s} {'up-down':>8s} {'sharpness':>10s} {'ghost-removal':>14s}")
for name in ["original", "v1", "v3.2", "v3.4"]:
    r = rec[name]; P = np.array(r["pos"])
    hx = P[:, [0, 2]].std(0).mean() * 100; hy = P[:, [1, 3]].std(0).mean() * 100
    fl = np.mean(r["j"]) if r["j"] else 0
    cor = "-" if name == "original" else f"{100 * r['ok'] / max(n, 1):.0f}%"
    sh = np.median(r["sh"]) if r["sh"] else 0; gh = np.mean(r["gh"]) if r["gh"] else 0
    print(f"{name:9s} {cor:>9s} {fl:16.2f} {hx:13.2f} {hy:8.2f} {sh:10.2f} {gh:14.1f}")
