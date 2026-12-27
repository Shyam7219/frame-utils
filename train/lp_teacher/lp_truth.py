# Honest LP teacher test with ground truth: reading-dot frames -> LP eye edit aimed at Shyam's REAL camera-look
# gaze (median of judge1 on the camera segments, not 0,0). Scored by judge1 (solver target) AND judge2 (never optimised),
# each against its own reading of the real camera frames. Grid: reading frame | LP pasted | real camera frame.
# usage: ext/lpvenv/bin/python train/lp_teacher/lp_truth.py
import sys, os, json
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, cv2, onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], "1"]
exec(open(f"{HERE}/lp_solve.py").read().split("res, rows, t0")[0])   # W, Face, paste, gaze(judge1), R, z (unused)
J2 = ort.InferenceSession(f"{R}/benchdata/resnet18_gaze.onnx", providers=["CPUExecutionProvider"])


def judge2(rgb):
    x = cv2.resize(rgb[96:416, 96:416], (448, 448)).astype(np.float32) / 255
    x = ((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)
    yl, pl = J2.run(None, {J2.get_inputs()[0].name: x})
    dec = lambda l: float((np.exp(l - l.max()) / np.exp(l - l.max()).sum() * np.arange(90)).sum() * 4 - 180)
    return np.array([dec(pl[0]), dec(yl[0])])


T = np.load(f"{R}/logs/lp_truth/crops.npz", allow_pickle=True); OUTD = f"{R}/logs/lp_truth"
img = lambda i: cv2.cvtColor(cv2.imdecode(np.frombuffer(T["jpg"][i], np.uint8), 1), cv2.COLOR_BGR2RGB)
cam = [i for i, s in enumerate(T["seg"]) if s.startswith("camera")]
c1 = np.median([gaze(img(i)) for i in cam], 0); c2 = np.median([judge2(img(i)) for i in cam], 0)
s1 = np.median([np.linalg.norm(gaze(img(i)) - c1) for i in cam]); s2 = np.median([np.linalg.norm(judge2(img(i)) - c2) for i in cam])
print("real camera look: judge1", c1.round(1), "spread", s1.round(1), "| judge2", c2.round(1), "spread", s2.round(1), flush=True)
KS = [0, 4, 7, 8, 12, 15, 16, 20, 23, 32, 36, 39]
pick = [i for i, (s, k) in enumerate(zip(T["seg"], T["dot"])) if s == "dots1" and k in KS]
res, rows = [], []
for i in pick:
    real = img(i); F = Face(real); rec = F.render(0, 0); g0 = gaze(rec)
    p = np.zeros(2); h = 0.01; J = np.stack([(gaze(F.render(h, 0)) - g0) / h, (gaze(F.render(0, -h)) - g0) / -h], 1)
    g = g0 - c1; best = (np.linalg.norm(g), p.copy(), rec)
    for _ in range(ITERS):
        p2 = np.clip(p + np.clip(np.linalg.lstsq(J, -g, rcond=None)[0], -.03, .03), -.045, .045); im = F.render(*p2); g2 = gaze(im) - c1
        dp = p2 - p
        if np.linalg.norm(dp) > 1e-6: J += np.outer((g2 - g) - J @ dp, dp) / (dp @ dp)
        p, g = p2, g2
        if np.linalg.norm(g) < best[0]: best = (np.linalg.norm(g), p.copy(), im)
        if np.linalg.norm(g) < 1.5: break
    pst = paste(real, rec, best[2])
    near = min(cam, key=lambda c: abs(int(T["frame"][c]) - int(T["frame"][i])))
    r = dict(frame=int(T["frame"][i]), dot=int(T["dot"][i]),
             before_j1=float(np.linalg.norm(gaze(real) - c1)), after_j1=float(np.linalg.norm(gaze(pst) - c1)),
             before_j2=float(np.linalg.norm(judge2(real) - c2)), after_j2=float(np.linalg.norm(judge2(pst) - c2)))
    res.append(r); print({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    sh = lambda im: cv2.resize(im[110:330, 70:442], (372, 220)); rows.append(np.hstack([sh(real), sh(pst), sh(img(near))]))
cv2.imwrite(f"{OUTD}/grid.jpg", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
m = lambda k: round(float(np.median([r[k] for r in res])), 1)
summ = dict(camera_spread_j1=round(float(s1), 1), camera_spread_j2=round(float(s2), 1), before_j1=m("before_j1"), after_j1=m("after_j1"),
            before_j2=m("before_j2"), after_j2=m("after_j2"))
json.dump(dict(summary=summ, frames=res), open(f"{OUTD}/result.json", "w"), indent=1)
print("SUMMARY (deg from YOUR real camera look; spread = natural wobble of real camera frames):", summ)
