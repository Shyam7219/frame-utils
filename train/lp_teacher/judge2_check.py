# Cross-check lp_solve outputs with a second, un-optimised judge (resnet18_gaze L2CS-style, 448 face crop).
# Compares the gaze CHANGE real->pasted seen by judge1 (ETH, the solver's target) vs judge2.
import sys, os, json, numpy as np, cv2, onnxruntime as ort
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = ort.InferenceSession(f"{R}/benchdata/resnet18_gaze.onnx", providers=["CPUExecutionProvider"])
def j2(rgb):
    c = rgb[96:416, 96:416]; x = cv2.resize(c, (448, 448)).astype(np.float32) / 255
    x = ((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)
    yl, pl = J.run(None, {J.get_inputs()[0].name: x})
    dec = lambda l: float((np.exp(l - l.max()) / np.exp(l - l.max()).sum() * np.arange(90)).sum() * 4 - 180)
    return np.array([dec(pl[0]), dec(yl[0])])
d = f"{R}/logs/lp_solve{sys.argv[1]}"; res = json.load(open(f"{d}/result.json"))["frames"]
rows = []
for r in res:
    im = cv2.cvtColor(cv2.imread(f"{d}/f{r['i']:03d}.png"), cv2.COLOR_BGR2RGB); real, pst = im[:, :512], im[:, 512:]
    d1 = np.array(r["pasted"]) - np.array(r["real"]); d2 = j2(pst) - j2(real)
    rows.append((r["i"], d1[0], d2[0], d1[1], d2[1]))
    print(f"{r['i']:3d}  judge1 dPitch {d1[0]:+6.1f}  judge2 dPitch {d2[0]:+6.1f}   judge1 dYaw {d1[1]:+6.1f} judge2 dYaw {d2[1]:+6.1f}")
a = np.array(rows); m = np.abs(a[:, 1]) > 3
print("frames with a real move (>3deg by judge1):", m.sum(), "| corr pitch-change judge1 vs judge2:", np.corrcoef(a[m, 1], a[m, 2])[0, 1].round(2),
      "| judge2/judge1 pitch-change ratio (median):", np.median(a[m, 2] / a[m, 1]).round(2))
