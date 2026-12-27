# FINAL evaluation only (never used for training or checkpoint selection): the 12 dots1 benchmark frames of GeoWarp.
# Pastes the net's 128x256 window back into GeoWarp's 512 output and scores judge1 / judge2 vs the real camera-look medians
# (user.json c1/c2), exactly like proto/geowarp/step2_eval.py. Also: identity check (untrained net == GeoWarp scores), latency.
# usage: .venv/bin/python proto/geowarp_res/eval_judges.py logs/geowarp_res/sanity/best.pt
import sys, os, json, time
import numpy as np, cv2, torch
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, os.path.join(os.path.dirname(here), "geowarp"))
from model import GeoRes, n_params
import common as GW                                     # judges live here
R = GW.R; OUT = f"{R}/logs/geowarp_res"
Z = np.load(f"{OUT}/data.npz", allow_pickle=True); Y0, Y1, X0, X1 = Z["window"]
U = json.load(open(f"{R}/logs/geowarp/user.json")); c1, c2 = np.array(U["c1"]), np.array(U["c2"])
T, img = GW.load_truth(); C = np.load(f"{R}/logs/geowarp/obs_cache.npz"); g1, g2 = C["g1"], C["g2"]
t = lambda a, c=True: torch.from_numpy(np.ascontiguousarray(a)).float().permute(0, 3, 1, 2) / (255 if c else 1)


def run(net):
    with torch.no_grad():
        out, dflow, res = net(t(Z["test_src"]), t(Z["test_geo"]), t(Z["test_flow"].astype(np.float32), False), t(Z["test_gate"][..., None]))
    outs = (out.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy(); rows = []; ims = []
    for n, i in enumerate(Z["test_i"]):
        g512 = cv2.cvtColor(cv2.imdecode(np.frombuffer(Z["test_geo512"][n], np.uint8), 1), cv2.COLOR_BGR2RGB); o = g512.copy(); o[Y0:Y1, X0:X1] = outs[n]
        rows.append(dict(i=int(i), geo_j1=float(np.linalg.norm(GW.judge1(g512) - c1)), geo_j2=float(np.linalg.norm(GW.judge2(g512) - c2)),
                         res_j1=float(np.linalg.norm(GW.judge1(o) - c1)), res_j2=float(np.linalg.norm(GW.judge2(o) - c2)),
                         before_j1=float(np.linalg.norm(g1[i] - c1)), before_j2=float(np.linalg.norm(g2[i] - c2)),
                         dflow_max=float(dflow[n].abs().max()), res_max=float(res[n].abs().max() * 255)))
        ims.append(np.hstack([img(i)[180:250, 150:370], g512[180:250, 150:370], o[180:250, 150:370]]))
    md = lambda k: round(float(np.median([r[k] for r in rows])), 2)
    return {k: md(k) for k in rows[0] if k != "i"}, rows, ims


ck = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/sanity/best.pt"
net0 = GeoRes().eval(); s0, _, _ = run(net0)                 # untrained -> must equal GeoWarp
S = torch.load(ck, map_location="cpu", weights_only=False); net = GeoRes(tuple(int(x) for x in S["width"].split(","))); net.load_state_dict(S["state"]); net.eval()
s1, rows, ims = run(net)
cv2.imwrite(f"{OUT}/eval_grid.jpg", cv2.cvtColor(cv2.resize(np.vstack(ims), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
# latency, batch 1, 128x256 window
x = [torch.rand(1, 3, 128, 256), torch.rand(1, 3, 128, 256), torch.zeros(1, 2, 128, 256), torch.ones(1, 1, 128, 256)]; lat = {}
for th in (2,):
    torch.set_num_threads(th)
    with torch.no_grad():
        for _ in range(5): net(*x)
        ts = [];
        for _ in range(30): a = time.perf_counter(); net(*x); ts.append((time.perf_counter() - a) * 1000)
    lat[f"torch_cpu_{th}thr_ms_min_med"] = [round(min(ts), 2), round(float(np.median(ts)), 2)]
try:
    import onnxruntime as ort
    torch.onnx.export(net, tuple(x), f"{OUT}/georesidual.onnx", input_names=["src", "geo", "flow", "gate"], output_names=["out", "dflow", "res"], opset_version=17, dynamo=False)
    so = ort.SessionOptions(); so.intra_op_num_threads = 2; sess = ort.InferenceSession(f"{OUT}/georesidual.onnx", so, providers=["CPUExecutionProvider"])
    feed = dict(zip(["src", "geo", "flow", "gate"], [v.numpy() for v in x]))
    for _ in range(5): sess.run(None, feed)
    ts = []
    for _ in range(30): a = time.perf_counter(); sess.run(None, feed); ts.append((time.perf_counter() - a) * 1000)
    lat["onnxruntime_cpu_2thr_ms_min_med"] = [round(min(ts), 2), round(float(np.median(ts)), 2)]
except Exception as e:
    lat["onnx_error"] = repr(e)[:200]
res = dict(checkpoint=ck, step=S["step"], params=n_params(net), untrained_equals_geowarp=s0, trained=s1, latency=lat,
           load_average=os.getloadavg(), note="judge2 is reported here only; it was never used for training or checkpoint selection "
           "(but the LP pairs were judge2-filtered upstream)", frames=rows)
json.dump(res, open(f"{OUT}/eval_judges.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "frames"}, indent=1))
