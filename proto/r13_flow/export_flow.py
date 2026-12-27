"""Export the R13 pixel-mover (FlowNet) to ONNX + Core ML and measure latency on this Mac.
usage: .venv/bin/python proto/r13_flow/export_flow.py [ckpt.pt|random] [outdir]
Two graphs:
  full   : src(1,3,64,256) cond(1,7) prior(1,2,64,256) -> out, flow, gain, resid   (grid_sample inside the model)
  fields : same inputs -> flow, gain, resid  (no grid_sample; host warps the RAW patch, e.g. cv2.remap / Metal)
'random' = random head weights (zero-init heads would make outputs trivially 'copy input', hiding conversion errors).
"""
import sys, os, time, json, numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_flow import FlowNet, cond_vec, proxy_prior
ck = sys.argv[1] if len(sys.argv) > 1 else "random"; OUT = sys.argv[2] if len(sys.argv) > 2 else f"{HERE}/export"; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "2"))); torch.manual_seed(0)
net = FlowNet()
if ck != "random": net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["flownet"])
else:
    with torch.no_grad():
        for h in (net.h_flow, net.h_res): nn.init.normal_(h.weight, 0, 0.05); nn.init.normal_(h.bias, 0, 0.1)
        for m in net.modules():
            if type(m).__name__ == "FiLM": nn.init.normal_(m.l.weight, 0, 0.02)
net.eval()
class Full(nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, src, cond, prior):
        out, flow, gain, res, mask, _ = s.n(src, cond, prior); return out, flow, gain, mask * res
class Fields(nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, src, cond, prior):
        flow, gain, res, mask, _ = s.n.fields(src, cond, prior); return flow, gain, mask * res
rng = np.random.default_rng(0)
src = torch.from_numpy(rng.uniform(-1, 1, (1, 3, 64, 256)).astype(np.float32))
tgt, cur, has = torch.tensor([[0., 0.]]), torch.tensor([[-0.2, 0.1]]), torch.ones(1, 1)
cond = cond_vec(tgt, cur, has); prior = proxy_prior(tgt, cur, has)
ins = (src, cond, prior); R = {"params": sum(p.numel() for p in net.parameters()), "ckpt": ck}

# MACs (conv + linear), batch 1
macs = [0]
def hk(m, i, o):
    if isinstance(m, nn.Conv2d): macs[0] += o.numel() * m.weight.numel() // m.out_channels
    elif isinstance(m, nn.Linear): macs[0] += m.weight.numel()
hs = [m.register_forward_hook(hk) for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
with torch.no_grad(): ref_full = [t.numpy() for t in Full(net)(*ins)]; ref_fields = [t.numpy() for t in Fields(net)(*ins)]
for h in hs: h.remove()
R["GMACs"] = round(macs[0] / 1e9, 4)

def bench(f, n=200, warm=20):
    if os.environ.get("NO_BENCH") == "1": f(); return "postponed (machine busy): rerun without NO_BENCH=1"
    for _ in range(warm): f()
    ts = []
    for _ in range(n): t0 = time.perf_counter(); f(); ts.append((time.perf_counter() - t0) * 1e3)
    return dict(median_ms=round(float(np.median(ts)), 3), p90_ms=round(float(np.percentile(ts, 90)), 3), min_ms=round(float(np.min(ts)), 3))
with torch.no_grad(): R["torch_cpu_full"] = bench(lambda: Full(net)(*ins))

import onnxruntime as ort
names_in = ["src", "cond", "prior"]
for tag, mod, ref, outs in (("full", Full(net).eval(), ref_full, ["out", "flow", "gain", "resid"]), ("fields", Fields(net).eval(), ref_fields, ["flow", "gain", "resid"])):
    p = f"{OUT}/flownet_{tag}.onnx"
    torch.onnx.export(mod, ins, p, input_names=names_in, output_names=outs, opset_version=17, dynamo=False)
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
    s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]); feed = {k: v.numpy() for k, v in zip(names_in, ins)}
    got = s.run(None, feed); R[f"onnx_{tag}_maxdiff"] = float(max(np.abs(a - b).max() for a, b in zip(got, ref)))
    R[f"onnx_{tag}_ort_cpu"] = bench(lambda: s.run(None, feed)); R[f"onnx_{tag}_bytes"] = os.path.getsize(p)
    print(tag, "onnx ok", R[f"onnx_{tag}_maxdiff"], R[f"onnx_{tag}_ort_cpu"], flush=True)

# host-side warp cost (fields variant): cv2.remap of a 256x64 RGB patch with the predicted flow + gain + residual
import cv2
patch = (rng.uniform(0, 255, (64, 256, 3))).astype(np.uint8); fl = ref_fields[0][0]; gn = ref_fields[1][0, 0]; rs = ref_fields[2][0].transpose(1, 2, 0)
gx, gy = np.meshgrid(np.arange(256, dtype=np.float32), np.arange(64, dtype=np.float32))
def host():
    w = cv2.remap(patch, gx + fl[0], gy + fl[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    return np.clip(w * gn[..., None] + rs * 127.5, 0, 255).astype(np.uint8)
R["host_remap_gain_res_ms"] = bench(host, 500)

import coremltools as ct
for tag, mod, ref, outs in (("full", Full(net).eval(), ref_full, ["out", "flow", "gain", "resid"]), ("fields", Fields(net).eval(), ref_fields, ["flow", "gain", "resid"])):
    try:
        with torch.no_grad(): tr = torch.jit.trace(mod, ins, check_trace=False)
        ml = ct.convert(tr, inputs=[ct.TensorType(n, shape=t.shape) for n, t in zip(names_in, ins)], outputs=[ct.TensorType(o) for o in outs],
                        convert_to="mlprogram", compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS13)
        p = f"{OUT}/flownet_{tag}_fp16.mlpackage"; ml.save(p); R[f"coreml_{tag}"] = "converted"
        feed = {k: v.numpy() for k, v in zip(names_in, ins)}
        for cu in ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"):
            try:
                m = ct.models.MLModel(p, compute_units=getattr(ct.ComputeUnit, cu)); o = m.predict(feed)
                R[f"coreml_{tag}_{cu}_maxdiff"] = float(max(np.abs(np.asarray(o[k]) - r).max() for k, r in zip(outs, ref)))
                R[f"coreml_{tag}_{cu}"] = bench(lambda: m.predict(feed), 200)
                print(tag, cu, R[f"coreml_{tag}_{cu}"], "maxdiff", R[f"coreml_{tag}_{cu}_maxdiff"], flush=True)
            except Exception as e: R[f"coreml_{tag}_{cu}"] = f"FAILED: {type(e).__name__}: {str(e)[:200]}"; print(tag, cu, R[f"coreml_{tag}_{cu}"], flush=True)
    except Exception as e:
        R[f"coreml_{tag}"] = f"FAILED: {type(e).__name__}: {str(e)[:300]}"; print(tag, R[f"coreml_{tag}"], flush=True)
json.dump(R, open(f"{OUT}/export_report.json", "w"), indent=1); print(json.dumps(R, indent=1))
