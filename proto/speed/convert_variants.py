"""Diagnose/fix the ANE fp16 error: convert variants of the shipped redirector and compare ANE output to torch fp32 on a REAL patch.
variants: nowarp (decoder output only, no WarpHead/grid_sample), safein (InstanceNorm rewritten: pre-scale by 1/S so x^2 stays
in fp16 range; IN is scale-invariant so the maths is unchanged), safein_nowarp.
usage: convert_variants.py <variant> [S]"""
import sys, os, time, numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(HERE))
var = sys.argv[1]; S = float(sys.argv[2]) if len(sys.argv) > 2 else 16.
sys.argv = [os.path.abspath(__file__)]; sys.path.insert(0, f"{R}/train"); os.chdir(f"{R}/train")
from export_onnx import Redirector
import coremltools as ct


class SafeIN(nn.Module):
    def __init__(self, eps, S): super().__init__(); self.eps, self.S = eps, S
    def forward(self, x):
        y = x * (1. / self.S); m = y.mean((2, 3), keepdim=True); c = y - m
        v = (c * c).mean((2, 3), keepdim=True); return c * torch.rsqrt(v + self.eps / (self.S * self.S))


def swap(mod):
    for n, ch in mod.named_children():
        if isinstance(ch, nn.InstanceNorm2d): assert not ch.affine; setattr(mod, n, SafeIN(ch.eps, S))
        else: swap(ch)


m = Redirector(f"{R}/models_ours/mf5_acc1.pt").eval()
if "nowarp" in var: m.wh = None
if "safein" in var: swap(m)
x = torch.from_numpy(np.load(f"{HERE}/sample_x.npy")); t = torch.tensor([[0.05, -0.1]])
full = Redirector(f"{R}/models_ours/mf5_acc1.pt").eval()
if "nowarp" in var: full.wh = None
with torch.no_grad(): ref = full(x, t)[0].numpy(); mine = m(x, t)[0].numpy()
print(var, "torch rewrite vs original max diff (grey):", float(np.abs(ref - mine).max() * 127.5))
with torch.no_grad(): tr = torch.jit.trace(m, (torch.zeros(1, 3, 64, 256), torch.zeros(1, 2)), check_trace=False)
ml = ct.convert(tr, inputs=[ct.TensorType("image", shape=(1, 3, 64, 256)), ct.TensorType("target", shape=(1, 2))],
                outputs=[ct.TensorType("redirected"), ct.TensorType("gaze")], convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS13)
p = f"{HERE}/models/redirector_fp16_{var}.mlpackage"; ml.save(p)
for cu in ("CPU_AND_NE", "CPU_AND_GPU"):
    mm = ct.models.MLModel(p, compute_units=getattr(ct.ComputeUnit, cu)); inp = {"image": x.numpy(), "target": t.numpy()}
    o = mm.predict(inp)["redirected"]
    for _ in range(5): mm.predict(inp)
    ts = []
    for _ in range(40): t0 = time.perf_counter(); mm.predict(inp); ts.append((time.perf_counter() - t0) * 1000)
    d = np.abs(o - ref) * 127.5
    print(f"  {var} {cu:11s} min {min(ts):6.2f} med {np.median(ts):6.2f} ms | vs torch fp32: max {d.max():.1f} mean {d.mean():.2f} p99 {np.percentile(d, 99):.1f} grey", flush=True)
