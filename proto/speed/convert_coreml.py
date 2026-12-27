"""Convert the shipped redirector (mf5_acc1.pt == models_ours/twoeye.onnx) to Core ML ML Program (fp16 + fp32) and count FLOPs.
usage: convert_coreml.py [ckpt] [outdir]"""
import sys, os, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(HERE))
sys.argv[0] = os.path.abspath(sys.argv[0]); sys.path.insert(0, f"{R}/train"); os.chdir(f"{R}/train")
from export_onnx import Redirector
ck = sys.argv[1] if len(sys.argv) > 1 else f"{R}/models_ours/mf5_acc1.pt"; out = sys.argv[2] if len(sys.argv) > 2 else f"{HERE}/models"
os.makedirs(out, exist_ok=True)
m = Redirector(ck).eval(); x = torch.zeros(1, 3, 64, 256); t = torch.zeros(1, 2)
# FLOPs by hooks (conv / convT / linear MACs)
macs = {"enc": 0, "dec": 0, "wh": 0, "fc": 0}
def hook(name):
    def f(mod, i, o):
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            k = mod.weight.numel() // (mod.groups if isinstance(mod, torch.nn.Conv2d) else 1)
            n = (o.numel() // o.shape[1]) * mod.weight.numel() // max(mod.groups, 1) if isinstance(mod, torch.nn.Conv2d) else i[0].numel() // i[0].shape[1] * mod.weight.numel()
            macs[name] += n
        elif isinstance(mod, torch.nn.Linear): macs[name] += mod.weight.numel()
    return f
for nm, sub in (("enc", m.enc), ("dec", m.dec), ("wh", m.wh)):
    for mod in sub.modules():
        mod.register_forward_hook(hook("fc" if isinstance(mod, torch.nn.Linear) else nm))
with torch.no_grad(): ref = m(torch.from_numpy(np.random.default_rng(0).uniform(-1, 1, (1, 3, 64, 256)).astype(np.float32)), t)
print("GMACs:", {k: round(v / 1e9, 3) for k, v in macs.items()}, "total", round(sum(macs.values()) / 1e9, 3), flush=True)
import coremltools as ct
with torch.no_grad(): tr = torch.jit.trace(m, (x, t), check_trace=False)
for prec in ("fp16", "fp32"):
    t0 = time.time()
    ml = ct.convert(tr, inputs=[ct.TensorType("image", shape=(1, 3, 64, 256)), ct.TensorType("target", shape=(1, 2))],
                    outputs=[ct.TensorType("redirected"), ct.TensorType("gaze")], convert_to="mlprogram",
                    compute_precision=ct.precision.FLOAT16 if prec == "fp16" else ct.precision.FLOAT32,
                    minimum_deployment_target=ct.target.macOS13)
    p = f"{out}/redirector_{prec}.mlpackage"; ml.save(p); print("saved", p, f"{time.time() - t0:.0f}s", flush=True)
