"""Export a gaze-blind (round 13) checkpoint to ONE ONNX graph + parity check + CPU latency + param count.

  inputs : image [1,3,64,256] (ST-ED preprocessing, [-1,1]), target [1,2] (pitch, yaw rad; 0,0 = camera),
           est_bias [1,2] (rad; personal estimator offset, = mean estimate on the user's own camera-look frames; zeros = off)
  outputs: redirected [1,3,64,256] in [-1,1], gaze [1,2] (frozen estimator's current gaze, bias-corrected)
GB_MODE=est: e_gaze = R(target) R(est - est_bias)^-1 e_gaze.   GB_MODE=abs: e_gaze = R(target) e_gaze (estimator only feeds the gaze output).
Head rotation is identity in both (target head = current head), exactly like train/export_onnx.py.
usage: python export_gb.py <checkpoint.pt> <out.onnx> [--no-est] [--bias-input | --bias=P,Y]
  default: 2 inputs (image, target) = drop-in for bench/ours_bench.py; est_bias baked as a constant (--bias=P,Y in rad, default 0,0)
  --bias-input: 3-input graph (image, target, est_bias) for the live app's per-user calibration
  --no-est (abs only): drop the estimator from the graph
"""
import sys, os, time, torch, torch.nn as nn, numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f"{R}/train")
import export_onnx as EX   # Encoder/Decoder/WarpHead/rot2d of the shipped exporter (same STED config)


class EstNet(nn.Module):   # must match inner_gazeblind.py
    def __init__(s, arch="r18"):
        super().__init__(); import torchvision as tv
        m = tv.models.resnet18() if arch == "r18" else tv.models.mobilenet_v3_small()
        if arch == "r18": m.fc = nn.Linear(512, 4)
        else: m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 4)
        s.m = m; s.register_buffer("mu", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)); s.register_buffer("sd", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
    def forward(s, x): return s.m(((x.clamp(-1, 1) + 1) / 2 - s.mu) / s.sd)


class GBRedirector(nn.Module):
    def __init__(self, ckpt, use_est=True):
        super().__init__()
        ck = torch.load(ckpt, map_location="cpu", weights_only=False); self.mode = ck.get("gb_mode", "est")
        self.enc = EX.Encoder(sum(d for d, _ in EX.CONF), sum((d + 1) * k for d, k in EX.CONF), EX.CONF)
        self.dec = EX.Decoder(sum((d + 1) * k for d, k in EX.CONF)); self.dec.bottleneck_shape = (1, 4)
        self.enc.load_state_dict(ck["encoder"]); self.dec.load_state_dict(ck["decoder"])
        self.wh = None
        if ck.get("warp"): self.wh = EX.WarpHead(max_shift=ck.get("max_shift") or 0.35); self.wh.load_state_dict(ck["warp"])
        self.est = None
        self.register_buffer("bias", torch.zeros(1, 2))
        if use_est or self.mode == "est": self.est = EstNet(ck.get("est_arch", "r18")); self.est.load_state_dict(ck["estimator"])

    def forward(self, image, target, est_bias=None):
        if est_bias is None: est_bias = self.bias
        pls, embs = self.enc(image); embs = list(embs)
        g = self.est(image)[:, :2] - est_bias if self.est is not None else pls[-1]
        embs[-1] = EX.rot2d(target) @ embs[-1] if self.mode == "abs" else EX.rot2d(target) @ (EX.rot2d(g, True) @ embs[-1])
        out = self.dec(embs)
        if self.wh is not None: out = self.wh(image, out)
        return out.clamp(-1, 1), g


def nparams(m): return sum(p.numel() for p in m.parameters()) if m is not None else 0


if __name__ == "__main__":
    ck, out = sys.argv[1], sys.argv[2]
    m = GBRedirector(ck, use_est="--no-est" not in sys.argv).eval()
    print(f"mode {m.mode}: params encoder {nparams(m.enc)/1e6:.2f}M decoder {nparams(m.dec)/1e6:.2f}M warp {nparams(m.wh)/1e6:.3f}M estimator {nparams(m.est)/1e6:.2f}M total {nparams(m)/1e6:.2f}M")
    z2 = torch.zeros(1, 2); BI = "--bias-input" in sys.argv
    for a in sys.argv:
        if a.startswith("--bias="): m.bias.copy_(torch.tensor([[float(v) for v in a[7:].split(",")]]))
    torch.onnx.export(m, (torch.zeros(1, 3, 64, 256), z2, z2) if BI else (torch.zeros(1, 3, 64, 256), z2), out,
                      input_names=["image", "target", "est_bias"] if BI else ["image", "target"], output_names=["redirected", "gaze"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "4"))
    s = ort.InferenceSession(out, so); x = np.random.uniform(-1, 1, (1, 3, 64, 256)).astype(np.float32)
    t = np.array([[0.05, -0.1]], np.float32); b = np.array([[0.02, 0.03]], np.float32)
    if not BI: b = m.bias.numpy()
    feed = {"image": x, "target": t, **({"est_bias": b} if BI else {})}
    with torch.no_grad(): ref = [v.numpy() for v in m(torch.from_numpy(x), torch.from_numpy(t), torch.from_numpy(b))]
    got = s.run(None, feed)
    print(f"parity: redirected max diff {abs(ref[0] - got[0]).max():.2e}, gaze max diff {abs(ref[1] - got[1]).max():.2e}")
    for _ in range(3): s.run(None, feed)
    ts = []
    for _ in range(20): t0 = time.perf_counter(); s.run(None, feed); ts.append((time.perf_counter() - t0) * 1000)
    print(f"ONNX CPU latency ({so.intra_op_num_threads} threads, loaded machine): median {np.median(ts):.1f} ms, min {min(ts):.1f} ms; file {os.path.getsize(out)/1e6:.1f} MB")
    if m.est is not None:   # estimator alone (its share of the frame budget)
        eo = out.replace(".onnx", "_est.onnx"); torch.onnx.export(m.est, (torch.zeros(1, 3, 64, 256),), eo, input_names=["image"], output_names=["est"], opset_version=17, dynamo=False)
        se = ort.InferenceSession(eo, so); [se.run(None, {"image": x}) for _ in range(3)]; te = []
        for _ in range(20): t0 = time.perf_counter(); se.run(None, {"image": x}); te.append((time.perf_counter() - t0) * 1000)
        print(f"  estimator alone: median {np.median(te):.1f} ms, min {min(te):.1f} ms")
