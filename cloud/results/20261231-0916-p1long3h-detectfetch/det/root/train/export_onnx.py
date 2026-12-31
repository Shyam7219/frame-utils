"""Export our two-eye redirection model (encoder + rotation + decoder) to ONE ONNX graph.

  inputs : image [1,3,64,256] (ST-ED preprocessing: equalised luma, RGB in [-1,1]), target [1,2] (pitch, yaw rad; 0,0 = camera)
  outputs: redirected [1,3,64,256] in [-1,1], gaze [1,2] (model's own estimate of the current gaze)
usage: python export_onnx.py <checkpoint.pt> <out.onnx>
"""
import sys, os, torch, torch.nn as nn, torch.nn.functional as F
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/benchdata/STED-gaze")
from core import DefaultConfig
cfg = DefaultConfig(); cfg.import_dict(dict(densenet_blocks=5, growth_rate=32, size_0d_unit=1024, num_1d_units=4, size_1d_unit=16, num_2d_units=4, size_2d_unit=16), strict=False)
from models.encoder import Encoder
from models.decoder import Decoder
CONF = [(0, 1024)] + [(1, 16)] * 4 + [(2, 16)] * 4


def rot2d(pl, inverse=False):
    c, s = torch.cos(pl), torch.sin(pl); o, z = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0])
    m1 = torch.stack([o, z, z, z, c[:, 0], -s[:, 0], z, s[:, 0], c[:, 0]], 1).view(-1, 3, 3)
    m2 = torch.stack([c[:, 1], z, s[:, 1], z, o, z, -s[:, 1], z, c[:, 1]], 1).view(-1, 3, 3)
    m = m2 @ m1; return m.transpose(1, 2) if inverse else m


class WarpHead(nn.Module):   # same as train/kaggle_twoeye/inner_twoeye.py
    def __init__(s, c=32, max_shift=0.35):
        super().__init__(); s.ms = max_shift
        L = [nn.Conv2d(6, c, 3, padding=1), nn.LeakyReLU(.2)]
        for d in (1, 2, 4, 8, 1): L += [nn.Conv2d(c, c, 3, padding=d, dilation=d), nn.LeakyReLU(.2)]
        s.body = nn.Sequential(*L); s.out = nn.Conv2d(c, 3, 3, padding=1)
    def forward(s, src, gen):
        o = s.out(s.body(torch.cat([src, gen], 1))); n, _, h, w = src.shape
        flow = torch.tanh(o[:, :2]) * s.ms; m = torch.sigmoid(o[:, 2:3]) * float(os.environ.get("PAINT", "1"))   # PAINT=0: real pixels moved only, no painted pixels
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        grid = torch.stack([xx, yy], -1).unsqueeze(0) + flow.permute(0, 2, 3, 1)
        return m * gen + (1 - m) * F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)


class Redirector(nn.Module):
    def __init__(self, ckpt):
        super().__init__()
        self.enc = Encoder(sum(d for d, _ in CONF), sum((d + 1) * k for d, k in CONF), CONF)
        self.dec = Decoder(sum((d + 1) * k for d, k in CONF)); self.dec.bottleneck_shape = (1, 4)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.enc.load_state_dict(ck["encoder"]); self.dec.load_state_dict(ck["decoder"])
        self.wh = None
        if ck.get("warp"): self.wh = WarpHead(max_shift=ck.get("max_shift") or 0.35); self.wh.load_state_dict(ck["warp"])

    def forward(self, image, target):
        pls, embs = self.enc(image)
        embs = list(embs); embs[-1] = rot2d(target) @ (rot2d(pls[-1], True) @ embs[-1])
        out = self.dec(embs)
        if self.wh is not None: out = self.wh(image, out)
        return out.clamp(-1, 1), pls[-1]


if __name__ == "__main__":
    ck, out = sys.argv[1], sys.argv[2]
    m = Redirector(ck).eval()
    torch.onnx.export(m, (torch.zeros(1, 3, 64, 256), torch.zeros(1, 2)), out, input_names=["image", "target"],
                      output_names=["redirected", "gaze"], opset_version=17, dynamo=False)
    import onnxruntime as ort, numpy as np, time
    s = ort.InferenceSession(out); x = np.random.uniform(-1, 1, (1, 3, 64, 256)).astype(np.float32); t = np.zeros((1, 2), np.float32)
    ref = m(torch.from_numpy(x), torch.from_numpy(t))[0].detach().numpy(); got = s.run(None, {"image": x, "target": t})[0]
    t0 = time.perf_counter()
    for _ in range(10): s.run(None, {"image": x, "target": t})
    print(f"exported {out}: max diff {abs(ref - got).max():.2e}, {(time.perf_counter() - t0) / 10 * 1000:.1f} ms/frame CPU")
