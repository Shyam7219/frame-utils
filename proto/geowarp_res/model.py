# GeoWarp + residual network. Works on the fixed 128x256 two-eye window of the 512 GazeNeRF crop (see build_data.py).
# Inputs : src (real window), geo (GeoWarp output window), flow (GeoWarp backward displacement, px), gate (where it may act).
# Outputs: out = geo + [S(geo, id + dflow) - S(geo, id)] + res
#          dflow = 2 px * tanh(.) * gate   (bounded flow correction, applied on top of GeoWarp's output)
#          res   = RES_MAX * tanh(.) * gate (bounded lid/sclera colour residual, [0,1] image units)
# The last conv is zero-initialised, so dflow = res = 0 and out == geo bit-exactly at init (the two S() terms are the same op).
# Pure torch, no judge, no project imports: this file is copied as-is into the Kaggle kernel.
import torch, torch.nn as nn, torch.nn.functional as F

FLOW_MAX, RES_MAX = 2.0, 0.12


def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(s, i, o, stride=1):
        super().__init__(); s.a = cbr(i, o, stride); s.b = cbr(o, o)
    def forward(s, x): return s.b(s.a(x))


class GeoRes(nn.Module):
    def __init__(s, w=(16, 32, 64, 96)):
        super().__init__()
        s.e0 = Block(12, w[0]); s.e1 = Block(w[0], w[1], 2); s.e2 = Block(w[1], w[2], 2); s.e3 = Block(w[2], w[3], 2)
        s.d2 = Block(w[3] + w[2], w[2]); s.d1 = Block(w[2] + w[1], w[1]); s.d0 = Block(w[1] + w[0], w[0])
        s.head = nn.Conv2d(w[0], 5, 3, 1, 1)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)

    @staticmethod
    def base_grid(B, H, W, dev):
        ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
        return torch.stack([xs, ys], -1)[None].expand(B, H, W, 2)

    def forward(s, src, geo, flow, gate):
        """src, geo: (B,3,H,W) in [0,1]; flow: (B,2,H,W) px; gate: (B,1,H,W) in [0,1]. Returns out, dflow, res."""
        x = torch.cat([src * 2 - 1, geo * 2 - 1, (geo - src) * 4, flow / 2, gate * 2 - 1], 1)
        e0 = s.e0(x); e1 = s.e1(e0); e2 = s.e2(e1); e3 = s.e3(e2)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        d2 = s.d2(torch.cat([up(e3, e2), e2], 1)); d1 = s.d1(torch.cat([up(d2, e1), e1], 1)); d0 = s.d0(torch.cat([up(d1, e0), e0], 1))
        o = s.head(d0)
        dflow = FLOW_MAX * torch.tanh(o[:, :2]) * gate; res = RES_MAX * torch.tanh(o[:, 2:5]) * gate
        B, _, H, W = geo.shape; g = s.base_grid(B, H, W, geo.device)
        norm = lambda p: torch.stack([p[..., 0] * (2 / (W - 1)) - 1, p[..., 1] * (2 / (H - 1)) - 1], -1)
        samp = lambda p: F.grid_sample(geo, norm(p), mode="bilinear", padding_mode="border", align_corners=True)
        out = geo + (samp(g + dflow.permute(0, 2, 3, 1)) - samp(g)) + res
        return out, dflow, res


def n_params(m): return sum(p.numel() for p in m.parameters())
