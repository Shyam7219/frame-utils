"""EyeLock R14 / v7 "resynthesis" redirector = R13 pixel-mover (bounded flow + gain + disocclusion residual) + a small FiLM-conditioned
U-Net SYNTHESIS head that may REDRAW iris / sclera / lid detail anywhere inside the soft eye mask (alpha-blended additive residual on the
noise-matched warp, so the camera grain of the warp is kept). Fork of proto/r13_flow/train_flow.py: SAME env vars, val metrics, log json,
checkpoint names and chunk/resume protocol (proto/r14_resynth/make_driver2.py wraps it), plus:
  SYN_CH=12,24,48  MAX_SYN=1.25  ALPHA_BIAS=-3  INIT_CKPT=<v3/v6 flow .pt> (strict=False, only syn.* may be missing)  FREEZE_FLOW_IT=0
  W_SYN (L1 of what the head paints)  W_GRAIN (core-vs-ring Laplacian/high-pass log-ratio gap to the source = differentiable cue_sharp/noise)
  W_APER (image-space eye opening vs target / source: the flow-only lid metrics cannot see redrawn lids)  GAZE_AUG=0.5 (gaze/cam losses on a
  meet-codec copy half the time: painted patterns that only fool the estimator at full res do not survive)  SEL=v7
  new val metrics: alpha, syn_px, grain, img_open_pct / img_open_abs_pct, cam_img_open_pct, cam_deg_meet (estimator-gaming check)
  P1 detector-in-loop (off by default): D_MATCH=1 -> the adversarial D (W_ADV/ADV_START/ADV_RAMP/D_START/D_LR/R1_GAMMA/MEET_P) sees the
  eye patch exactly as bench/unified/detect.py does (u8 -> JPEG q90 -> meet codec w.p. MEET_P -> 128x512 ImageNet + jitter), same-person
  REAL camera-look vs OURS. D_ARCH=resnet34 (default) | resnet50 | patch | resnet18; D_PRETRAIN=1 (ImageNet; LOCAL default 0).
  The EVAL detector is detect.py's ImageNet ResNet18 and is never trained against (default D_ARCH differs) -> no judge hacking.
ckpt: {"flownet": state_dict, "cfg": {..., "arch": "resynth", "syn_ch", "max_syn"}} -> bench/unified/adapters.py must build ResynthNet when arch == resynth.

--- original R13 notes ---
EyeLock R13 "pixel-mover" redirector: two-eye 256x64 patch -> bounded dense flow + brightness gain + small inpaint residual.

ECC-Net / DeepWarp family: real eye pixels are MOVED (no painted "sticker" iris), only disoccluded sclera may be painted.
  inputs : src patch (3x64x256, ST-ED prep in [-1,1]), cond = (target pitch/yaw, current gaze or "none", flag), prior flow (2ch, px; zeros = none,
           or a GeoWarp geometric flow at inference)
  outputs: out image, flow (px, backward: out(x) = src(x + flow)), gain (x brightness), residual*mask (only where the flow opens up new area)

Kaggle (2x T4) usage is the same as train/kaggle_twoeye/inner_twoeye.py: downloads MPIIFaceGaze + FAZE labels itself, picks up the same optional
/kaggle/input datasets (mydots, lp_pairs, tabletgaze, columbia, eott, gi4e, sj/sx) and gaze_best.pt (training estimator for the gaze loss),
40-min chunks with resume (exit 3) and /kaggle/temp/DONE, so proto/r13_flow/make_driver.py can wrap it in the crash-proof driver.
LOCAL=1 runs the identical model/loss/loop on this Mac from train/mpii_twoeye_256x64.h5 (CPU/MPS smoke test).
Personal / non-commercial research use (MPIIFaceGaze CC BY-NC-SA).
"""
import os, sys, math, time, json, random, subprocess, zipfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# ================================================================ model (importable: export_flow.py uses these classes)
EYE_CX, EYE_CY = (63., 193.), 32.          # eye centres in the FAZE 256x64 patch (same as inner_twoeye.py EYE mask)
H, WD = 64, 256

class DS(nn.Module):   # MobileNet-style depthwise-separable block: dw3x3 -> BN -> ReLU6 -> pw1x1 -> BN -> ReLU6
    def __init__(s, ci, co, stride=1, dil=1):
        super().__init__()
        s.dw = nn.Conv2d(ci, ci, 3, stride, dil, dilation=dil, groups=ci, bias=False); s.b1 = nn.BatchNorm2d(ci)
        s.pw = nn.Conv2d(ci, co, 1, bias=False); s.b2 = nn.BatchNorm2d(co)
    def forward(s, x): return F.relu6(s.b2(s.pw(F.relu6(s.b1(s.dw(x))))))

class FiLM(nn.Module):   # per-channel scale/shift from the condition embedding; zero-init = identity at start
    def __init__(s, e, c):
        super().__init__(); s.l = nn.Linear(e, 2 * c); nn.init.zeros_(s.l.weight); nn.init.zeros_(s.l.bias)
    def forward(s, x, z):
        g, b = s.l(z).unsqueeze(-1).unsqueeze(-1).chunk(2, 1); return x * (1 + g) + b

def cond_vec(tgt, cur, has):
    """tgt, cur: (N,2) pitch/yaw rad; has: (N,1) 1 = current gaze known, 0 = none. -> (N,7)"""
    cur = cur * has
    return torch.cat([tgt, cur, has, (tgt - cur) * has], 1)

def proxy_prior(tgt, cur, has, k=18.0):
    """Cheap GeoWarp stand-in used in training: rigid iris-ish translation under a soft eye blob.
    Measured on MPII patches: +1 rad pitch moves the iris ~-15..-19 px in y, +1 rad yaw ~-16..-22 px in x.
    Backward flow f = -displacement = +k * (tgt - cur). (N,2,64,256) in px. has=0 -> zero prior."""
    d = (tgt - cur) * has * k                                   # (N,2): [pitch, yaw] -> fy, fx
    yy, xx = torch.meshgrid(torch.arange(H, device=tgt.device, dtype=tgt.dtype), torch.arange(WD, device=tgt.device, dtype=tgt.dtype), indexing="ij")
    blob = sum(torch.exp(-((xx - cx) / 24) ** 2 - ((yy - EYE_CY) / 11) ** 2) for cx in EYE_CX).clamp(0, 1)
    return torch.stack([d[:, 1].view(-1, 1, 1) * blob, d[:, 0].view(-1, 1, 1) * blob], 1)

def width_ch(ch, w):   # WIDTH multiplier: scale channels, round to a multiple of 4 (>= 8); w == 1 returns ch unchanged
    return tuple(ch) if w == 1 else tuple(max(8, int(round(c * w / 4)) * 4) for c in ch)


class FlowNet(nn.Module):
    def __init__(s, ch=(16, 24, 40, 64, 96), max_flow=8.0, max_gain=0.35, max_res=0.5, div_k=1.5, emb=64, prior_scale=8.0, warp_mode="bilinear", hp_sigma=0.0, noise=0.0, noise_edge=0.15, sharp=0.0):
        super().__init__(); c0, c1, c2, c3, c4 = ch
        s.nz, s.nze, s.sh = float(noise), float(noise_edge), float(sharp)   # sharp: MTF compensation of the WARPED image (no ghost)   # v3: FRESH noise matched to the skin's noise, only where interpolation removed it
        s.wm, s.hps = warp_mode, float(hp_sigma)   # detector fix: bicubic sampling + input noise re-injection (warping blurs and denoises the eye)
        s.mf, s.mg, s.mr, s.dk, s.ps = max_flow, max_gain, max_res, div_k, prior_scale
        s.cmlp = nn.Sequential(nn.Linear(7, emb), nn.ReLU(), nn.Linear(emb, emb), nn.ReLU())
        s.stem = nn.Sequential(nn.Conv2d(5, c0, 3, 1, 1, bias=False), nn.BatchNorm2d(c0), nn.ReLU6())          # 64x256
        s.e1 = nn.Sequential(DS(c0, c1, 2), DS(c1, c1))                                                       # 32x128
        s.e2 = nn.Sequential(DS(c1, c2, 2), DS(c2, c2))                                                       # 16x64
        s.e3 = nn.Sequential(DS(c2, c3, 2), DS(c3, c3))                                                       # 8x32
        s.e4 = nn.Sequential(DS(c3, c4, 2), DS(c4, c4), DS(c4, c4, dil=2))                                    # 4x16
        s.f4 = FiLM(emb, c4)
        s.d3 = DS(c4 + c3, c3); s.f3 = FiLM(emb, c3)
        s.d2 = DS(c3 + c2, c2); s.f2 = FiLM(emb, c2)
        s.d1 = DS(c2 + c1, c1); s.f1 = FiLM(emb, c1)
        s.d0 = DS(c1 + c0, c0); s.f0 = FiLM(emb, c0)
        s.h_flow = nn.Conv2d(c1, 3, 3, 1, 1)      # flow(2) + gain(1) at 32x128, upsampled -> smooth, less shake
        s.h_res = nn.Conv2d(c0, 4, 3, 1, 1)       # residual RGB(3) + mask logit(1) at full res
        s.h_gaze = nn.Linear(c4, 2)               # auxiliary current-gaze estimate (kept alive by direct label loss)
        for h in (s.h_flow, s.h_res): nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        with torch.no_grad(): s.h_res.bias[3] = -4.0   # mask starts ~0.02: begin as a pure mover
        yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(WD, dtype=torch.float32), indexing="ij")
        s.register_buffer("base", torch.stack([xx, yy], -1).unsqueeze(0))   # (1,H,W,2) pixel grid
        eye = sum(torch.exp(-((xx - cx) / 30) ** 2 - ((yy - EYE_CY) / 15) ** 2) for cx in EYE_CX).clamp(0, 1)
        sk = (eye < 0.05); sk[:2] = False; sk[-2:] = False; sk[:, :2] = False; sk[:, -2:] = False   # skin = away from the eyes and the border
        s.register_buffer("skin_idx", sk.flatten().nonzero()[:, 0], persistent=False)

    @staticmethod
    def interp_var(t, mode):
        """Sum of squared 1-D interpolation weights at fractional offset t (= variance kept from iid noise); 1 at t = 0."""
        if mode == "bicubic":   # PyTorch cubic convolution, A = -0.75
            A = -0.75; c1 = lambda x: ((A + 2) * x - (A + 3)) * x * x + 1; c2 = lambda x: ((A * x - 5 * A) * x + 8 * A) * x - 4 * A
            return c2(t + 1) ** 2 + c1(t) ** 2 + c1(1 - t) ** 2 + c2(2 - t) ** 2
        return (1 - t) ** 2 + t ** 2

    def fresh_noise(s, src, flow, w):
        """src: input that was warped, flow: (N,2,H,W) px, w: warped image. Returns fresh noise to add (detached statistics).
        sigma = robust (MAD) noise of the skin from a 3x3 Laplacian (white noise: std(lap) = sqrt(20) sigma); cross-channel
        correlation rho from the same Laplacians. Added variance = sigma^2 (1 - kept), kept = product of the interpolation
        weight energies at the per-pixel fractional offset (exactly 0 for integer / zero flow), gated to |flow| > ~0.3 px and
        suppressed on strong edges (no ghost iris/lid edge: nothing of the OLD position is re-added)."""
        with torch.no_grad():
            N, C = src.shape[:2]; x = src.float()
            lk = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]], device=x.device).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
            lap = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), lk, groups=C).flatten(2)[:, :, s.skin_idx]   # (N,C,P)
            sig = 1.4826 * lap.abs().median(-1).values / math.sqrt(20.)                                          # (N,C)
            lc = lap - lap.mean(-1, keepdim=True); lc = lc / lc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            rho = ((lc @ lc.transpose(1, 2)).sum((1, 2)) - C) / max(1, C * (C - 1)); rho = rho.clamp(0, 0.95).view(N, 1, 1, 1)
            f = flow.float(); t = f - f.floor()
            kept = s.interp_var(t[:, :1], s.wm) * s.interp_var(t[:, 1:], s.wm)
            mag = f.norm(dim=1, keepdim=True); gate = ((mag - 0.15) / 0.15).clamp(0, 1)
            wg = F.avg_pool2d(F.pad(w.float().mean(1, keepdim=True), (1, 1, 1, 1), mode="replicate"), 3, 1)   # smoothed: noise itself must not count as an edge
            gr = (F.pad(wg[..., :, 2:] - wg[..., :, :-2], (1, 1, 0, 0)).abs() + F.pad(wg[..., 2:, :] - wg[..., :-2, :], (0, 0, 1, 1)).abs()) * 0.5
            edge = (gr / s.nze).clamp(0, 1)
            amp = s.nz * sig.view(N, C, 1, 1) * (1 - kept).clamp(min=0).sqrt() * gate * (1 - edge)
        sh_ = tuple(w.shape); kw = dict(device=w.device, dtype=torch.float32)   # contiguous fresh tensors: randn_like on a strided view SIGFPEd on CPU (detect kernel)
        n = rho.sqrt() * torch.randn((sh_[0], 1) + sh_[2:], **kw) + (1 - rho).sqrt() * torch.randn(sh_, **kw)   # channel correlation = rho, unit variance
        return torch.nan_to_num(n * amp, nan=0.0, posinf=0.0, neginf=0.0).to(w.dtype)

    @staticmethod
    def up(x, ref): return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def fields(s, src, cond, prior):
        """-> flow (N,2,H,W px), gain (N,1,H,W), res (N,3,H,W), mask (N,1,H,W), gaze_est (N,2)"""
        z = s.cmlp(cond)
        x0 = s.stem(torch.cat([src, prior / s.ps], 1)); x1 = s.e1(x0); x2 = s.e2(x1); x3 = s.e3(x2); e4 = s.e4(x3); x4 = s.f4(e4, z)
        y3 = s.f3(s.d3(torch.cat([s.up(x4, x3), x3], 1)), z)
        y2 = s.f2(s.d2(torch.cat([s.up(y3, x2), x2], 1)), z)
        y1 = s.f1(s.d1(torch.cat([s.up(y2, x1), x1], 1)), z)
        y0 = s.f0(s.d0(torch.cat([s.up(y1, x0), x0], 1)), z)
        fg = s.up(s.h_flow(y1), y0)
        flow = prior + s.mf * torch.tanh(fg[:, :2])
        gain = 1 + s.mg * torch.tanh(fg[:, 2:3])
        r = s.h_res(y0); res = s.mr * torch.tanh(r[:, :3])
        # disocclusion gate: backward flow that STRETCHES the source (divergence > 0) reveals area that warping can only smear
        fx, fy = flow[:, :1], flow[:, 1:]
        div = (F.pad(fx[..., :, 2:] - fx[..., :, :-2], (1, 1, 0, 0)) + F.pad(fy[..., 2:, :] - fy[..., :-2, :], (0, 0, 1, 1))) * 0.5
        gate = F.max_pool2d((div * s.dk).clamp(0, 1), 5, 1, 2)
        mask = torch.sigmoid(r[:, 3:4]) * gate
        s._yz = (y0, z)   # R14: decoder features + condition embedding for the synthesis head (read and cleared in the same forward)
        return flow, gain, res, mask, s.h_gaze(e4.mean((2, 3)))   # pre-FiLM: no label leak from cond

    def warp(s, src, flow):
        g = s.base + flow.permute(0, 2, 3, 1)
        g = torch.stack([g[..., 0] / (WD - 1) * 2 - 1, g[..., 1] / (H - 1) * 2 - 1], -1)
        hp = 0; src0 = src
        if s.hps > 0:   # high-pass (sensor noise + finest grain) stays at its own pixel: only the low-pass content is moved -> eye noise = skin noise
            k = torch.exp(-torch.arange(-2, 3, device=src.device, dtype=src.dtype) ** 2 / (2 * s.hps ** 2)); k = k / k.sum(); C = src.shape[1]
            lo = F.conv2d(F.pad(src, (2, 2, 0, 0), mode="replicate"), k.view(1, 1, 1, 5).repeat(C, 1, 1, 1), groups=C)
            lo = F.conv2d(F.pad(lo, (0, 0, 2, 2), mode="replicate"), k.view(1, 1, 5, 1).repeat(C, 1, 1, 1), groups=C)
            hp = src - lo; src = lo
        w = F.grid_sample(src, g, mode=s.wm, padding_mode="border", align_corners=True) + hp
        if s.sh > 0:   # interpolation is a low-pass on texture too: unsharp the warped image by the per-pixel attenuation (1/sqrt(kept) - 1)
            with torch.no_grad():
                f = flow.float(); t = f - f.floor(); kept = s.interp_var(t[:, :1], s.wm) * s.interp_var(t[:, 1:], s.wm)
                amt = s.sh * ((f.norm(dim=1, keepdim=True) - 0.15) / 0.15).clamp(0, 1) * (kept.clamp(min=0.25).rsqrt() - 1).clamp(0, 1)
            C = w.shape[1]; k3 = torch.tensor([.25, .5, .25], device=w.device, dtype=w.dtype)
            bl = F.conv2d(F.pad(w, (1, 1, 0, 0), mode="replicate"), k3.view(1, 1, 1, 3).repeat(C, 1, 1, 1), groups=C)
            bl = F.conv2d(F.pad(bl, (0, 0, 1, 1), mode="replicate"), k3.view(1, 1, 3, 1).repeat(C, 1, 1, 1), groups=C)
            w = w + amt.to(w.dtype) * (w - bl)
        return w + s.fresh_noise(src0, flow, w) if s.nz > 0 else w

    def forward(s, src, cond, prior):
        flow, gain, res, mask, ge = s.fields(src, cond, prior)
        w = s.warp(src, flow)
        out = ((w + 1) * gain - 1) + mask * res       # brightness gain in [0,2] space, then residual only where the gate opens
        return out.clamp(-1, 1), flow, gain, res, mask, ge


class SynthHead(nn.Module):
    """R14 detail synthesis: in = [flow-warped image, source, flow/MAXF, eye mask, FlowNet decoder features y0] at 64x256.
    3 scales (64x256 / 32x128 / 16x64, dilated at the bottom: receptive field > an iris diameter), FiLM by the gaze condition at every scale.
    -> alpha (N,1,H,W) in (0,1), residual RGB (N,3,H,W) in [-max_syn, max_syn]. Zero-init output conv: residual 0 at start, so a model
    initialised from a flow checkpoint reproduces that checkpoint EXACTLY at it 0 (checked in SELFTEST_SYN)."""
    def __init__(s, ci, ch=(12, 24, 48), emb=64, max_syn=1.25, alpha_bias=-3.0):
        super().__init__(); a, b, c = ch; s.ms = float(max_syn)
        s.i0 = DS(ci, a); s.f0 = FiLM(emb, a)
        s.e1 = nn.Sequential(DS(a, b, 2), DS(b, b)); s.f1 = FiLM(emb, b)
        s.e2 = nn.Sequential(DS(b, c, 2), DS(c, c, dil=2), DS(c, c, dil=4)); s.f2 = FiLM(emb, c)
        s.d1 = DS(c + b, b); s.g1 = FiLM(emb, b)
        s.d0 = DS(b + a, a)
        s.out = nn.Conv2d(a, 4, 3, 1, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
        with torch.no_grad(): s.out.bias[3] = float(alpha_bias)
    def forward(s, x, z):
        up = FlowNet.up
        x0 = s.f0(s.i0(x), z); x1 = s.f1(s.e1(x0), z); x2 = s.f2(s.e2(x1), z)
        y1 = s.g1(s.d1(torch.cat([up(x2, x1), x1], 1)), z); y0 = s.d0(torch.cat([up(y1, x0), x0], 1))
        r = s.out(y0); return torch.sigmoid(r[:, 3:4]), s.ms * torch.tanh(r[:, :3])


class ResynthNet(FlowNet):
    """FlowNet + SynthHead. out = warp_gain + disocclusion residual + alpha * synth, alpha confined to the soft eye mask (skin, brows and
    the patch border stay EXACTLY the R13 mover output). Additive on the noise-matched warp: the camera grain stays; what is painted is
    pushed to the skin's sharpness/noise by W_GRAIN and the adversary. forward() returns the R13 6-tuple (adapters/eval unchanged);
    ret_syn = True appends (alpha, synth) for the training losses."""
    def __init__(s, syn_ch=(12, 24, 48), max_syn=1.25, alpha_bias=-3.0, **kw):
        super().__init__(**kw); c0 = s.d0.pw.out_channels; emb = s.cmlp[2].out_features
        s.syn = SynthHead(3 + 3 + 2 + 1 + c0, syn_ch, emb, max_syn, alpha_bias); s.ret_syn = False
        yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(WD, dtype=torch.float32), indexing="ij")
        s.register_buffer("smask", sum(torch.exp(-((xx - cx) / 30) ** 2 - ((yy - EYE_CY) / 15) ** 2) for cx in EYE_CX).clamp(0, 1).view(1, 1, H, WD), persistent=False)
    def forward(s, src, cond, prior):
        flow, gain, res, mask, ge = s.fields(src, cond, prior); y0, z = s._yz; s._yz = None
        w = s.warp(src, flow)
        base = ((w + 1) * gain - 1) + mask * res
        sm = s.smask.to(src.dtype).expand(src.shape[0], -1, -1, -1)
        alpha, rsyn = s.syn(torch.cat([base, src, flow / s.mf, sm, y0], 1), z); alpha = alpha * sm
        o = ((base + alpha * rsyn).clamp(-1, 1), flow, gain, res, mask, ge)
        return o + (alpha, rsyn) if s.ret_syn else o


def img_aperture(x, wins):
    """Image-space eye opening per eye (N,2): |d luminance / dy|-weighted std of y inside each eye window (lids + iris top/bottom).
    Vertical scale s about any centre -> x s; vertical translation -> ~unchanged. Needed because lid_ratio / open_ratio only read the FLOW
    and cannot see lids the synthesis head redraws."""
    g = x.float().mean(1, keepdim=True); gy = F.pad((g[..., 2:, :] - g[..., :-2, :]).abs(), (0, 0, 1, 1))
    yy = torch.arange(H, device=x.device, dtype=torch.float32).view(1, 1, H, 1); r = []
    for wn in wins:
        w = gy * wn; sw = w.sum((2, 3)).clamp(min=1e-6); ym = (w * yy).sum((2, 3)) / sw
        r.append(((w * (yy - ym.view(-1, 1, 1, 1)) ** 2).sum((2, 3)) / sw).clamp(min=1e-6).sqrt())
    return torch.cat(r, 1)


def grain_stats(x, core, ring):
    """Differentiable twin of the detector's sharp/noise cues (bench/unified/detect.py cue_feats): log var(Laplacian) and log std(high-pass)
    of the eye core vs the surrounding skin ring, luminance. (N,2)"""
    g = (x.float().clamp(-1, 1) + 1) * 127.5; g = (0.299 * g[:, :1] + 0.587 * g[:, 1:2] + 0.114 * g[:, 2:3])
    lk = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]], device=x.device).view(1, 1, 3, 3)
    lap = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), lk)
    k = torch.exp(-torch.arange(-3., 4., device=x.device) ** 2 / 2); k = (k / k.sum())
    bl = F.conv2d(F.pad(g, (3, 3, 0, 0), mode="replicate"), k.view(1, 1, 1, 7)); bl = F.conv2d(F.pad(bl, (0, 0, 3, 3), mode="replicate"), k.view(1, 1, 7, 1)); hp = g - bl
    def mv(t, m):   # masked variance per image
        n = m.sum(); mu = (t * m).sum((1, 2, 3)) / n; return ((t - mu.view(-1, 1, 1, 1)) ** 2 * m).sum((1, 2, 3)) / n
    return torch.stack([torch.log((mv(lap, core) + 1) / (mv(lap, ring) + 1)), torch.log(((mv(hp, core) + 1e-6).sqrt() + .1) / ((mv(hp, ring) + 1e-6).sqrt() + .1))], 1)


class Disc(nn.Module):
    """v3 small eye-patch discriminator (PatchGAN-style, spectral norm): (N,3,64,256) in [-1,1] -> (N,) logit (mean of a 4x16 map)."""
    def __init__(s, ch=(32, 64, 128, 128), sn=True):
        super().__init__(); sn = nn.utils.spectral_norm if sn else (lambda m: m); L, ci = [], 3
        for co in ch: L += [sn(nn.Conv2d(ci, co, 4, 2, 1)), nn.LeakyReLU(0.2, True)]; ci = co
        s.f = nn.Sequential(*L, sn(nn.Conv2d(ci, 1, 3, 1, 1)))
    def forward(s, x): return s.f(x.float()).mean((1, 2, 3))


def jpeg_t(x, q):
    """JPEG round trip of a [-1,1] batch on the CPU (cv2), returned on x's device (no gradient: use as a straight-through target)."""
    import cv2
    a = ((x.detach().float().clamp(-1, 1) + 1) * 127.5 + 0.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    o = np.stack([cv2.imdecode(cv2.imencode(".jpg", np.ascontiguousarray(i[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], 1)[:, :, ::-1] for i in a])
    return torch.from_numpy(o.astype(np.float32) / 127.5 - 1).permute(0, 3, 1, 2).to(x.device)


def codec(x, meet):
    """Meeting-codec augmentation, straight-through (forward = real JPEG, backward = identity). meet: 0.5x area downscale + JPEG q60 +
    bicubic up (= bench/unified/detect.py 'meet'); else JPEG q90 at full res (= the detector's per-patch re-encode)."""
    y = F.avg_pool2d(x.float(), 2) if meet else x.float()
    y = y + (jpeg_t(y, 60 if meet else 90) - y).detach()
    return F.interpolate(y, size=(H, WD), mode="bicubic", align_corners=False).clamp(-1, 1) if meet else y


_IMN = None
def dview(x, meet, jit=None):
    """D_MATCH=1 (P1 detector-in-loop): the eye patch exactly as bench/unified/detect.py's detector sees it, straight-through:
    uint8 rounding -> per-patch JPEG q90 (detect.py jpg) -> optional meet codec (128x32 area + q60 + bicubic up = detect.py meet)
    -> bilinear 128x512 -> ImageNet mean/std, + the detector's brightness/contrast jitter (same draw for the whole batch)."""
    global _IMN
    y = (x.float().clamp(-1, 1) + 1) / 2; y = y + (torch.round(y * 255) / 255 - y).detach(); y = y * 2 - 1
    y = y + (jpeg_t(y, 90) - y).detach()
    if meet: y = codec(y, True)
    y = F.interpolate((y + 1) / 2, size=(128, 512), mode="bilinear", align_corners=False)
    if _IMN is None or _IMN[0].device != y.device:
        _IMN = (torch.tensor([.485, .456, .406], device=y.device).view(1, 3, 1, 1), torch.tensor([.229, .224, .225], device=y.device).view(1, 3, 1, 1))
    y = (y - _IMN[0]) / _IMN[1]
    if jit is not None: y = y * float(1 + jit[0]) + float(jit[1])
    return y


class DMatch(nn.Module):
    """D_MATCH=1 discriminator on dview() input -> (N,) logit. D_ARCH: resnet34 (default) | resnet50 | patch (v3 Disc) | resnet18.
    The EVAL detector (bench/unified/detect.py) is an ImageNet ResNet18: never train against it (resnet18 here = judge hacking risk,
    only for ablation); default resnet34 keeps the final metric a held-out detector."""
    def __init__(s, arch="resnet34", pretrained=True, ch=48):
        super().__init__(); s.arch = arch
        if arch == "patch": s.f = Disc(ch=(ch, 2 * ch, 4 * ch, 4 * ch), sn=False); return
        import torchvision
        w = {"resnet18": "IMAGENET1K_V1", "resnet34": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2"}[arch] if pretrained else None
        s.f = getattr(torchvision.models, arch)(weights=w); s.f.fc = nn.Linear(s.f.fc.in_features, 1)
    def forward(s, x): return s.f(x.float()) if s.arch == "patch" else s.f(x.float())[:, 0]


def lid_ratio(flow, img, wins):
    """Eye-aperture change (ratio - 1, + = wider) per eye, (N,2). Weighted LS slope b of fy vs y inside each eye window, weights =
    the source's vertical-edge strength (lids, iris top/bottom). Backward flow: out aperture = in aperture - (fy_lower - fy_upper),
    so a vertical scale s about any centre gives b = -s -> ratio - 1 = -b; a pure translation gives 0 (unlike the old divergence
    window mean, which integrates a derivative of a compact bump and is ~0 for ANY local motion)."""
    with torch.no_grad():
        g = img.float().mean(1, keepdim=True); gy = F.pad((g[..., 2:, :] - g[..., :-2, :]).abs(), (0, 0, 1, 1)); gy = F.avg_pool2d(gy, 3, 1, 1)
    yy = torch.arange(H, device=flow.device, dtype=torch.float32).view(1, 1, H, 1); fy = flow[:, 1:].float(); r = []
    for wn in wins:
        w = gy * wn; sw = w.sum((2, 3)).clamp(min=1e-6)
        ym = (w * yy).sum((2, 3)) / sw; fm = (w * fy).sum((2, 3)) / sw
        dy = yy - ym.view(-1, 1, 1, 1)
        b = (w * dy * (fy - fm.view(-1, 1, 1, 1))).sum((2, 3)) / (w * dy * dy).sum((2, 3)).clamp(min=1e-6)
        r.append(-b)
    return torch.cat(r, 1)


def main():
    LOCAL = os.environ.get("LOCAL", "0") == "1"
    SEED = int(os.environ.get("SEED", "0")); RUN = os.environ.get("RUN", f"flow_seed{SEED}")
    HOURS = float(os.environ.get("HOURS", "3.0")); CHUNK_MIN = float(os.environ.get("CHUNK_MIN", "40")); ME_P = float(os.environ.get("ME_P", "0.0"))
    W = os.environ.get("OUT_DIR", "/kaggle/working"); T = os.environ.get("TMP_DIR", "/kaggle/temp"); os.makedirs(T, exist_ok=True); os.makedirs(W, exist_ok=True)
    STATE = f"{T}/flow_state.pt"; MAX_IT = int(os.environ.get("MAX_IT", "0")); EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "500"))
    def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
    import cv2, glob as _g
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    DEV = "cuda" if torch.cuda.is_available() else ("mps" if (LOCAL and os.environ.get("MPS", "0") == "1" and torch.backends.mps.is_available()) else "cpu")
    if DEV == "cpu": torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    AMP = DEV == "cuda"

    # ------------------------------------------------------------ 1. data (same FAZE 256x64 patches + optional datasets as inner_twoeye.py)
    DATA = {}
    if LOCAL:   # this Mac: prebuilt patches (train/build_patches.py, identical normalisation)
        import h5py
        R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        f = h5py.File(os.environ.get("H5", f"{R}/train/mpii_twoeye_256x64.h5"), "r"); NPER = int(os.environ.get("NPER", "400"))
        for p in os.environ.get("PEOPLE", "p00,p01,p02,p03,p11,p12").split(","):
            n = f[p]["labels"].shape[0]; ix = np.linspace(0, n - 1, min(NPER, n)).astype(int)
            DATA[p] = (f[p]["pixels"][ix], f[p]["labels"][ix].astype(np.float32))
        _GZ = [os.environ["GN_PATH"]] if os.environ.get("GN_PATH") else []
    else:
        sh("pip -q install lpips h5py")
        if not os.path.exists(f"{T}/MPIIFaceGaze.zip"): sh(f"wget -q --tries=8 --waitretry=30 --retry-on-http-error=429,500,502,503,504 -O {T}/MPIIFaceGaze.zip http://datasets.d2.mpi-inf.mpg.de/MPIIGaze/MPIIFaceGaze.zip")
        if not os.path.exists(f"{T}/sup.h5"): sh(f"wget -q --tries=8 --waitretry=30 --retry-on-http-error=429,500,502,503,504 -O {T}/sup.h5 https://files.ait.ethz.ch/projects/faze/preprocessing/MPIIFaceGaze_supplementary.h5")
        if not os.path.exists(f"{T}/sfm.npy"): sh(f"wget -q --tries=8 --waitretry=30 --retry-on-http-error=429,500,502,503,504 -O {T}/sfm.npy https://raw.githubusercontent.com/swook/faze_preprocess/master/sfm_face_coordinates.npy")
        if not os.path.isdir(f"{T}/MPIIFaceGaze"): zipfile.ZipFile(f"{T}/MPIIFaceGaze.zip").extractall(T)
        import h5py
        if not os.path.exists(f"{T}/patches.npz"):
            from concurrent.futures import ProcessPoolExecutor
            sup = h5py.File(f"{T}/sup.h5", "r")
            with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
                for pid in sorted(sup.keys()):
                    g = sup[pid]; jobs = [(T, g["file_name"][i].decode(), g["camera_parameters"][i], g["distortion_parameters"][i], g["head_pose"][i], g["3d_gaze_target"][i]) for i in range(g["file_name"].shape[0])]
                    r = [x for x in ex.map(faze_one, jobs, chunksize=64) if x is not None]
                    DATA[pid] = (np.stack([x[0] for x in r]), np.stack([np.concatenate([x[1], x[2]]) for x in r])); print(pid, len(r), flush=True)
            np.savez(f"{T}/patches.npz", **{f"{k}_x": v[0] for k, v in DATA.items()}, **{f"{k}_y": v[1] for k, v in DATA.items()})
        else:
            z = np.load(f"{T}/patches.npz"); DATA = {k[:-2]: (z[k], z[k[:-2] + "_y"]) for k in z.files if k.endswith("_x")}
        _GZ = _g.glob("/kaggle/input/**/gaze_best.pt", recursive=True)
    dj = lambda B: np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for b in B])
    class Jpg:   # lazy image list (big datasets stay compressed in RAM)
        def __init__(s, b): s.b = b
        def __len__(s): return len(s.b)
        def __getitem__(s, i): return np.ascontiguousarray(cv2.imdecode(np.frombuffer(s.b[i], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])
    ME, TP = [], []
    for f in ([] if LOCAL else _g.glob("/kaggle/input/**/mydots.npz", recursive=True)):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k.endswith("_y"): g = k[:-2]; DATA[g] = (dj(z[g + "_jpg"]), z[k].astype(np.float32)); ME.append(g); print("personal", g, len(DATA[g][0]), flush=True)
    for f in ([] if LOCAL else _g.glob("/kaggle/input/**/lp_pairs.npz", recursive=True)):   # LivePortrait teacher pairs (private): REAL target image of the same frame
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k.endswith("_ty"): g = k[:-3]; TP.append((dj(z[g + "_jpg"]), dj(z[g + "_tjpg"]), z[g + "_y"].astype(np.float32), z[g + "_ty"].astype(np.float32))); print("teacher pairs", g, len(TP[-1][2]), flush=True)
    TP_P = float(os.environ.get("TP_P", "0"))
    # Columbia EXACT real pairs (train/build_columbia_pairs.py): same person + head pose, target = the real camera-look photo.
    # Direct supervised pixel target. Target is re-aligned to the source by the global phase-correlation shift (head jitter between
    # shots is not something the mover should learn), pairs with a big shift or an off-camera target (estimator tdev) are dropped.
    CX_P = float(os.environ.get("CX_P", "0")); CX_MAXSHIFT = float(os.environ.get("CX_MAXSHIFT", "6")); CX_MAXTDEV = float(os.environ.get("CX_MAXTDEV", "10"))
    CX_VAL = [f"{i:04d}" for i in range(1, 57) if i % 5 == 0] if os.environ.get("CX_VAL", "mod5") == "mod5" else os.environ["CX_VAL"].split(",")   # 11 held-out Columbia people
    CX, CXV, cx_stat = [], [], dict(kept=0, drop_shift=0, drop_tdev=0)
    _cxf = [os.environ["CX_PATH"]] if os.environ.get("CX_PATH") else ([] if LOCAL else _g.glob("/kaggle/input/**/cg_exact_pairs.npz", recursive=True))
    def _align(a, b):   # shift b onto a (global translation), returns aligned b and |shift|
        g = lambda x: cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(g(a), g(b), cv2.createHanningWindow((256, 64), cv2.CV_32F))
        return cv2.warpAffine(b, np.float32([[1, 0, -dx], [0, 1, -dy]]), (256, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), float(np.hypot(dx, dy))
    if CX_P > 0 and _cxf:
        z = np.load(_cxf[0], allow_pickle=True)
        for k in sorted(z.files):
            if not k.endswith("_ty"): continue
            g = k[:-3]; pid = g[2:]; A_, B_ = dj(z[g + "_jpg"]), dj(z[g + "_tjpg"]); keep, BB = [], []
            for i in range(len(A_)):
                bb, sh_ = _align(A_[i], B_[i])
                if sh_ > CX_MAXSHIFT: cx_stat["drop_shift"] += 1; continue
                if z[g + "_tdev"][i] > CX_MAXTDEV: cx_stat["drop_tdev"] += 1; continue
                keep.append(i); BB.append(bb)
            if not keep: continue
            keep = np.array(keep); cx_stat["kept"] += len(keep)
            (CXV if pid in CX_VAL else CX).append((A_[keep], np.stack(BB), z[g + "_y"][keep].astype(np.float32), z[g + "_ty"][keep].astype(np.float32)))
        print("columbia exact pairs", cx_stat, "train people", len(CX), "val people", len(CXV), flush=True)
    E = lambda k, d: os.environ.get(k, d) == "1"
    extra = [] if LOCAL else ((sorted(_g.glob("/kaggle/input/**/tabletgaze_*.npz", recursive=True)) if E("USE_TG", "0") else [])
                              + (sorted(_g.glob("/kaggle/input/**/columbia_*.npz", recursive=True)) if E("USE_CG", "1") else [])
                              + (sorted(_g.glob("/kaggle/input/**/eott_*.npz", recursive=True)) if E("USE_ET", "1") else [])
                              + (sorted(_g.glob("/kaggle/input/**/gi4e_*.npz", recursive=True)) if E("USE_GI", "0") else [])
                              + (sorted(_g.glob("/kaggle/input/**/sj_*.npz", recursive=True)) if E("USE_SJ", "0") else [])
                              + (sorted(_g.glob("/kaggle/input/**/sx_*.npz", recursive=True)) if E("USE_SX", "0") else []))
    for f in extra:
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k.endswith("_y"):
                g = k[:-2]
                if g.startswith("sh"): continue   # SaccadeJS held-out people: never trained on
                DATA[g] = (Jpg(z[g + "_jpg"]) if g.startswith(("sj", "sx")) else dj(z[g + "_jpg"]), z[k].astype(np.float32))
    # PERSONAL (Shyam-only, train/personal/build_personal.py; opt-in USE_SP=1, default off = behaviour + RNG stream unchanged):
    #   sp_personal.npz  sp<sess> (train groups) + spva<sess> (val: use VAL_SET=spva<sess>), labels FAZE (pitch, yaw, head p, y)
    #   sp_pairs.npz     spp<sess> REAL pairs: screen frame -> same-session camera-look frame (nearest head pose, re-aligned)
    #   spev*            held-out eval (never loaded here; proto/score_after.py SCORE_SHYAM=1 scores on the full frames)
    # SP_P = share of training draws from personal data (SP_ONLY=1: every draw), SPP_P = share of those that are REAL pairs.
    # PITCH_SIGN (default 1) multiplies the gaze pitch of sp* labels only: build_personal's report.json pitch_sign_check decides
    # (31 Dec smoke: good-light sessions screen-minus-cam pitch -7..-9 deg = FAZE-consistent -> keep 1). The live-app vertical
    # inversion seen by read_gate.py is in the live cond mapping, not in these labels.
    SP, SPP = [], []; SP_P = float(os.environ.get("SP_P", "0.5")); SP_ONLY = E("SP_ONLY", "0"); SPP_P = float(os.environ.get("SPP_P", "0.5"))
    PITCH_SIGN = float(os.environ.get("PITCH_SIGN", "1"))
    if E("USE_SP", "0"):
        for f in sorted(_g.glob(os.environ.get("SP_GLOB") or "/kaggle/input/**/sp_*.npz", recursive=True)):
            z = np.load(f, allow_pickle=True)
            for k in sorted(z.files):
                if k.endswith("_ty"):
                    g = k[:-3]
                    if g.startswith("spev"): continue
                    ya, yb = z[g + "_y"].astype(np.float32).copy(), z[k].astype(np.float32).copy(); ya[:, 0] *= PITCH_SIGN; yb[:, 0] *= PITCH_SIGN
                    SPP.append((dj(z[g + "_jpg"]), dj(z[g + "_tjpg"]), ya, yb))
                elif k.endswith("_y") and k[:-2] + "_ty" not in z.files:
                    g = k[:-2]
                    if g.startswith("spev") or not len(z[k]): continue
                    Y_ = z[k].astype(np.float32).copy(); Y_[:, 0] *= PITCH_SIGN; DATA[g] = (dj(z[g + "_jpg"]), Y_)
                    if not g.startswith("spva"): SP.append(g)
        print("PERSONAL sp groups", {g: len(DATA[g][1]) for g in SP}, "val", [g for g in DATA if g.startswith("spva")], "real pairs", sum(len(q[2]) for q in SPP),
              f"SP_P {SP_P} SP_ONLY {SP_ONLY} SPP_P {SPP_P} PITCH_SIGN {PITCH_SIGN}", flush=True)
    for _k in [k for k, v in DATA.items() if len(v[1]) == 0]: del DATA[_k]
    if CX_P > 0:   # person-level hold-out: CX val people never appear in training (neither as exact pairs nor as near-pairs)
        for _k in [k for k in DATA if k.startswith("cg") and k[2:] in CX_VAL]: del DATA[_k]
    LAB = ["p13", "p14"]                                            # lab test people: never trained on, never used for selection
    VAL = os.environ.get("VAL_SET", "p11,p12").split(",")          # checkpoint selection on people the lab test does not use (scientist.md: p13/p14 leak)
    TRAIN = [p for p in DATA if p not in VAL and p not in LAB and p not in ME and not p.startswith("sp")]   # personal sp*: drawn by SP_P only
    MP = [p for p in TRAIN if p[:1] == "p"]; OTH = [p for p in TRAIN if p[:1] != "p"]; MPII_P = float(os.environ.get("MPII_P", "0.6"))
    SJ = [p for p in OTH if p[:2] in ("sj", "sx")]; _sjs = set(SJ); OTH = [p for p in OTH if p not in _sjs]; NSJ = [p for p in TRAIN if p not in _sjs]; SJ_P = float(os.environ.get("SJ_P", "0.25"))   # SaccadeJS (~1.1k people) gets its own share, else it would take ~93 % of draws; empty when USE_SJ=0 -> behaviour + RNG stream unchanged
    LOOKS = tuple(os.environ.get("LOOKS_ONLY", "sj,sx,gi,tg").split(","))   # estimated labels: drive the condition by the training estimator instead (see below)
    HEAD_TOL = math.radians(float(os.environ.get("HEAD_TOL", "6")))   # pairs must share head pose: the mover should only explain the EYE change
    MAXD = math.radians(float(os.environ.get("MAXD", "25")))         # eye-contact regime: |target - current| up to ~25 deg
    ID_P = float(os.environ.get("ID_P", "0.1")); CAM_P = float(os.environ.get("CAM_P", "0.3"))
    print("DEV", DEV, "TRAIN people", len(TRAIN), f"(MPII {len(MP)}, other {len(OTH)}, SJ {len(SJ)} @ {SJ_P if SJ else 0}) VAL {VAL} teacher sets {len(TP)}", flush=True)

    def prep(x):   # ST-ED preprocessing: equalise luma, RGB in [-1, 1] (same as inner_twoeye.py)
        y = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0]); return (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
    def partner(p, i, Y):   # same person, similar head pose, gaze change within the eye-contact regime; CAM_P -> target near the camera
        hd = np.abs(Y[:, 2:4] - Y[i, 2:4]).max(1) if Y.shape[1] >= 4 else np.zeros(len(Y))
        gd = np.abs(Y[:, :2] - Y[i, :2]).max(1)
        ok = (hd < HEAD_TOL) & (gd < MAXD)
        if CAM_P and random.random() < CAM_P: ok2 = ok & (np.hypot(Y[:, 0], Y[:, 1]) < math.radians(4)); ok = ok2 if ok2.any() else ok
        c = np.nonzero(ok)[0]; return int(np.random.choice(c)) if len(c) else i
    def batch(pids, n, aug=True, pairs=None):
        A, B, LA, LB, LBL = [], [], [], [], []
        for _ in range(n):
            _sp = bool(SP) and aug and pairs is None and (SP_ONLY or random.random() < SP_P)   # no SP -> no RNG draw (old stream)
            if _sp and SPP and random.random() < SPP_P:   # personal REAL pair: real camera-look target image of the same session
                q = random.choice(SPP); i = np.random.randint(len(q[2])); a, b, ya, yb, lab = q[0][i], q[1][i], q[2][i], q[3][i], 1.
            elif _sp:
                p = random.choice(SP); X, Y = DATA[p]; i = np.random.randint(len(Y)); j = i if random.random() < ID_P else partner(p, i, Y)
                a, b, ya, yb, lab = X[i], X[j], Y[i], Y[j], 1.
            elif pairs is not None or (CX and aug and random.random() < CX_P):
                q = random.choice(pairs if pairs is not None else CX); i = np.random.randint(len(q[2])); a, b, ya, yb, lab = q[0][i], q[1][i], q[2][i], q[3][i], 1.
            elif TP and aug and random.random() < TP_P:
                q = random.choice(TP); i = np.random.randint(len(q[2])); a, b, ya, yb, lab = q[0][i], q[1][i], q[2][i], q[3][i], 1.
            else:
                if ME and aug and random.random() < ME_P: p = random.choice(ME)
                elif aug and SJ and random.random() < SJ_P: p = random.choice(SJ)
                elif aug and OTH and random.random() > MPII_P: p = random.choice(OTH)
                else: p = random.choice(NSJ if (aug and SJ and pids is TRAIN) else pids)
                X, Y = DATA[p]; i = np.random.randint(len(Y)); j = i if random.random() < ID_P else partner(p, i, Y)
                a, b, ya, yb, lab = X[i], X[j], Y[i], Y[j], 0. if p.startswith(LOOKS) else 1.
            if aug and random.random() < .5:   # colour/brightness jitter, identical for the pair
                gn = np.random.uniform(.8, 1.2, 3); a = np.clip(a * gn, 0, 255).astype(np.uint8); b = np.clip(b * gn, 0, 255).astype(np.uint8)
            A.append(prep(a)); B.append(prep(b)); LA.append(ya[:2]); LB.append(yb[:2]); LBL.append(lab)
        t = lambda v: torch.from_numpy(np.stack(v).astype(np.float32)).to(DEV, non_blocking=True)
        return t(A), t(B), t(LA), t(LB), t(LBL).view(-1, 1)

    # ------------------------------------------------------------ 2. model + training estimator + LPIPS
    MAXF = float(os.environ.get("MAX_FLOW", "8")); PRIOR_P = float(os.environ.get("PRIOR_P", "0.8")); PRIOR_K = float(os.environ.get("PRIOR_K", "18"))
    NONE_P = float(os.environ.get("NONE_P", "0.3"))   # share of samples trained WITHOUT a current-gaze estimate (has = 0)
    WARP = os.environ.get("WARP", "bilinear"); HP_SIGMA = float(os.environ.get("HP_SIGMA", "0"))
    NOISE = float(os.environ.get("NOISE", "0")); NOISE_EDGE = float(os.environ.get("NOISE_EDGE", "0.15")); SHARP = float(os.environ.get("SHARP", "0"))   # v3 fresh matched noise (1 = skin level)
    SYN_CH = tuple(int(c) for c in os.environ.get("SYN_CH", "12,24,48").split(",")); MAX_SYN = float(os.environ.get("MAX_SYN", "1.25")); ALPHA_BIAS = float(os.environ.get("ALPHA_BIAS", "-3"))
    WIDTH = float(os.environ.get("WIDTH", "1"))   # #2 capacity: channel multiplier on FlowNet + SynthHead (params ~ WIDTH^2; 2.8 ~ 1M). 1 = unchanged
    FLOW_CH = width_ch((16, 24, 40, 64, 96), WIDTH)
    if WIDTH != 1 and "SYN_CH" not in os.environ: SYN_CH = width_ch(SYN_CH, WIDTH)
    net = ResynthNet(ch=FLOW_CH, syn_ch=SYN_CH, max_syn=MAX_SYN, alpha_bias=ALPHA_BIAS, max_flow=MAXF, warp_mode=WARP, hp_sigma=HP_SIGMA, noise=NOISE, noise_edge=NOISE_EDGE, sharp=SHARP).to(DEV)
    print("ResynthNet params", sum(p.numel() for p in net.parameters()), "of which synth", sum(p.numel() for p in net.syn.parameters()), flush=True)
    _ic = os.environ.get("INIT_CKPT", "")
    if _ic and not LOCAL and not os.path.exists(_ic): _ic = next(iter(_g.glob(f"/kaggle/input/**/{os.path.basename(_ic)}", recursive=True)), "")
    if _ic and WIDTH != 1: print(f"INIT_CKPT ignored: WIDTH={WIDTH} changes every layer shape -> training from scratch", flush=True); _ic = ""
    if _ic:   # start from a trained R13 mover (v3 run A / v6): only the synthesis head is new
        _sd = torch.load(_ic, map_location="cpu", weights_only=False); _sd = _sd.get("flownet", _sd)
        mi, ux = net.load_state_dict(_sd, strict=False); assert not ux and all(k.startswith("syn.") for k in mi), (mi[:5], ux[:5])
        print("INIT_CKPT", _ic, "missing (new) keys", len(mi), flush=True)
    elif os.environ.get("INIT_CKPT"): print("INIT_CKPT not found -> training from scratch", flush=True)
    FREEZE_FLOW_IT = int(os.environ.get("FREEZE_FLOW_IT", "0")); FLOW_P = [q for n_, q in net.named_parameters() if not n_.startswith("syn.")]
    if os.environ.get("SELFTEST", "0") == "1":   # v3 unit checks (run on Kaggle; the Mac does no compute)
        with torch.no_grad():
            t1, t0_ = FlowNet(warp_mode=WARP, noise=1.0).to(DEV), FlowNet(warp_mode=WARP, noise=0.0).to(DEV)
            yy_ = torch.arange(H, device=DEV, dtype=torch.float32).view(1, 1, H, 1).expand(4, 3, H, WD)
            img = 0.3 * torch.sin(yy_ / 3) + 0.05 * torch.randn(4, 3, H, WD, device=DEV)
            lk = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]], device=DEV).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
            nsd = lambda x: (F.conv2d(x, lk, groups=3)[..., 8:-8, 8:-8].std() / math.sqrt(20)).item()
            nim = 0.05 * torch.randn(4, 3, H, WD, device=DEV)   # flat + white noise (no edges): fresh noise should restore the level
            z = torch.zeros(4, 2, H, WD, device=DEV); hz = torch.full_like(z, 0.5)
            st_ = dict(identity_maxerr=(t1.warp(img, z) - img).abs().max().item(), noise_in=nsd(nim), noise_warp_half_px=nsd(t0_.warp(nim, hz)), noise_warp_half_px_fresh=nsd(t1.warp(nim, hz)))
            yv = torch.arange(H, device=DEV, dtype=torch.float32).view(1, 1, H, 1).expand(4, 1, H, WD)
            lw = [torch.exp(-0.5 * ((torch.arange(WD, device=DEV).view(1, 1, 1, WD) - cx) / 16) ** 2 - 0.5 * ((yv[:1] - 26) / 12) ** 2) for cx in EYE_CX]
            st_["lid_translation"] = lid_ratio(torch.cat([z[:, :1], torch.full_like(z[:, 1:], 2.)], 1), img, lw).mean().item()
            st_["lid_scale_+10pct"] = lid_ratio(torch.cat([z[:, :1], -0.1 * (yv - 26)], 1), img, lw).mean().item()
            x8 = (img.clamp(-1, 1)); st_["jpeg_q90_l1"] = (jpeg_t(x8, 90) - x8).abs().mean().item(); st_["meet_l1"] = (codec(x8, True) - x8).abs().mean().item()
            print("SELFTEST", {k: round(v_, 4) for k, v_ in st_.items()}, flush=True)
    if os.environ.get("SELFTEST", "0") == "1":   # R14: zero-init synthesis = the plain mover, alpha confined to the eye mask
        with torch.no_grad():
            fm = FlowNet(max_flow=MAXF, warp_mode=WARP).to(DEV).eval(); rn = ResynthNet(syn_ch=SYN_CH, max_flow=MAXF, warp_mode=WARP).to(DEV).eval()
            rn.load_state_dict(fm.state_dict(), strict=False); xs = torch.rand(2, 3, H, WD, device=DEV) * 2 - 1; cs = torch.randn(2, 7, device=DEV) * .1; ps = torch.zeros(2, 2, H, WD, device=DEV)
            rn.ret_syn = True; o8 = rn(xs, cs, ps)
            print("SELFTEST_SYN", dict(zero_init_maxdiff=round((o8[0] - fm(xs, cs, ps)[0]).abs().max().item(), 6), alpha_outside_eye_max=round((o8[6] * (rn.smask < 1e-3)).max().item(), 6)), flush=True)
    net.ret_syn = True
    model = nn.DataParallel(net) if (DEV == "cuda" and torch.cuda.device_count() > 1) else net
    LP = None
    if os.environ.get("LPIPS", "1") == "1":
        try:
            import lpips; LP = lpips.LPIPS(net="alex", verbose=False).to(DEV).eval()
            for q in LP.parameters(): q.requires_grad = False
        except Exception as e: print("no LPIPS:", e, flush=True)
    GN = None   # gaze loss: our own ResNet18 training estimator (gaze_best.pt; trained without p13/p14). NEVER the held-out judges.
    if _GZ and os.environ.get("GAZE_LOSS", "1") == "1":
        import torchvision
        GN = torchvision.models.resnet18(); GN.fc = nn.Linear(512, 2); GN.load_state_dict(torch.load(_GZ[0], map_location="cpu")); GN = GN.to(DEV).eval()
        for q in GN.parameters(): q.requires_grad = False
        _gm = torch.tensor([.485, .456, .406], device=DEV).view(1, 3, 1, 1); _gs = torch.tensor([.229, .224, .225], device=DEV).view(1, 3, 1, 1)
    gaze_of = lambda x: GN(((x.float().clamp(-1, 1) + 1) / 2 - _gm) / _gs)
    # #3 LABEL_AGREE=deg (default 0 = off): the LOOKS_ONLY sources (sj, sx, gi, tg: geometry/screen-target labels, not measured gaze) have
    # two independent gaze readings per frame - the stored label and our training estimator GN (gaze_best.pt; never a held-out judge).
    # Frames where they disagree by > deg are dropped from TRAINING (val/lab/held-out people and MPII/Columbia/EOTT ground truth untouched).
    LABEL_AGREE = float(os.environ.get("LABEL_AGREE", "0"))
    if LABEL_AGREE > 0 and GN is None: print("LABEL_AGREE skipped: no training estimator (gaze_best.pt) loaded", flush=True)
    elif LABEL_AGREE > 0:
        _thr = math.radians(LABEL_AGREE); _kept = _tot = 0; _gone = []; _t0 = time.time()
        for p in [q for q in TRAIN if q.startswith(LOOKS)]:
            X, Y = DATA[p]; dv = []
            with torch.no_grad():
                for s0 in range(0, len(Y), 256):
                    xb = torch.from_numpy(np.stack([prep(X[i]) for i in range(s0, min(len(Y), s0 + 256))])).to(DEV)
                    dv.append(gaze_of(xb).float().cpu().numpy() - Y[s0:s0 + 256, :2])
            keep = np.nonzero(np.linalg.norm(np.concatenate(dv), axis=1) <= _thr)[0]; _tot += len(Y); _kept += len(keep)
            if len(keep) < 2: _gone.append(p); continue
            DATA[p] = (Jpg([X.b[i] for i in keep]) if isinstance(X, Jpg) else X[keep], Y[keep])
        for p in _gone: del DATA[p]
        TRAIN, SJ, OTH, NSJ = ([q for q in L_ if q in DATA] for L_ in (TRAIN, SJ, OTH, NSJ))
        print(f"LABEL_AGREE {LABEL_AGREE} deg on {LOOKS}: kept {_kept}/{_tot} frames, dropped {len(_gone)} people, {time.time() - _t0:.0f}s", flush=True)
    yy, xx = torch.meshgrid(torch.arange(64.), torch.arange(256.), indexing="ij")
    EYE = sum(torch.exp(-((xx - cx) / 30) ** 2 - ((yy - 32) / 15) ** 2) for cx in EYE_CX).clamp(0, 1).view(1, 1, 64, 256).to(DEV)
    EWM = 0.15 + EYE   # loss weight: around the eyes (rest of the face cannot be predicted from another frame)
    wl1 = lambda x, y: ((x - y).abs() * EWM).mean() / EWM.mean()
    Wt = dict(l1=float(os.environ.get("W_L1", "2")), lp=float(os.environ.get("W_LP", "1")), gaze=float(os.environ.get("W_GAZE", "5")), tv=float(os.environ.get("W_TV", "0.05")),
              gtv=float(os.environ.get("W_GTV", "0.5")), res=float(os.environ.get("W_RES", "0.5")), cyc=float(os.environ.get("W_CYC", "0.2")), aux=float(os.environ.get("W_AUX", "0.5")),
              cam=float(os.environ.get("CAM_W", "0")), fmag=float(os.environ.get("W_FMAG", "0.05")), open=float(os.environ.get("W_OPEN", "0")), lid=float(os.environ.get("W_LID", "0")),
              syn=float(os.environ.get("W_SYN", "0.05")), grain=float(os.environ.get("W_GRAIN", "0.5")), aper=float(os.environ.get("W_APER", "2")))
    APW = [torch.exp(-((xx - cx) / 20) ** 2 - ((yy - 32) / 16) ** 2).view(1, 1, 64, 256).to(DEV) for cx in EYE_CX]   # aperture windows: vs 16 -> 12.5 % stretch reads 12.4 %, a 2 px shift only -1.2 % (vs 10: -7 %)
    CORE = (EYE > 0.85).float(); RING = (F.max_pool2d((EYE > 0.1).float(), 13, 1, 6) > 0).float() * (EYE <= 0.1).float()   # = detect.py cue core / dilated ring
    GAZE_AUG = float(os.environ.get("GAZE_AUG", "0.5"))
    def gaug(x, train):   # gaze/cam losses see the meet codec half the time (straight-through JPEG): estimator-fooling detail does not pay
        return codec(x, True) if (train and random.random() < GAZE_AUG) else x
    LIDW = [torch.exp(-0.5 * ((xx - cx) / 16) ** 2 - 0.5 * ((yy - 26) / 12) ** 2).view(1, 1, 64, 256).to(DEV) for cx in EYE_CX]   # lid-slope windows (eyes sit ~y 22-32)
    OPB = [torch.exp(-((xx - cx) / 20) ** 2 - ((yy - 32) / 10) ** 2).view(1, 1, 64, 256).to(DEV) for cx in EYE_CX]   # per-eye lid-aperture window
    def open_ratio(flow):   # vertical stretch of each eye: backward flow with d(fy)/dy < 0 magnifies -> eye looks wider. (N,2) = aperture ratio - 1
        dy = F.pad(flow[:, 1:, 2:, :] - flow[:, 1:, :-2, :], (0, 0, 1, 1)) * 0.5
        return torch.cat([-(dy * b).sum((2, 3)) / b.sum() for b in OPB], 1)

    def cond_and_prior(src_lab, dst_lab, has, use_prior):
        c = cond_vec(dst_lab, src_lab, has)
        pr = proxy_prior(dst_lab, src_lab, has * use_prior, PRIOR_K)
        return c, pr
    def smooth(flow, img):   # edge-aware first-order smoothness (flow may break at lid/iris edges), in units of MAXF
        gx = (img[..., :, 1:] - img[..., :, :-1]).abs().mean(1, keepdim=True); gy = (img[..., 1:, :] - img[..., :-1, :]).abs().mean(1, keepdim=True)
        return ((flow[..., :, 1:] - flow[..., :, :-1]).abs() * torch.exp(-5 * gx)).mean() / MAXF + ((flow[..., 1:, :] - flow[..., :-1, :]).abs() * torch.exp(-5 * gy)).mean() / MAXF

    def step(a, b, la, lb, lab, train=True, eval_prior=True):
        n = a.shape[0]
        if GN is not None and bool((lab == 0).any()):   # looks-only people: condition from the training estimator (labels too biased)
            with torch.no_grad(): ea, eb = gaze_of(a), gaze_of(b)
            la = torch.where(lab > 0, la, ea); lb = torch.where(lab > 0, lb, eb)
        # bidirectional: a->b and b->a in one batch
        S, D, SL, DL = torch.cat([a, b]), torch.cat([b, a]), torch.cat([la, lb]), torch.cat([lb, la])
        g = torch.Generator().manual_seed(int(1e6 * random.random()))
        has = (torch.rand(2 * n, 1, generator=g) > (NONE_P if train else 0)).float().to(a.device)
        usep = (torch.rand(2 * n, 1, generator=g) < PRIOR_P).float().to(a.device) if train else torch.full((2 * n, 1), float(eval_prior), device=a.device)   # eval: deploy mode (prior on) or prior-free
        c, pr = cond_and_prior(SL, DL, has, usep)
        out, flow, gain, res, mask, ge, alpha, rsyn = model(S, c, pr)
        l1 = wl1(out, D); m = dict(l1=l1.item(), id_l1=wl1(S, D).item())   # id_l1: copy-the-input baseline (l1 < id_l1 = closer to the real target than doing nothing)
        lpv = LP(out, D).mean() if LP is not None else torch.zeros((), device=a.device); m["lpips"] = lpv.item()
        tv = smooth(flow, S); gtv = smooth(gain, S) * MAXF
        # residual sparsity: cheap inside the disocclusion gate (already enforced by the model), plus a global L1 on what it paints
        rs = (mask * res).abs().mean() + 0.1 * mask.mean(); m.update(tv=tv.item(), res=rs.item(), mask=mask.mean().item(), flow_px=flow.abs().mean().item(), dflow_px=(flow - pr).abs().mean().item(), gain_dev=(gain - 1).abs().mean().item())   # dflow = the network's OWN motion (flow_px alone was mostly the prior)
        idm = ((a - b).abs().flatten(1).amax(1) < 1e-6).float(); idm = torch.cat([idm, idm]).view(-1, 1, 1, 1)   # identity pairs (j == i): true motion is zero
        fmag = (((flow - pr) ** 2) * idm).sum() / (idm.sum() * flow[0].numel()).clamp(min=1) / MAXF   # zero motion ONLY where the truth is zero motion (was: on every pair -> pulled all motion to 0)
        aux = ((ge - SL).abs() * torch.cat([lab, lab])).mean(); m["aux_deg"] = math.degrees(((ge - SL).abs()).mean().item())
        op = open_ratio(flow); m["open_pct"] = 100 * op.mean().item(); m["open_abs_pct"] = 100 * op.abs().mean().item()   # + = eyes opened wider than the input
        lr_ = lid_ratio(flow, S, LIDW); m["lid_pct"] = 100 * lr_.mean().item()
        loss = Wt["lid"] * lr_.abs().mean() + Wt["open"] * op.abs().mean() + Wt["l1"] * l1 + Wt["lp"] * lpv + Wt["tv"] * tv + Wt["gtv"] * gtv + Wt["res"] * rs + Wt["aux"] * aux + Wt["fmag"] * fmag
        sy = (alpha * rsyn).abs().mean(); loss = loss + Wt["syn"] * sy; m.update(alpha=alpha.mean().item(), syn_px=sy.item())
        ia = img_aperture(out, APW) / img_aperture(D, APW) - 1; loss = loss + Wt["aper"] * ia.abs().mean(); m["img_open_pct"] = 100 * ia.mean().item(); m["img_open_abs_pct"] = 100 * ia.abs().mean().item()   # vs the REAL target (looking down closes the lids)
        gq = (grain_stats(out, CORE, RING) - grain_stats(D, CORE, RING)).abs().mean(); loss = loss + Wt["grain"] * gq; m["grain"] = gq.item()
        if GN is not None:
            go_ = gaze_of(gaug(out, train)); gl = (go_ - gaze_of(D).detach()).abs().mean(); loss = loss + Wt["gaze"] * gl; m["gaze_deg"] = math.degrees(gl.item())
            with torch.no_grad():   # does the output FOLLOW the request? estimator change vs label change (0 = identity, 1 = full move)
                req = (DL - SL) * has; got = (go_.float() - gaze_of(S).float()) * has
                m["follow"] = ((got * req).sum() / (req * req).sum().clamp(min=1e-8)).item(); m["move_err_deg"] = math.degrees((got - req).abs().mean().item())
        if Wt["cyc"]:   # cycle a -> b -> a: moving back must restore the source (stops identity collapse / one-way smearing)
            hb = has[:n]; c2, pr2 = cond_and_prior(lb, la, hb, usep[:n])
            back = model(out[:n], c2, pr2)[0]; cyc = wl1(back, a); loss = loss + Wt["cyc"] * cyc; m["cyc"] = cyc.item()
        if Wt["cam"] and GN is not None:   # eye contact: target (0,0); the ESTIMATOR CHANGE must equal the label change (bias cancels)
            z0 = torch.zeros_like(la); c3, pr3 = cond_and_prior(la, z0, torch.ones_like(lab), usep[:n])
            oc, fc = model(a, c3, pr3)[:2]; ce = (gaze_of(gaug(oc, train)) - gaze_of(a).detach() + la).abs().mean(); loss = loss + Wt["cam"] * ce; m["cam_deg"] = math.degrees(ce.item())
            if not train:   # estimator-gaming check: the same deploy output after the meeting codec (a painted pattern that only fools GN at full res shows up as cam_deg_meet >> cam_deg)
                with torch.no_grad(): m["cam_deg_meet"] = math.degrees((gaze_of(codec(oc, True)) - gaze_of(a) + la).abs().mean().item())
            ic_ = img_aperture(oc, APW) / img_aperture(a, APW) - 1; loss = loss + 0.5 * Wt["aper"] * ic_.abs().mean(); m["cam_img_open_pct"] = 100 * ic_.mean().item()
            gc_ = (grain_stats(oc, CORE, RING) - grain_stats(a, CORE, RING)).abs().mean(); loss = loss + Wt["grain"] * gc_; m["cam_grain"] = gc_.item()
            lc_ = lid_ratio(fc, a, LIDW); loss = loss + Wt["lid"] * lc_.abs().mean(); m["cam_lid_pct"] = 100 * lc_.mean().item()   # deploy case: target = camera
        # how much of the requested move did we get, measured on the image (estimator change vs label change), for eval only
        return loss, m

    SEL = os.environ.get("SEL", "gaze"); LR = float(os.environ.get("LR", "1e-3")); WARM = int(os.environ.get("WARMUP", "300")); BS = int(os.environ.get("BS", "48"))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); scaler = torch.amp.GradScaler("cuda", enabled=AMP)

    # ------------------------------------------------------------ v3: online adversarial eye-patch discriminator + held-out probe (person-disjoint)
    W_ADV = float(os.environ.get("W_ADV", "0")); ADV_START = int(os.environ.get("ADV_START", "3000")); ADV_RAMP = int(os.environ.get("ADV_RAMP", "3000"))
    D_START = int(os.environ.get("D_START", str(WARM))); DBS = int(os.environ.get("DBS", str(BS // 2))); MEET_P = float(os.environ.get("MEET_P", "0.5"))
    R1_G = float(os.environ.get("R1_GAMMA", "1.0")); PROBE_STEPS = int(os.environ.get("PROBE_STEPS", "150")); ADV = W_ADV > 0
    import hashlib
    h8 = lambda q: int(hashlib.md5(q.encode()).hexdigest()[:8], 16)
    def cam_pairs(p, cap=20):   # same person: genuine camera-look frame (REAL) + an unused off-camera frame (8-25 deg) with the nearest head pose (OURS input)
        X, Y = DATA[p]
        if Y.shape[1] < 4 or p.startswith(LOOKS): return []
        g = np.degrees(np.hypot(Y[:, 0], Y[:, 1])); R_ = np.where(g < 4)[0]; O_ = np.where((g > 8) & (g < 25))[0]
        if not len(R_) or not len(O_): return []
        R_ = np.random.RandomState(h8(p) % 2 ** 31).permutation(R_)[:cap]; out_, used = [], np.zeros(len(O_), bool)
        for r in R_:
            hd = np.abs(Y[O_, 2:4] - Y[r, 2:4]).max(1); hd[used] = 9.; k = int(np.argmin(hd))
            if hd[k] < HEAD_TOL: out_.append((int(r), int(O_[k]))); used[k] = True
        return out_
    DP = {}
    if ADV:
        for p in TRAIN:
            q = cam_pairs(p)
            if q: DP[p] = q
    # personal D (USE_SP + ADV): Shyam's own camera-look vs OURS-from-his-screen-frames, SP_D_P of every D batch (else D never sees him:
    # sp groups are outside TRAIN). Kept out of D_TR/D_SEL so the stranger probe stays clean; SP_D_P=0 = old behaviour.
    SP_D_P = float(os.environ.get("SP_D_P", "0.5")); DSPK = []
    if ADV and SP and SP_D_P > 0:
        for p in SP:
            q = cam_pairs(p, 400)
            if q: DP[p] = q; DSPK.append(p)
        print("ADV personal D pool", {p: len(DP[p]) for p in DSPK}, "SP_D_P", SP_D_P, flush=True)
    D_SEL = sorted(p for p in DP if h8(p) % 5 == 0 and p not in DSPK); D_TR = sorted(p for p in DP if p not in D_SEL and p not in DSPK)   # D_SEL: probe/selection people, never seen by the online D
    HELD = set(VAL) | set(LAB) | set(ME) | ({"cg" + c for c in CX_VAL} if CX_P > 0 else set())   # final-detector clean people: never in D_TR / D_SEL
    assert not (set(D_TR) & set(D_SEL)) and not ((set(D_TR) | set(D_SEL)) & HELD), "person leak"
    if ADV: print("ADV pools: D_TR", len(D_TR), "people", sum(len(DP[p]) for p in D_TR), "pairs | D_SEL", len(D_SEL), "people", sum(len(DP[p]) for p in D_SEL), "pairs", D_SEL, flush=True)
    _dc = int(os.environ.get("D_CH", "32"))   # smoke: SN + 32 ch was too weak (online AUC 0.65 vs fresh probe 0.82) -> D_SN=0, D_CH=48 (R1 keeps it stable)
    D_MATCH = os.environ.get("D_MATCH", "0") == "1"; D_ARCH = os.environ.get("D_ARCH", "resnet34")
    if D_MATCH and D_ARCH == "resnet18": print("WARNING D_ARCH=resnet18 = same family as the eval detector (judge-hacking risk); ablation only", flush=True)
    Dn = (DMatch(D_ARCH, pretrained=os.environ.get("D_PRETRAIN", "0" if LOCAL else "1") == "1", ch=_dc) if D_MATCH else
          Disc(ch=(_dc, 2 * _dc, 4 * _dc, 4 * _dc), sn=os.environ.get("D_SN", "1") == "1")).to(DEV) if ADV else None
    if ADV and D_MATCH: print(f"D_MATCH on: D_ARCH {D_ARCH}, {sum(q.numel() for q in Dn.parameters())/1e6:.1f}M params, input = detect.py view (u8 -> q90 -> meet p={MEET_P} -> 128x512 ImageNet)", flush=True)
    optD = torch.optim.Adam(Dn.parameters(), lr=float(os.environ.get("D_LR", "2e-4")), betas=(0.5, 0.99)) if ADV else None
    CM = EYE   # canonical soft eye mask: the edit is blended into the patch (live path / detector compositing)
    def dbatch(pool, n):
        R_, S_, L_ = [], [], []
        for _ in range(n):
            p = random.choice(DSPK) if DSPK and pool is D_TR and random.random() < SP_D_P else random.choice(pool); r, j = random.choice(DP[p]); X, Y = DATA[p]
            R_.append(prep(X[r])); S_.append(prep(X[j])); L_.append(Y[j, :2])
        t = lambda v: torch.from_numpy(np.stack(v).astype(np.float32)).to(DEV)
        return t(R_), t(S_), t(L_)
    def gen_cam(src, ls, train=True):   # OURS = redirect to the camera (deploy: current gaze known), composited with the eye mask
        n = src.shape[0]; one = torch.ones(n, 1, device=DEV)
        usep = (torch.rand(n, 1, device=DEV) < PRIOR_P).float() if train else one
        c, pr = cond_and_prior(ls, torch.zeros_like(ls), one, usep)
        return src * (1 - CM) + model(src, c, pr)[0].float() * CM
    def daug(x, rs):   # identical for both classes (applied to the concatenated batch): flip + small roll
        if rs.rand() < 0.5: x = x.flip(3)
        return torch.roll(x, (int(rs.randint(-3, 4)), int(rs.randint(-6, 7))), (2, 3))
    PS = None
    if ADV and D_SEL:
        R_, S_, L_, P_ = [], [], [], []
        for p in D_SEL:
            X, Y = DATA[p]
            for r, j in DP[p]: R_.append(prep(X[r])); S_.append(prep(X[j])); L_.append(Y[j, :2]); P_.append(p)
        PS = (torch.from_numpy(np.stack(R_)), torch.from_numpy(np.stack(S_)), torch.from_numpy(np.stack(L_).astype(np.float32)), np.array(P_))
    def auc_(y, p):
        from scipy.stats import rankdata
        y = np.asarray(y); p = np.asarray(p); k = ~np.isnan(p); y, p = y[k], p[k]; n1 = y.sum(); n0 = len(y) - n1
        return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))
    def cues(x):   # bench/unified/detect.py cue_feats: sharpness / noise of the eye core vs the surrounding skin (L channel)
        m_ = CM[0, 0].cpu().numpy(); core = m_ > 0.85; ring = cv2.dilate((m_ > 0.1).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=2).astype(bool) & (m_ <= 0.1)
        a = ((x.float().clamp(-1, 1) + 1) * 127.5 + .5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy(); o = []
        for i in a:
            g = cv2.cvtColor(np.ascontiguousarray(i), cv2.COLOR_RGB2LAB).astype(np.float32)[..., 0]; lap = cv2.Laplacian(g, cv2.CV_32F); hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
            o.append((np.log((lap[core].var() + 1) / (lap[ring].var() + 1)), np.log((hp[core].std() + .1) / (hp[ring].std() + .1))))
        return np.array(o)
    import torchvision
    def probe_auc(XR, XF, pid):
        """Fresh ImageNet ResNet18 per fold, 2-fold person-disjoint inside D_SEL, fixed budget + seed -> comparable across checkpoints
        (unlike the online D, which keeps getting stronger). Mirrors the final detector at small scale."""
        fo = np.array([h8(p + "probe") % 2 for p in pid]); f2 = np.r_[fo, fo]; y = np.r_[np.ones(len(pid)), np.zeros(len(pid))]
        X = torch.cat([XR, XF]); P = np.full(len(y), np.nan)
        mu = torch.tensor([.485, .456, .406], device=DEV).view(1, 3, 1, 1); sd = torch.tensor([.229, .224, .225], device=DEV).view(1, 3, 1, 1)
        nz = lambda x: ((x.to(DEV).float() + 1) / 2 - mu) / sd
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if DEV == "cuda" else []):
            torch.manual_seed(1234)
            for k in (0, 1):
                tr, te = np.where(f2 != k)[0], np.where(f2 == k)[0]
                if len(te) == 0 or len(set(y[tr])) < 2: continue
                pn = torchvision.models.resnet18(weights="IMAGENET1K_V1"); pn.fc = nn.Linear(512, 1); pn = pn.to(DEV).train()
                po = torch.optim.AdamW(pn.parameters(), 3e-4, weight_decay=1e-4); rs = np.random.RandomState(k)
                for _ in range(PROBE_STEPS):
                    I = torch.as_tensor(rs.choice(tr, min(64, len(tr)), replace=False))
                    l_ = F.binary_cross_entropy_with_logits(pn(daug(nz(X[I]), rs))[:, 0], torch.from_numpy(y[I.numpy()].astype(np.float32)).to(DEV))
                    po.zero_grad(); l_.backward(); po.step()
                pn.eval()
                with torch.no_grad(): P[te] = torch.cat([torch.sigmoid(pn(nz(X[torch.as_tensor(te[b:b + 256])]))[:, 0]) for b in range(0, len(te), 256)]).cpu().numpy()
        return auc_(y, P)
    _ident = {}
    def adv_eval():
        if PS is None: return {}
        net.eval(); XR, XS, XL, pid = PS; F_ = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            for b in range(0, len(pid), 128): F_.append(gen_cam(XS[b:b + 128].to(DEV), XL[b:b + 128].to(DEV), train=False).float().cpu())
        nz0, sh0 = net.nz, net.sh; net.nz = net.sh = 0.; F0 = []   # diagnostic: the same outputs WITHOUT fresh noise / MTF compensation
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            for b in range(0, len(pid), 128): F0.append(gen_cam(XS[b:b + 128].to(DEV), XL[b:b + 128].to(DEV), train=False).float().cpu())
        net.nz, net.sh = nz0, sh0
        XF = torch.cat(F_); r = {}; y = np.r_[np.ones(len(pid)), np.zeros(len(pid))]; yo = 1 - y   # yo: OURS = positive (cue AUC < 0.5 = OURS has less)
        cd = lambda Z, mt: torch.cat([codec(Z[b:b + 256].to(DEV), mt).cpu() for b in range(0, len(Z), 256)])
        for mode, mt in (("raw", False), ("meet", True)):
            cr, cf = cd(XR, mt), cd(XF, mt)
            with torch.no_grad(): po = torch.cat([Dn(torch.cat([cr, cf])[b:b + 256].to(DEV)) for b in range(0, 2 * len(pid), 256)]).float().cpu().numpy()
            r[f"donl_auc_{mode}"] = auc_(y, po); r[f"probe_auc_{mode}"] = probe_auc(cr, cf, pid)
            if not _ident.get(mode): cs = cd(XS, mt); _ident[mode] = probe_auc(cr, cs, pid); _ident["cue_" + mode] = cues(cs)
            r[f"ident_probe_auc_{mode}"] = _ident[mode]   # gaze floor: unedited off-camera frames vs real (detector ident = 0.81 / 0.72)
            if not mt:
                cR, cF = cues(cr), cues(cf)
                r["cue_sharp_auc"] = auc_(yo, np.r_[cR[:, 0], cF[:, 0]]); r["cue_noise_auc"] = auc_(yo, np.r_[cR[:, 1], cF[:, 1]])
                c0 = cues(cd(torch.cat(F0), False)); r["cue_sharp_auc_plain"] = auc_(yo, np.r_[cR[:, 0], c0[:, 0]]); r["cue_noise_auc_plain"] = auc_(yo, np.r_[cR[:, 1], c0[:, 1]])
                r["ident_cue_sharp_auc"] = auc_(yo, np.r_[cR[:, 0], _ident["cue_raw"][:, 0]]); r["ident_cue_noise_auc"] = auc_(yo, np.r_[cR[:, 1], _ident["cue_raw"][:, 1]])
        return r
    it, best, log, done_h = 0, 1e9, [], 0.
    import resource
    if os.path.exists(STATE):
        st = torch.load(STATE, map_location="cpu", weights_only=False); net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        if ADV and st.get("D") is not None: Dn.load_state_dict(st["D"]); optD.load_state_dict(st["optD"])
        it, best, log, done_h = st["it"], st["best"], st["log"], st["done_h"]; print(f"resumed at it {it}, {done_h:.2f} h done", flush=True)
    t0 = time.time() - done_h * 3600; chunk_start = time.time()
    CFG = dict(max_flow=MAXF, prior_k=PRIOR_K, warp=WARP, hp_sigma=HP_SIGMA, noise=NOISE, noise_edge=NOISE_EDGE, sharp=SHARP, arch="resynth", syn_ch=list(SYN_CH), max_syn=MAX_SYN, alpha_bias=ALPHA_BIAS, ch=list(FLOW_CH), width=WIDTH)
    def save_state():
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), it=it, best=best, log=log, done_h=(time.time() - t0) / 3600, D=Dn.state_dict() if ADV else None, optD=optD.state_dict() if ADV else None), STATE + ".tmp"); os.replace(STATE + ".tmp", STATE)
    def save(tag): torch.save({"flownet": net.state_dict(), "cfg": CFG, "it": it, "seed": SEED}, f"{W}/{RUN}_{tag}.pt")
    VB = [batch(VAL, int(os.environ.get("VAL_BS", str(BS))), aug=False) for _ in range(int(os.environ.get("VAL_BATCHES", "4")))] if all(v in DATA for v in VAL) else []   # fixed val set: comparable over time
    _rs = random.getstate(); _ns = np.random.get_state(); random.seed(7); np.random.seed(7)
    VBX = [batch(None, int(os.environ.get("VAL_BS", str(BS))), aug=False, pairs=CXV) for _ in range(int(os.environ.get("VAL_BATCHES", "4")))] if CXV else []   # fixed held-out exact pairs
    random.setstate(_rs); np.random.set_state(_ns)
    def evaluate():
        net.eval(); vm = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            for vb in VBX:
                for ep in (True, False):
                    rng_state = random.getstate(); random.seed(123); r = step(*vb, train=False, eval_prior=ep)[1]; random.setstate(rng_state)
                    vm.append({("cx_" if ep else "cxnp_") + k: x for k, x in r.items()})
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            for vb in VB:
                for ep in (True, False):   # deploy mode (proxy prior on) + prior-free mode (np_*): the old eval ONLY ran prior-free
                    rng_state = random.getstate(); random.seed(123); r = step(*vb, train=False, eval_prior=ep)[1]; random.setstate(rng_state)
                    vm.append({(k if ep else "np_" + k): x for k, x in r.items()})
        return {k: float(np.mean([x[k] for x in vm if k in x])) for k in set().union(*vm)} if vm else {}
    def seeded(f):   # fixed torch RNG for eval (fresh noise / prior sampling) -> comparable across checkpoints
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if DEV == "cuda" else []): torch.manual_seed(123); return f()
    if it == 0 and VB: v0 = seeded(evaluate); v0.update(seeded(adv_eval) if ADV else {}); log.append(dict(it=0, val=v0)); print("it 0 VAL", {k: round(x, 4) for k, x in v0.items()}, flush=True)
    PF = int(os.environ.get("PREFETCH", "0"))   # speed: N train batches built ahead by PF_THREADS threads (cv2/numpy release the GIL) so the GPU never waits on CPU aug; 0 = old path
    if PF:
        import queue, threading; _pq = queue.Queue(PF)
        def _pf():
            while True: _pq.put(batch(TRAIN, BS))
        for _ in range(int(os.environ.get("PF_THREADS", "3"))): threading.Thread(target=_pf, daemon=True).start()
    _tw = [0.0, 0]
    def next_batch():
        t_ = time.time(); r = _pq.get() if PF else batch(TRAIN, BS); _tw[0] += time.time() - t_; _tw[1] += 1
        if _tw[1] % 500 == 0: print(f"[speed] it {it} data_wait {_tw[0] / 500 * 1000:.1f} ms/it PREFETCH {PF}", flush=True); _tw[0] = 0.0
        return r
    while time.time() - t0 < HOURS * 3600 and (not MAX_IT or it < MAX_IT):
        if not LOCAL and time.time() - chunk_start > CHUNK_MIN * 60: save_state(); print(f"chunk end at it {it}, rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB", flush=True); sys.exit(3)
        net.train(); a, b, la, lb, lab = next_batch()
        if FREEZE_FLOW_IT:   # synthesis-only warm-up on a pretrained mover (re-applied every it: survives chunk resume)
            for q in FLOW_P: q.requires_grad_(it >= FREEZE_FLOW_IT)
        frac = (it / MAX_IT) if MAX_IT else min(1, (time.time() - t0) / (HOURS * 3600))
        for g_ in opt.param_groups: g_["lr"] = LR * min(1, (it + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * frac))
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP): loss, m = step(a, b, la, lb, lab)
        dstep = ADV and it >= D_START; wadv = W_ADV * min(1., max(0., (it - ADV_START) / max(1, ADV_RAMP))) if ADV else 0.
        if dstep:   # same person REAL camera-look vs OURS (off-camera -> camera); same codec mode + augmentation for both classes
            ra, sa, lsa = dbatch(D_TR, DBS); mt = random.random() < MEET_P; rs_ = np.random.RandomState(it); fl_, rr_, rc_ = rs_.rand() < .5, int(rs_.randint(-3, 4)), int(rs_.randint(-6, 7))
            aug = lambda x: torch.roll(x.flip(3) if fl_ else x, (rr_, rc_), (2, 3)); jit_ = (rs_.uniform(-.1, .1), rs_.uniform(-.1, .1)) if D_MATCH else None
            with torch.set_grad_enabled(wadv > 0), torch.autocast("cuda", dtype=torch.float16, enabled=AMP): fk = gen_cam(sa, lsa)
            if wadv > 0:   # non-saturating G loss, D frozen
                for q in Dn.parameters(): q.requires_grad_(False)
                ga = F.softplus(-Dn(dview(aug(fk), mt, jit_) if D_MATCH else codec(aug(fk), mt))).mean(); loss = loss + wadv * ga; m["g_adv"] = ga.item()
                for q in Dn.parameters(): q.requires_grad_(True)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 2.0); scaler.step(opt); scaler.update(); it += 1
        if dstep:   # D step (fp32, no scaler) + lazy R1 on reals every 4 its
            x_ = dview(aug(torch.cat([ra, fk.detach()])), mt, jit_) if D_MATCH else codec(aug(torch.cat([ra, fk.detach()])), mt); n_ = ra.shape[0]; lo = Dn(x_)
            ld = F.softplus(-lo[:n_]).mean() + F.softplus(lo[n_:]).mean()
            if R1_G > 0 and it % 4 == 0:
                xr = x_[:n_].detach().requires_grad_(True); gr_, = torch.autograd.grad(Dn(xr).sum(), xr, create_graph=True)
                ld = ld + R1_G / 2 * 4 * gr_.pow(2).sum((1, 2, 3)).mean()
            optD.zero_grad(set_to_none=True); ld.backward(); nn.utils.clip_grad_norm_(Dn.parameters(), 5.0); optD.step()
            m.update(d_loss=ld.item(), d_real=torch.sigmoid(lo[:n_]).mean().item(), d_fake=torch.sigmoid(lo[n_:]).mean().item(), wadv=wadv)
        if it % max(1, EVAL_EVERY // 5) == 0: print(f"it {it} loss {loss.item():.4f} " + " ".join(f"{k} {x:.4f}" for k, x in m.items()), flush=True)
        if it % EVAL_EVERY == 0 and VB:
            v = seeded(evaluate); v.update(seeded(adv_eval) if ADV else {}); score = (v["l1"] + v["lpips"] + 0.02 * v.get("gaze_deg", 0)) if SEL == "image" else (v.get("gaze_deg", 0) + 10 * v["l1"]) if SEL == "gaze" else (v.get("gaze_deg", 0) + 10 * v["l1"] + v.get("cx_gaze_deg", 0) + 10 * v.get("cx_l1", 0) + 5 * v.get("cx_lpips", 0))   # SEL=cxmix: + real-pair error on held-out Columbia people   # old score was ~all L1, and L1 cannot see a 1-2 px iris move -> picked identity
            if SEL == "v3":   # cxmix + held-out probe AUC (codec counts double) + eye-aperture change of the camera-target output; judge2 never used
                lid_ = np.mean([abs(v[k]) for k in ("cam_lid_pct", "cx_cam_lid_pct") if k in v] or [0.])
                score = score + 10 * max(0., v.get("probe_auc_meet", .5) - .5) + 5 * max(0., v.get("probe_auc_raw", .5) - .5) + 0.5 * lid_
            if SEL == "v7":   # v3 score + sharpness cue distance from chance + image-space opening of the deploy output + estimator-gaming gap
                lid_ = np.mean([abs(v[k]) for k in ("cam_lid_pct", "cx_cam_lid_pct") if k in v] or [0.])
                score = score + 10 * max(0., v.get("probe_auc_meet", .5) - .5) + 5 * max(0., v.get("probe_auc_raw", .5) - .5) + 0.5 * lid_
                score = score + 5 * abs(v.get("cue_sharp_auc", .5) - .5) + 0.5 * abs(v.get("cam_img_open_pct", 0.)) + 0.5 * max(0., v.get("cam_deg_meet", 0.) - v.get("cam_deg", 0.) - 1.)
            v["score"] = score; save(f"it{it}")
            if ADV and it < ADV_START + ADV_RAMP: score = 1e9   # only select once the adversarial weight is fully on
            log.append(dict(it=it, hours=(time.time() - t0) / 3600, train=m, val=v)); json.dump(log, open(f"{W}/{RUN}_log.json", "w"))
            print(f"it {it} VAL " + " ".join(f"{k} {x:.4f}" for k, x in sorted(v.items())), flush=True)
            if score < best: best = score; save("best")
    save("last"); json.dump(log, open(f"{W}/{RUN}_log.json", "w"))
    if not LOCAL: open(f"{T}/DONE", "w").write("ok")
    print("done", it, "best", best, flush=True)


_FACE3D = None
def faze_one(a):   # FAZE two-eye patch (focal 1300, distance 600, 256x64): identical to inner_twoeye.py one()
    import cv2
    T, fname, cam, dist, hp, tgt = a
    global _FACE3D
    if _FACE3D is None: _FACE3D = np.load(f"{T}/sfm.npy")
    FACE3D = _FACE3D
    def pitchyaw(v): v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])], np.float32)
    img = cv2.imread(f"{T}/MPIIFaceGaze/{fname}")
    if img is None: return None
    fx, fy, cx, cy = cam; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    img = cv2.undistort(img, K, dist)[:, :, ::-1]
    rvec, tvec = hp[:3].reshape(3, 1), hp[3:].reshape(3, 1); Rh, _ = cv2.Rodrigues(rvec)
    lm = (Rh @ FACE3D.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
    fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    R = np.stack([right, down, fwd]); C = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]])
    patch = cv2.warpPerspective(np.ascontiguousarray(img), C @ np.diag([1, 1, 600 / d]) @ R @ np.linalg.inv(K), (256, 64))
    g = tgt - g_o; g /= np.linalg.norm(g); hm = R @ Rh
    return patch.astype(np.uint8), pitchyaw(-(R @ g)), np.array([math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])], np.float32)


if __name__ == "__main__":
    main()
