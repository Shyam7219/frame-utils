"""Candidate adapters for the unified scorecard.

An adapter is anything with
    name   : str
    space  : "eye256"  -> gets the FAZE two-eye patch (256x64 RGB uint8, focal 1300, d 600; target in that patch's frame)
             "crop512" -> gets the GazeNeRF-style face crop (512x512 RGB uint8, focal 1400, d 680; LP / GeoWarp space)
    calibrate(set_name, calib)   optional: calib = list of (image_in_space, meta) of REAL camera-look frames of the same
                                 person(s) (never test frames). A per-user method (GeoWarp) may use them; others ignore them.
    reset()                      optional: called at the start of every clip (temporal state)
    edit(img, meta) -> img       same shape/space. meta: id, set, pid, target (deg, (pitch,yaw) in this space's frame;
                                 (0,0)-equivalent = look at the camera), gt (deg or None), lmk (478x2 MediaPipe in crop512
                                 space or None), seq (clip id or None), t (s)
The harness owns everything else (normalisation, paste-back, judges, metrics), so every candidate is scored identically.

Spec strings for scorecard.py --cand (NAME=KIND[:ARG]):
    ident=identity                       unedited input (the "before" row)
    mf5_acc1=onnx:models_ours/mf5_acc1.onnx      ST-ED-family ONNX (image,target)->(redirected,gaze)
    r11=pt:path/to/ckpt.pt               ST-ED-family checkpoint via train/export_onnx.Redirector (torch, CPU)
    flow4=flow:/abs/path/flow_seed1_best.pt[:est|estnp|none]   proto/r13_flow pixel-mover (torch; default est = deploy mode)
    geowarp=geowarp                      proto/geowarp pure geometric warp (per-user calibration from the calib frames)
    m5c=cal:onnx:models_ours/mf5_acc1.onnx  per-person target-offset calibration around any eye256 adapter (class Cal)
    lp=pre:crop512:path/to/outputs.npz   precomputed outputs (e.g. LivePortrait run on a GPU): npz key = sample id, value = jpg/png bytes
"""
import os, sys, json
import numpy as np, cv2
from core import ROOT, session, THREADS


class Adapter:
    name, space = "base", "eye256"
    def calibrate(self, set_name, calib): pass
    def reset(self): pass
    def edit(self, img, meta): raise NotImplementedError


class Identity(Adapter):
    def __init__(s, name="ident", space="eye256"): s.name, s.space = name, space
    def edit(s, img, meta): return img.copy()


def _sted_io(run, eye_rgb, target_deg):
    """ours_bench.ours_redirect protocol: equalised luma in, output colour-matched back to the input patch."""
    y = cv2.cvtColor(eye_rgb, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
    x = (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
    out, est = run(x, np.radians(np.asarray(target_deg, np.float32))[None])
    out = (out[0].transpose(1, 2, 0) + 1) * 127.5
    out = (out - out.mean((0, 1))) / (out.std((0, 1)) + 1e-6) * eye_rgb.std((0, 1)) + eye_rgb.mean((0, 1))
    return np.clip(out, 0, 255).astype(np.uint8), np.degrees(np.asarray(est, float).reshape(-1)[:2])


class StedOnnx(Adapter):
    space = "eye256"
    def __init__(s, name, path):
        s.name = name; s.S = session(path if os.path.isabs(path) else os.path.join(ROOT, path)); s.last_est = None
    def edit(s, img, meta):
        out, s.last_est = _sted_io(lambda x, t: s.S.run(None, {"image": x, "target": t.astype(np.float32)}), img, meta["target"]); return out


class StedTorch(Adapter):
    space = "eye256"
    def __init__(s, name, path):
        import torch; torch.set_num_threads(THREADS); sys.path.insert(0, os.path.join(ROOT, "train"))
        from export_onnx import Redirector   # read-only import; same graph as the exported ONNX
        s.name, s.torch = name, torch; s.m = Redirector(path if os.path.isabs(path) else os.path.join(ROOT, path)).eval(); s.last_est = None
    def edit(s, img, meta):
        def run(x, t):
            with s.torch.no_grad(): o, e = s.m(s.torch.from_numpy(x), s.torch.from_numpy(t.astype(np.float32)))
            return o.numpy(), e.numpy()
        out, s.last_est = _sted_io(run, img, meta["target"]); return out


class FlowTorch(Adapter):
    """proto/r13_flow pixel-mover (FlowNet): flow + gain + gated residual on the eye256 patch. Fields are predicted from the
    equalised patch (training input) and applied to the RAW patch (real pixels moved, no colour matching needed).
    The current gaze is NOT given by the harness (gt would be cheating), so mode (spec 'flow:<ckpt>[:mode]') decides:
      est   (default) = deploy mode as trained (PRIOR_P 0.8): current gaze = the model's own aux head (pre-FiLM, pass 1, prior 0,
                        has 0), then pass 2 with has 1, cur = estimate, proxy geometric prior on
      estnp           = same estimate, prior off (VAL showed prior-on ~= prior-off)
      none            = has 0 (no current gaze; trained on 30 % of samples, never validated) -> single pass, prior off
      gn / gnnp       = current gaze from our ResNet18 training estimator (train/outputs/gaze/gaze_best.pt or $UNI_FLOW_GN;
                        raw RGB + ImageNet norm as it was trained; NOT a judge), prior on / off"""
    space = "eye256"
    def __init__(s, name, arg):
        import torch; torch.set_num_threads(THREADS); sys.path.insert(0, os.path.join(ROOT, "proto", "r13_flow"))
        import train_flow as TF   # model code only (main() is not run on import)
        path, _, mode = arg.partition(":"); s.mode = mode or "est"; assert s.mode in ("est", "estnp", "none", "gn", "gnnp"), s.mode
        ck = torch.load(path if os.path.isabs(path) else os.path.join(ROOT, path), map_location="cpu", weights_only=False)
        s.dev = "cuda" if torch.cuda.is_available() and os.environ.get("UNI_GPU", "1") == "1" else "cpu"
        s.rs = ck["cfg"].get("arch") == "resynth"   # R14 synthesis head (alpha*synth inside the eye mask) on top of the R13 warp
        if s.rs:
            sys.path.insert(0, os.path.join(ROOT, "proto", "r14_resynth")); import train_resynth as TR; c = ck["cfg"]
            s.m = TR.ResynthNet(syn_ch=tuple(c.get("syn_ch", (12, 24, 48))), max_syn=c.get("max_syn", 1.25), alpha_bias=c.get("alpha_bias", -3.0), max_flow=c.get("max_flow", 8.0), warp_mode=c.get("warp", "bilinear"), hp_sigma=c.get("hp_sigma", 0.0), noise=c.get("noise", 0.0), noise_edge=c.get("noise_edge", 0.15), sharp=c.get("sharp", 0.0)); s.m.load_state_dict(ck["flownet"]); s.m = s.m.to(s.dev).eval()
        else: s.m = TF.FlowNet(max_flow=ck["cfg"].get("max_flow", 8.0), warp_mode=ck["cfg"].get("warp", "bilinear"), hp_sigma=ck["cfg"].get("hp_sigma", 0.0), noise=ck["cfg"].get("noise", 0.0), noise_edge=ck["cfg"].get("noise_edge", 0.15), sharp=ck["cfg"].get("sharp", 0.0)); s.m.load_state_dict(ck["flownet"]); s.m = s.m.to(s.dev).eval()
        s.name, s.torch, s.TF, s.k = name, torch, TF, ck["cfg"].get("prior_k", 18.0); s.last_est = None; s.last_flow_px = None
        if s.mode.startswith("gn"):
            import torchvision
            s.gn = torchvision.models.resnet18(); s.gn.fc = torch.nn.Linear(512, 2)
            s.gn.load_state_dict(torch.load(os.environ.get("UNI_FLOW_GN", os.path.join(ROOT, "train", "outputs", "gaze", "gaze_best.pt")), map_location="cpu")); s.gn = s.gn.to(s.dev).eval()
            s.gm = torch.tensor([.485, .456, .406], device=s.dev).view(1, 3, 1, 1); s.gs = torch.tensor([.229, .224, .225], device=s.dev).view(1, 3, 1, 1)
    def edit(s, img, meta):
        T, TF = s.torch, s.TF
        y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
        x = T.from_numpy((cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]).to(s.dev)
        raw = T.from_numpy((img.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]).to(s.dev)
        tgt = T.tensor(np.radians(np.asarray(meta["target"], np.float32))[None], device=s.dev); z2 = T.zeros_like(tgt); z1 = T.zeros(1, 1, device=s.dev)
        zp = T.zeros(1, 2, 64, 256, device=s.dev)
        with T.no_grad():
            if s.mode == "none":
                flow, gain, res, mask, ge = s.m.fields(x, TF.cond_vec(tgt, z2, z1), zp)
            else:
                if s.mode.startswith("gn"): ge = s.gn(((raw + 1) / 2 - s.gm) / s.gs)
                else: ge = s.m.fields(x, TF.cond_vec(tgt, z2, z1), zp)[4]   # aux head ignores cond (pre-FiLM); prior input 0
                one = T.ones(1, 1, device=s.dev); pr = TF.proxy_prior(tgt, ge, one, s.k) if s.mode in ("est", "gn") else zp
                flow, gain, res, mask, _ = s.m.fields(x, TF.cond_vec(tgt, ge, one), pr)
            out = ((s.m.warp(raw, flow) + 1) * gain - 1) + mask * res
            if s.rs:
                y0, z = s.m._yz; s.m._yz = None; sm = s.m.smask.to(x.dtype)
                alpha, rsyn = s.m.syn(T.cat([out, x, flow / s.m.mf, sm, y0], 1), z); out = (out + alpha * sm * rsyn)
        s.last_est = np.degrees(ge[0].cpu().numpy().astype(float)); s.last_flow_px = float(flow.abs().mean())
        s.fields_np = dict(flow=flow[0].cpu().numpy(), gain=gain[0].float().cpu().numpy(), res=res[0].float().cpu().numpy(), mask=mask[0].float().cpu().numpy())
        return np.clip((out[0].clamp(-1, 1).cpu().numpy().transpose(1, 2, 0) + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)


class FlowFullRes(FlowTorch):
    """Same fields as FlowTorch (predicted on the 256x64 patch) but applied ONCE to the native-resolution frame: flow is carried to frame
    coordinates through the patch homography and the original frame is resampled with INTER_CUBIC, so interpolation blur sits at frame-pixel
    scale (far below patch scale when the eye is wider than 256 px). gain/res/mask are upsampled the same way. Eval-time only (no retrain).
    edit_full(full, We, meta, mask) returns the full frame."""
    def edit_full(s, full, We, meta, mask):
        H, Wd = full.shape[:2]; We = We.astype(np.float64); s.edit(cv2.warpPerspective(full, We, (256, 64)), meta); f = s.fields_np
        Winv = np.linalg.inv(We); up = lambda a: cv2.warpPerspective(a.astype(np.float32), Winv, (Wd, H), flags=cv2.INTER_LINEAR)
        ys, xs = np.mgrid[0:H, 0:Wd]; Pq = np.stack([xs, ys, np.ones_like(xs)], -1).astype(np.float64) @ We.T; px, py = (Pq[..., 0] / Pq[..., 2]).astype(np.float32), (Pq[..., 1] / Pq[..., 2]).astype(np.float32)
        fx = cv2.remap(f["flow"][0], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); fy = cv2.remap(f["flow"][1], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Q = np.stack([px + fx, py + fy, np.ones_like(px)], -1).astype(np.float64) @ Winv.T; sx, sy = (Q[..., 0] / Q[..., 2]).astype(np.float32), (Q[..., 1] / Q[..., 2]).astype(np.float32)
        warped = cv2.remap(full.astype(np.float32), sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) / 127.5 - 1
        gain = up(f["gain"][0])[..., None]; res = np.stack([up(f["res"][c]) for c in range(3)], -1); m = up(f["mask"][0])[..., None]
        # outside the patch support the up-sampled fields are 0: use identity there (gain 1, flow 0 via replicate, res 0)
        sup = up(np.ones((64, 256), np.float32))[..., None]; gain = gain + (1 - sup)
        out = (((warped + 1) * gain - 1) + m * res + 1) * 127.5
        a = up(mask)[..., None]
        return (full * (1 - a) + out * a).clip(0, 255).astype(np.uint8)


class Precomputed(Adapter):
    def __init__(s, name, space, path):
        s.name, s.space = name, space; z = np.load(path if os.path.isabs(path) else os.path.join(ROOT, path), allow_pickle=True)
        s.D = {k: z[k] for k in z.files}; s.missing = 0
    def edit(s, img, meta):
        b = s.D.get(meta["id"])
        if b is None: s.missing += 1; return img.copy()
        return cv2.cvtColor(cv2.imdecode(np.frombuffer(b.tobytes() if hasattr(b, "tobytes") else b, np.uint8), 1), cv2.COLOR_BGR2RGB)


class GeoWarp(Adapter):
    """proto/geowarp pure geometric warp. Target = the user's own camera-look iris position in eye-local coordinates,
    measured on the calib frames (median), exactly as proto/geowarp/step2_eval.make_user. For Shyam's sets the stored
    calibration (rho, lid model from his dot sweep) is used; for other people rho is fitted on their calib frames and the
    scalar upper-lid model (b_u = 1) is used because no dot sweep exists."""
    space = "crop512"
    SHYAM = ("shyam", "video", "stress")

    def __init__(s, name="geowarp", filtered=True):
        sys.path.insert(0, os.path.join(ROOT, "proto", "geowarp")); import common as GW
        s.name, s.GW, s.filtered = name, GW, filtered
        s.U = json.load(open(os.path.join(ROOT, "logs", "geowarp", "user.json"))); s.users = {}; s.reset()

    def _lmk(s, img, meta):
        p = meta.get("lmk")
        return p if p is not None else s.GW.landmarks(img)

    def calibrate(s, set_name, calib):
        GW = s.GW; by = {}
        for img, meta in calib: by.setdefault(meta["pid"], []).append((img, meta))
        for pid, L in by.items():
            u = dict(s.U); u["b_u"], u["b_l"] = 1.0, 0.0; u["method"] = "ref"
            obs = [(img, s._lmk(img, m)) for img, m in L]; obs = [(i, p) for i, p in obs if p is not None]
            if set_name not in s.SHYAM:
                rr = np.array([[o.r for o in GW.observe(i, p, None, "ref")] for i, p in obs])
                u["rho"] = np.median(rr, 0).tolist(); u["rho_rot"] = (1.76 * np.median(rr, 0)).tolist()
                u["use_lid_model"] = False; u["kappa_px"] = [[0, 0], [0, 0]]
            loc = np.array([[o.to_local(o.c) for o in GW.observe(i, p, u["rho"], "ref")] for i, p in obs])
            u["c_local"] = np.median(loc, 0); u["n_calib"] = len(obs); s.users[(set_name, pid)] = u

    def reset(s):
        s.flt = [s.GW.OneEuro(fmin=1.0, beta=0.08) for _ in range(2)]; s.prev = [None, None]

    def edit(s, img, meta):
        GW = s.GW; u = s.users.get((meta["set"], meta["pid"]))
        if u is None: return img.copy()
        p = s._lmk(img, meta)
        if p is None: return img.copy()
        obs = GW.observe(img, p, u["rho"], "ref"); tg = []
        for e, ob in enumerate(obs):
            if meta.get("seq") is not None and s.filtered:   # clip mode: One-Euro + saccade bypass on the requested shift (step2 clip "filtered")
                dl = (np.asarray(u["c_local"][e]) - ob.to_local(ob.c)) * ob.s
                if s.prev[e] is not None and np.linalg.norm(dl - s.prev[e]) > 2.0: s.flt[e].x = None
                s.prev[e] = dl; dl = s.flt[e](dl); tg.append(ob.c + dl[0] * ob.ex + dl[1] * ob.ey)
            else:
                tg.append(ob.to_img(u["c_local"][e]))
        return GW.apply(img, obs, tg, u)


class Cal(Adapter):
    """Per-person target-offset calibration around ANY eye256 adapter that takes a target (spec 'NAME=cal:<inner spec>').
    On that person's REAL camera-look calib frames only (the same frames GeoWarp gets; never test frames), find the target offset
    so that editing a camera-look frame changes its gaze as little as possible, measured by our TRAINING estimator
    (train/outputs/gaze/gaze_best.pt or $UNI_FLOW_GN; ResNet18, raw RGB + ImageNet norm) - never by a judge (sted/eth/l2cs).
      d_k = median g(edit(calib, target - off_k)) - median g(calib);  off_0 = 0, off_1 = d_0, then (default) plain fixed-point steps off_{k+1} = off_k + d_k (secant overshot on 20 noisy calib frames)
      off_{k+1} = off_k + d_k / gain_k (per-axis gain from the last two passes, clipped 0.5-1.5, if $UNI_CAL_MODE=secant; default fixed = plain
      off_k + d_k). $UNI_CAL_ITERS edit passes over the calib frames (default 4: residual < 0.5 deg by pass 3-4 in the self-check), |off| capped at $UNI_CAL_CAP (15 deg).
    Test frames are then edited with target = (0,0)-equivalent - off. A person with no calib frames gets off = 0."""
    space = "eye256"; wants_calib = True

    def __init__(s, name, inner_spec):
        import torch, torchvision; torch.set_num_threads(THREADS)
        s.inner = make("inner=" + inner_spec); assert s.inner.space == "eye256", "cal: wraps eye256 adapters only"
        s.name, s.torch, s.off, s.log = name, torch, {}, {}; s.iters = int(os.environ.get("UNI_CAL_ITERS", "4")); s.last_est = None
        s.mode = os.environ.get("UNI_CAL_MODE", "fixed"); s.cap = float(os.environ.get("UNI_CAL_CAP", "15"))   # fixed = plain fixed-point
        s.dev = "cuda" if torch.cuda.is_available() and os.environ.get("UNI_GPU", "1") == "1" else "cpu"
        g = torchvision.models.resnet18(); g.fc = torch.nn.Linear(512, 2)
        g.load_state_dict(torch.load(os.environ.get("UNI_FLOW_GN", os.path.join(ROOT, "train", "outputs", "gaze", "gaze_best.pt")), map_location="cpu"))
        s.gn = g.to(s.dev).eval()
        s.gm = torch.tensor([.485, .456, .406], device=s.dev).view(1, 3, 1, 1); s.gs = torch.tensor([.229, .224, .225], device=s.dev).view(1, 3, 1, 1)

    def gaze(s, imgs):   # degrees (pitch, yaw), eye-normalised frame (same frame as the target)
        T = s.torch; x = T.from_numpy(np.stack(imgs).astype(np.float32).transpose(0, 3, 1, 2) / 255).to(s.dev)
        with T.no_grad(): return np.degrees(s.gn((x - s.gm) / s.gs).cpu().numpy().astype(float))

    def calibrate(s, set_name, calib):
        s.inner.calibrate(set_name, calib); by = {}
        for img, m in calib: by.setdefault(m["pid"], []).append((img, m))
        for pid, L in by.items():
            g0 = np.median(s.gaze([i for i, _ in L]), 0); off = np.zeros(2); hist = []; pts = []
            for k in range(s.iters):
                s.inner.reset()
                ed = [s.inner.edit(i, dict(m, target=np.asarray(m["target"], float) - off)) for i, m in L]
                d = np.median(s.gaze(ed), 0) - g0; hist.append(d.round(2).tolist()); pts.append((off.copy(), d))
                if k == 0 or s.mode == "fixed": off = off + d
                else:   # secant: per-axis response gain of the edited gaze to the target offset (leaky models respond < 1)
                    (o1, d1), (o2, d2) = pts[-2], pts[-1]; do = o2 - o1
                    gain = np.where(np.abs(do) > 0.3, (d1 - d2) / np.where(np.abs(do) > 0.3, do, 1), 1.0).clip(0.5, 1.5)
                    off = off + d / gain
                off = off.clip(-s.cap, s.cap)
            s.off[(set_name, pid)] = off; s.log[(set_name, pid)] = dict(n=len(L), g0=g0.round(2).tolist(), resid_per_iter=hist, off=off.round(2).tolist())
            print(f"  cal {s.name} {set_name}/{pid}: n={len(L)} offset(p,y)={off.round(2).tolist()} change-per-iter={hist}", flush=True)
        s.inner.reset()

    def reset(s): s.inner.reset()

    def edit(s, img, meta):
        off = s.off.get((meta["set"], meta["pid"]), np.zeros(2))
        out = s.inner.edit(img, dict(meta, target=np.asarray(meta["target"], float) - off)); s.last_est = getattr(s.inner, "last_est", None); return out


def make(spec):
    name, rest = spec.split("=", 1); kind, _, arg = rest.partition(":")
    if kind == "cal": return Cal(name, arg)
    if kind == "identity": return Identity(name)
    if kind == "onnx": return StedOnnx(name, arg)
    if kind == "pt": return StedTorch(name, arg)
    if kind == "flow": return FlowTorch(name, arg)
    if kind == "frflow": return FlowFullRes(name, arg)
    if kind == "geowarp": return GeoWarp(name, filtered=(arg != "raw"))
    if kind == "pre": sp, _, path = arg.partition(":"); return Precomputed(name, sp, path)
    raise ValueError(spec)
