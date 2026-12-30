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
    geowarp=geowarp                      proto/geowarp pure geometric warp (per-user calibration from the calib frames)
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


def make(spec):
    name, rest = spec.split("=", 1); kind, _, arg = rest.partition(":")
    if kind == "identity": return Identity(name)
    if kind == "onnx": return StedOnnx(name, arg)
    if kind == "pt": return StedTorch(name, arg)
    if kind == "geowarp": return GeoWarp(name, filtered=(arg != "raw"))
    if kind == "pre": sp, _, path = arg.partition(":"); return Precomputed(name, sp, path)
    raise ValueError(spec)
