"""Unified EyeLock scorecard: shared geometry, judges, compositing and statistics.

Self-contained on purpose: it does NOT import bench/gaze_bench.py (that module loads the Locked Gaze weights at import).
The geometry/judge code below is copied from gaze_bench.py / ours_bench.py / proto/geowarp/common.py so the numbers are
the same protocol. All gaze angles in this package are DEGREES (pitch, yaw) unless a name ends in _rad.
"""
import os, sys, math, json
import numpy as np, cv2

ROOT = os.environ.get("EYELOCK_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # Kaggle: proto/kaggle_eval sets it
BD = os.path.join(ROOT, "benchdata")
OUTD = os.environ.get("EYELOCK_OUT") or os.path.join(ROOT, "logs", "unified"); CACHE = os.path.join(OUTD, "cache")
os.makedirs(CACHE, exist_ok=True)
THREADS = int(os.environ.get("UNI_THREADS", "2"))   # the Mac is shared with other agents: keep each job small
cv2.setNumThreads(THREADS)

import onnxruntime as ort


def session(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = THREADS; so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    prov = (["CUDAExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() and os.environ.get("UNI_GPU", "1") == "1" else []) + ["CPUExecutionProvider"]
    return ort.InferenceSession(path, so, providers=prov)


FACE3D = np.load(os.path.join(BD, "sfm_face_coordinates.npy"))   # 14 pts; [9:13] eye corners, [-1] face centre


# ---------------------------------------------------------------- angles
def py2vec(py_deg):
    p, y = np.radians(py_deg[0]), np.radians(py_deg[1])
    return np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])


def vec2py(v):
    v = v / np.linalg.norm(v); return np.degrees([math.asin(v[1]), math.atan2(v[0], v[2])])


def ang(a_deg, b_deg):
    return math.degrees(math.acos(np.clip(py2vec(a_deg) @ py2vec(b_deg), -1, 1)))


# ---------------------------------------------------------------- normalisation (faze / ST-ED / GazeNeRF)
def normaliser(rvec, tvec, K, origin, focal, size, dist_n=600.):
    """origin 'face' = sfm face centre, 'eyes' = mean of the inner eye corners (FAZE two-eye patch). Same as gaze_bench."""
    R_head, _ = cv2.Rodrigues(rvec)
    lm = (R_head @ FACE3D.T).T + tvec.T
    g_o = lm[-1] if origin == "face" else lm[10:12].mean(0)
    dist = np.linalg.norm(g_o); S = np.diag([1, 1, dist_n / dist])
    fwd = g_o / dist; down = np.cross(fwd, R_head[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    R = np.stack([right, down, fwd])
    C = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.]])
    return C @ S @ R @ np.linalg.inv(K), R, lm, g_o


def W_eye256(rv, tv, K): return normaliser(rv, tv, K, "eyes", 1300, (256, 64))[0]
def W_crop512(rv, tv, K): return normaliser(rv, tv, K, "face", 1400, (512, 512), 680.)[0]   # GazeNeRF-style (LP / GeoWarp space)


def cam_gaze_to_norm(g_cam, R): return vec2py(-(R @ g_cam))
def norm_to_cam_gaze(py_deg, R): return R.T @ (-py2vec(py_deg))


def eye_mask(W, rvec, tvec, K, size):
    """Same eye-region mask as gaze_bench: ellipses around each eye from the 3D eye corners."""
    pts = cv2.projectPoints(FACE3D[9:13], rvec, tvec, K, None)[0].reshape(-1, 2)
    m = np.zeros(size[::-1], np.float32)
    for a, b in ((0, 1), (2, 3)):
        p = cv2.perspectiveTransform(pts[[a, b]][None].astype(np.float64), W)[0]
        c = p.mean(0); w = np.linalg.norm(p[0] - p[1]); an = math.degrees(math.atan2(*(p[1] - p[0])[::-1]))
        cv2.ellipse(m, (int(c[0]), int(c[1])), (int(w * .75), int(w * .42)), an, 0, 360, 1., -1)
    return cv2.GaussianBlur(m, (0, 0), max(1., size[0] / 128))


try:   # opt-in pipeline fixes #7/#8 (PIPE_FIX=1, PASTE_MODE=eyeonly); absent module or no flag = legacy path below
    import pastefix as _PF
except Exception:
    _PF = None


def warp_in(full, W, size=(256, 64)):
    """Model-input normalise warp. Legacy bilinear unless PIPE_FIX=1 (anti-aliased cubic, see pastefix.py)."""
    if _PF is not None and _PF.flags()["fix"]: return _PF.warp_in(full, W, size, True)
    return cv2.warpPerspective(full, W, size)


def paste_back(img, patch, W, mask, src=None):
    """src = the model-input patch (needed by PASTE_MODE=eyeonly to find the pixels the edit changed)."""
    if _PF is not None and _PF.active(): return _PF.paste(img, patch, W, mask, src)
    H, Wd = img.shape[:2]; Winv = np.linalg.inv(W)
    p = cv2.warpPerspective(patch.astype(np.float32), Winv, (Wd, H), flags=cv2.INTER_LINEAR)
    a = cv2.warpPerspective(mask, Winv, (Wd, H), flags=cv2.INTER_LINEAR)[..., None]
    return (img * (1 - a) + p * a).astype(np.uint8)


def paste_changed(img, crop_in, crop_out, W):
    """crop512 adapters: put back only the pixels the adapter changed (same as proto/geowarp/step2_eval.py clip)."""
    if np.array_equal(crop_in, crop_out): return img.copy()
    H, Wd = img.shape[:2]; Wi = np.linalg.inv(W)
    diff = (np.abs(crop_out.astype(np.float32) - crop_in.astype(np.float32)).max(2) > 0).astype(np.float32)
    mm = cv2.GaussianBlur(cv2.dilate(diff, np.ones((5, 5))), (0, 0), 2)
    back = cv2.warpPerspective(crop_out, Wi, (Wd, H)); mb = cv2.warpPerspective(mm, Wi, (Wd, H))[..., None]
    return (mb * back + (1 - mb) * img).astype(np.uint8)


# ---------------------------------------------------------------- judges
_J = {}


def _eth():
    if "eth" not in _J: _J["eth"] = session(os.path.join(BD, "eth_xgaze_resnet18.onnx"))
    return _J["eth"]


def _l2cs():
    if "l2cs" not in _J: _J["l2cs"] = session(os.path.join(BD, "resnet18_gaze.onnx"))
    return _J["l2cs"]


def _sted():
    if "sted" not in _J:
        import torch, torchvision
        torch.set_num_threads(THREADS)

        class EvalNet(torch.nn.Module):   # ST-ED's evaluation ResNet-50 (gaze + head)
            def __init__(s):
                super().__init__(); s.resnet50 = torchvision.models.resnet50(weights=None)
                s.resnet50.maxpool = torch.nn.MaxPool2d(3, 1, 1); s.resnet50.fc = torch.nn.Linear(2048, 4)
            def forward(s, x): h = s.resnet50(x); return h[:, :2], h[:, 2:]
        j = EvalNet(); j.load_state_dict(torch.load(os.path.join(BD, "sted_weights", "at_step_0140000.pth.tar"), map_location="cpu", weights_only=False))
        _J["dev"] = "cuda" if torch.cuda.is_available() and os.environ.get("UNI_GPU", "1") == "1" else "cpu"
        _J["sted"] = (torch, j.eval().to(_J["dev"]))
    return _J["sted"]


def sted_pre(rgb):
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
    return (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]


def _imnet(f):  # f float [0,1] HWC
    return ((f - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)


def judge_sted(rgb, rv, tv, K):
    """ST-ED EvalNet R50 on the 128 face (focal 500, d 600); gaze in the face-normalised frame (compare to gt directly)."""
    torch, j = _sted(); W = normaliser(rv, tv, K, "face", 500, (128, 128))[0]
    with torch.no_grad(): g, _ = j(torch.from_numpy(sted_pre(cv2.warpPerspective(rgb, W, (128, 128)))).to(_J["dev"]))
    return np.degrees(g[0].cpu().numpy().astype(float))


def judge_eth(rgb, rv, tv, K):
    """ETH-XGaze R18 on its own normalisation (face centre, f 960, 600 mm, 224); same convention as gt."""
    W = normaliser(rv, tv, K, "face", 960, (224, 224))[0]
    f = cv2.warpPerspective(rgb, W, (224, 224)).astype(np.float32) / 255
    return np.degrees(_eth().run(None, {"image": _imnet(f)})[0][0].astype(float))


def _l2cs_dec(x):
    yl, pl = _l2cs().run(None, {_l2cs().get_inputs()[0].name: x})
    dec = lambda l: float((np.exp(l - l.max()) / np.exp(l - l.max()).sum() * np.arange(90)).sum() * 4 - 180)
    return np.array([dec(pl[0]), dec(yl[0])])


def judge_l2cs(rgb, rv, tv, K):
    """L2CS-style R18 (Gaze360) on a face box; RAW judge convention (degrees) - calibrate before comparing to gt."""
    pts = cv2.projectPoints(FACE3D, rv, tv, K, None)[0].reshape(-1, 2)
    c = pts.mean(0); s = 2.2 * np.linalg.norm(pts[9] - pts[12])
    x0, y0 = int(max(c[0] - s / 2, 0)), int(max(c[1] - s * .45, 0)); crop = rgb[y0:int(c[1] + s * .55), x0:int(c[0] + s / 2)]
    return _l2cs_dec(_imnet(cv2.resize(crop, (448, 448)).astype(np.float32) / 255))


CROP = int(round(224 / ((960 / 600) / (1400 / 680))))


def judge_eth_crop(c512):   # identical to proto/geowarp/common.judge1 (LP / GeoWarp protocol)
    o = (512 - CROP) // 2; f = cv2.resize(c512[o:o + CROP, o:o + CROP], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return np.degrees(_eth().run(None, {"image": _imnet(f)})[0][0].astype(float))


def judge_l2cs_crop(c512):  # identical to proto/geowarp/common.judge2
    return _l2cs_dec(_imnet(cv2.resize(c512[96:416, 96:416], (448, 448)).astype(np.float32) / 255))


# ---------------------------------------------------------------- realism proxies (inside the eye mask of the 256x64 patch)
def look_stats(patch, mask):
    """Laplacian variance (sharpness), grey std (contrast), 20th-pct grey (iris/dark level), 95th-pct grey (sclera level)."""
    g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32); m = mask > 0.5
    if m.sum() < 30: return [np.nan] * 4
    lap = cv2.Laplacian(g, cv2.CV_32F)
    return [float(lap[m].var()), float(g[m].std()), float(np.percentile(g[m], 20)), float(np.percentile(g[m], 95))]


LOOK_NAMES = ["sharp", "contrast", "dark20", "bright95"]

_LP = {}


def lpips_face(a_rgb, b_rgb, rv, tv, K):
    if "m" not in _LP:
        import lpips, torch
        _LP["m"] = (torch, lpips.LPIPS(net="alex", verbose=False).eval())
    torch, m = _LP["m"]; W = normaliser(rv, tv, K, "face", 500, (128, 128))[0]
    t = lambda x: torch.from_numpy(cv2.warpPerspective(x, W, (128, 128)).transpose(2, 0, 1).astype(np.float32) / 127.5 - 1)[None]
    with torch.no_grad(): return float(m(t(a_rgb), t(b_rgb)))


# ---------------------------------------------------------------- statistics
def boot_ci(x, groups=None, B=2000, seed=0, stat=np.mean):
    """95% CI of stat(x). groups=None: frames i.i.d. groups given: two-stage cluster bootstrap (people, then frames in each)."""
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(x), (B, len(x))); v = np.array([stat(x[i]) for i in idx])
    else:
        groups = np.asarray(groups); G = [np.where(groups == g)[0] for g in sorted(set(groups.tolist()))]; v = []
        for _ in range(B):
            pick = rng.integers(0, len(G), len(G))
            v.append(stat(x[np.concatenate([G[k][rng.integers(0, len(G[k]), len(G[k]))] for k in pick])]))
        v = np.array(v)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def decompose(o, gt, pid):
    """Split output readings o (n,2 deg) around the target (0,0) into: global bias, per-person bias, leakage (common within-person
    slope on the true input gaze gt), residual noise. Returns RMS of each part (deg) and share of the summed squares."""
    o, gt, pid = np.asarray(o, float), np.asarray(gt, float), np.asarray(pid)
    b = o.mean(0); P = sorted(set(pid.tolist()))
    oc, gc = o.copy(), gt.copy()
    for p in P: k = pid == p; oc[k] -= o[k].mean(0); gc[k] -= gt[k].mean(0)
    s = np.array([(oc[:, a] @ gc[:, a]) / max(gc[:, a] @ gc[:, a], 1e-9) for a in range(2)])
    leak = gc * s; pb = np.zeros_like(o)
    for p in P: k = pid == p; pb[k] = o[k].mean(0) - b
    res = o - b - pb - leak
    parts = dict(global_bias=np.full(len(o), b @ b), person_bias=(pb ** 2).sum(1), leakage=(leak ** 2).sum(1), noise=(res ** 2).sum(1))
    tot = sum(v.mean() for v in parts.values())
    out = {k: dict(rms=round(float(np.sqrt(v.mean())), 2), share=round(float(v.mean() / tot), 3)) for k, v in parts.items()}
    out["total_rms"] = round(float(np.sqrt((o ** 2).sum(1).mean())), 2); out["bias_vec"] = b.round(2).tolist()
    out["within_person_slope_pitch_yaw"] = s.round(3).tolist()
    return out


def slopes(o, x):
    """OLS slope and r of each output axis on the matching input axis (leakage: 0 = input gaze fully removed, 1 = untouched)."""
    o, x = np.asarray(o, float), np.asarray(x, float); r = {}
    for a, nm in ((0, "pitch"), (1, "yaw")):
        if x[:, a].std() < 1e-6: continue
        r[nm] = dict(slope=round(float(np.polyfit(x[:, a], o[:, a], 1)[0]), 3), r=round(float(np.corrcoef(x[:, a], o[:, a])[0, 1]), 2))
    return r


def jsonable(o):
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return jsonable(o.tolist())
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o
