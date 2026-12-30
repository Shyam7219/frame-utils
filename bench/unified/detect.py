"""EyeLock DETECTABILITY benchmark: can a trained detector tell our redirected eyes from genuine camera-look eyes?
0.5 test AUC = undetectable. Runs on Kaggle (kernel proto/kaggle_eval/kernel_detect); the Mac only runs DET_LOCAL=1 tiny checks.

REAL  = genuine eye256 patches of people looking at / near the camera.
OURS  = candidate output for an off-camera input of the SAME person, target = camera, composited exactly like the live path.
Sources (person = group):
  col   Columbia, 56 people: REAL = (0,0) + (0,+-5) gaze shots (15/person); OURS input = gaze >= 10 deg, nearest head pose.
        Patch space (FAZE 256x64); composite = canonical eye mask (mean MPII eye_mask) blend in the patch.
  eott  EOTT webcam, ~30 people: REAL = gaze < 4 deg (<= 20/person); OURS input = gaze 8..25 deg, nearest head pose.
  mpii  MPIIFaceGaze p11-p14 (never trained on): REAL = 'ref' camera-look frames; OURS input = test frames, gaze > 8 deg.
        Full frame: warp -> edit -> paste_back -> re-warp (the live pipeline, so resampling/seam cues are included).
  shyam the user: lp_truth camera frames (odd = REAL, even = GeoWarp calib) + stress-test 'ref' camera frames;
        OURS input = dots1 / stress reading frames. shyam + stress = ONE person group.
Every final patch (both classes) is JPEG q90 re-encoded once. Per person |REAL| = |OURS| (no source/person prior to cheat on).
Detector: ImageNet ResNet18 on the 2x-upsampled patch, 5-fold person-disjoint CV (folds stratified by source), fixed epochs
(no test peeking). Variant 'meet' = the same after 0.5x downscale + JPEG q60 (gallery-view meeting codec).
Controls: C0 real-vs-real split (must be ~0.5), C1 real vs identity-through-the-pipeline (pipeline's own giveaway),
          C2 col-real vs eott-real (positive control: different sources MUST be detectable -> why matching matters).
Cues: region occlusion (iris / sclera / lid-skin / seam / outside, mean fill, test time), Grad-CAM (layer3) enrichment,
      univariate seam/colour/sharpness/noise feature AUCs, temporal stats on the user's clips vs a real camera-look clip.
DET_FAST=1 (proto/score_after.py in-kernel scoring): candidates only, no C0/C2/cues/native/temporal, no shyam/stress pools; DET_C1=1 keeps C1;
DET_ROOT=<prebuilt root> skips the bundle mirror. Out-of-fold predictions saved for raw (oof_<tag>.npz) and meet (oof_<tag>_meet.npz).
CIs: bootstrap over people (1000). Output: $EYELOCK_OUT/detect.json + sheets.  Never uses judge2 (l2cs) for anything.
"""
import os, sys, json, time, glob, math, shutil, subprocess, hashlib
import faulthandler; faulthandler.enable()   # native crashes (SIGFPE) print a Python stack

KAG = os.path.exists("/kaggle/input")
if KAG:
    for _pk in ("onnxruntime-gpu", "h5py", "scikit-image", "mediapipe>=0.10.30,<1"):
        _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pk], capture_output=True, text=True); print("pip", _pk, _r.returncode, flush=True)
    _g = lambda pat: sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))
    W = "/kaggle/working"
    if os.environ.get("DET_ROOT"):   # caller (proto/score_after.py) already built a writable root with the current code: use it as is
        ROOT = os.environ["DET_ROOT"]
    else:
        IN = _g("bench/unified/scorecard.py")[0].rsplit("/bench/", 1)[0]; ROOT = f"{W}/root"; os.makedirs(ROOT, exist_ok=True)
        for top in os.listdir(IN):
            if not os.path.exists(f"{ROOT}/{top}"):
                (shutil.copytree if top in ("bench", "proto", "train") else os.symlink)(f"{IN}/{top}", f"{ROOT}/{top}")
        _code = lambda f: (_g("eyelock-eval-code/" + f) or _g(f))[0]
        shutil.copy(_code("adapters.py"), f"{ROOT}/bench/unified/adapters.py")
        os.makedirs(f"{ROOT}/proto/r13_flow", exist_ok=True); shutil.copy(_code("train_flow.py"), f"{ROOT}/proto/r13_flow/train_flow.py")
    XD = (_g("flow_seed1_best.pt") or ["/kaggle/none/x"])[0].rsplit("/", 1)[0]
    if _g("gaze_best.pt") and not os.environ.get("UNI_FLOW_GN"): os.environ["UNI_FLOW_GN"] = _g("gaze_best.pt")[0]
    COLD, EOTTD = _g("columbia_0001.npz")[0].rsplit("/", 1)[0], _g("eott_P_01.npz")[0].rsplit("/", 1)[0]
    os.environ.update(EYELOCK_ROOT=ROOT, UNI_THREADS="4", UNI_GPU="1"); os.environ.setdefault("EYELOCK_OUT", f"{W}/detect")
else:
    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    XD, COLD, EOTTD = f"{ROOT}/train/outputs/flow_acc4", f"{ROOT}/data_raw/columbia", f"{ROOT}/data_raw/eott"
sys.path.insert(0, f"{ROOT}/bench/unified")
import numpy as np, cv2
from core import *
import datasets as DS

try:   # opt-in pipeline fixes #7/#8 (bench/unified/pastefix.py)
    import pastefix as _PFX
except Exception:
    _PFX = None
if "warp_in" not in globals():   # older core.py (e.g. an eval bundle): legacy behaviour unless a pastefix flag is set
    _pb_legacy = paste_back
    def warp_in(full, W, size=(256, 64)):
        return _PFX.warp_in(full, W, size) if (_PFX is not None and _PFX.flags()["fix"]) else cv2.warpPerspective(full, W, size)
    def paste_back(img, patch, W, mask, src=None):
        return _PFX.paste(img, patch, W, mask, src) if (_PFX is not None and _PFX.active()) else _pb_legacy(img, patch, W, mask)

OUT = os.environ["EYELOCK_OUT"] if KAG else os.path.join(ROOT, "logs", "detect"); os.makedirs(OUT, exist_ok=True)
SMOKE = os.environ.get("DET_SMOKE", "0") == "1"; LOCAL = os.environ.get("DET_LOCAL", "0") == "1"
NF, EP, NB = (2, 1, 50) if SMOKE else (5, 6, 1000)
FAST = os.environ.get("DET_FAST", "0") == "1"   # in-kernel scoring: candidates only (+ C1 if DET_C1=1), no C0/C2, no cues/native/temporal, no shyam/stress pools
CANDS = os.environ.get("DET_CANDS", ";".join([
    "ident=identity", "mf5_acc1=onnx:models_ours/mf5_acc1.onnx", "mf11d_acc4m=onnx:models_ours/mf11d_acc4m.onnx",
    f"flow4gn=flow:{XD}/flow_seed1_best.pt:gn", f"flow3gn=flow:{XD}/flow_seed2_best.pt:gn", "geowarp=geowarp"])).split(";")
_CXG = lambda f: sorted(glob.glob("/kaggle/input/**/" + f, recursive=True)) if KAG else []   # columbia exact-pair runs: ident control + flow3gn + newest ckpt only
_CX3 = _CXG("flow_cx3_best.pt")   # v3 (fresh matched noise + adversarial D): ident + flow3gn + flowcxgn (v1) + flowcx3gn
_CXP = [f"flowcx3gn=flow:{q}:gn" for q in _CX3] or [f"flowcx2gn=flow:{q}:gn" for q in _CXG("flow_cx2_best.pt")] or [f"flowcxgn=flow:{q}:gn" for q in _CXG("flow_cx_best.pt")]
if _CXP and "DET_CANDS" not in os.environ:
    CANDS = (["ident=identity"] + [f"flowcxgn=flow:{q}:gn" for q in _CXG("flow_cx_best.pt")] + [f"flowcx3gn=flow:{q}:gn" for q in _CX3]) if (_CX3 and os.environ.get("DET_V3_ONLY", "1") == "1") else ["ident=identity", f"flow3gn=flow:{XD}/flow_seed2_best.pt:gn"] + [f"flowcxgn=flow:{q}:gn" for q in _CXG("flow_cx_best.pt")] + ([f"flowcx3gn=flow:{q}:gn" for q in _CX3] if _CX3 else [f"flowcx2gn=flow:{q}:gn" for q in _CXG("flow_cx2_best.pt")])
_V4 = _CXG("flow_v9*_best.pt")   # v4 candidates (dataset eyelock-eval-cx6, v6 ckpts): ident + v3 ref + all v4 best ckpts
if _V4 and "DET_CANDS" not in os.environ: CANDS = ["ident=identity"] + [f"flowcx3gn=flow:{q}:gn" for q in _CX3[:1]] + [f"{os.path.basename(q)[5:-8]}gn=flow:{q}:gn" for q in _V4]
if KAG and _CX3 and not _V4 and "DET_CANDS" not in os.environ:   # r11 full-res check: v3 patch-scale vs v3 full-res single remap (twin shares the ckpt)
    CANDS = ["ident=identity", f"flowcx3gn=flow:{_CX3[0]}:gn", f"flowcx3gn_fr=frflow:{_CX3[0]}:gn"]
LOG = open(os.path.join(OUT, "detect.log"), "a")


def say(*a):
    m = " ".join(str(x) for x in a); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()


def h8(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
def rgb(b): return cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), 1), cv2.COLOR_BGR2RGB)
def jpg(x, q=90): return rgb(cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())
S2 = np.diag([2.0, 2.0, 1.0])
def warp_e(full, We): return cv2.warpPerspective(full, We, (256, 64))


def head_py(rv, tv, K):
    _, Rf, _, _ = normaliser(rv, tv, K, "face", 500, (128, 128)); R, _ = cv2.Rodrigues(rv); return vec2py(Rf @ R[:, 2])


def match(real, pool, nmax):
    """Same person: take <= nmax REAL (hash order), pair each with the unused off-camera frame of nearest head pose."""
    real = sorted(real, key=lambda r: h8(r["id"]))[:nmax]; used = set(); R, O = [], []
    for r in real:
        c = [i for i in range(len(pool)) if i not in used]
        if not c: break
        b = min(c, key=lambda i: float(np.sum((pool[i]["hp"] - r["hp"]) ** 2))); used.add(b); R.append(r); O.append(pool[b])
    return R, O


# ---------------------------------------------------------------- pools
def pools():
    P = dict(real=[], ours_in=[], calib=[])
    lim = (lambda L, n: L[:n]) if (SMOKE or LOCAL) else (lambda L, n: L)
    # MPII first: its eye masks give the canonical patch-space mask for col / eott
    C = DS.build_cache("mpii", **(dict(pids=("p13", "p14"), per=60) if LOCAL else {})); by = {}; masks = []
    for s in C["samples"]:
        e = C["entries"].get(s["id"])
        if e is None: continue
        d = DS.load(s, e); We, mask, _, _ = DS.eye_geom(d)
        it = dict(id=s["id"], src="mpii", set="mpii", pid=s["pid"], s=s, e=e, hp=head_py(d["rv"], d["tv"], d["K"]), mask=mask)
        if s["kind"] == "ref": it["img"] = warp_e(d["full"], We); masks.append(mask); by.setdefault(s["pid"], ([], []))[0].append(it)
        elif s["kind"] == "test" and np.hypot(*e["gt"]) > 8: by.setdefault(s["pid"], ([], []))[1].append(it)
        elif s["kind"] == "calib": P["calib"].append(it)
        if LOCAL and len(masks) > 8: break
    global CMASK; CMASK = np.mean(masks, 0).astype(np.float32)
    for pid, (r, o) in lim(sorted(by.items()), 2): R, O = match(r, o, 20); P["real"] += R; P["ours_in"] += O
    # Columbia
    for f in lim(sorted(glob.glob(f"{COLD}/columbia_*.npz")), 6):
        z = np.load(f, allow_pickle=True); k = [x for x in z.files if x.endswith("_y")][0][:-2]; y = np.degrees(z[k + "_y"]); Jb = z[k + "_jpg"]; pid = "col" + k[2:]
        r, o = [], []
        for i in range(len(y)):
            g = y[i, :2]; it = dict(id=f"col/{pid}/{i}", src="col", set="col", pid=pid, hp=y[i, 2:4], jb=Jb[i])
            if np.hypot(*g) < 0.5 or (abs(g[0]) < 0.5 and abs(abs(g[1]) - 5) < 0.5): r.append(it)
            elif np.hypot(*g) >= 9.5: o.append(it)
        R, O = match(r, o, 15); P["real"] += R; P["ours_in"] += O
    # EOTT
    for f in lim(sorted(glob.glob(f"{EOTTD}/eott_*.npz")), 4):
        z = np.load(f, allow_pickle=True); k = [x for x in z.files if x.endswith("_y")][0][:-2]; y = np.degrees(z[k + "_y"]); Jb = z[k + "_jpg"]; pid = "eott" + k[2:]
        r, o = [], []
        for i in range(len(y)):
            a = np.hypot(*y[i, :2]); it = dict(id=f"eott/{pid}/{i}", src="eott", set="eott", pid=pid, hp=y[i, 2:4], jb=Jb[i])
            if a < 4: r.append(it)
            elif 8 <= a <= 25: o.append(it)
        R, O = match(r, o, 20); P["real"] += R; P["ours_in"] += O
    for it in P["real"] + P["ours_in"]:
        if "jb" in it: it["img"] = rgb(it.pop("jb")); it["mask"] = CMASK
    if LOCAL or FAST: return P
    # the user: lp_truth crops (shyam) + stress test; one person group "shyam"
    for set_name in ("shyam", "stress"):
        C = DS.build_cache(set_name); r, o = [], []; cam = [s for s in C["samples"] if s["kind"] == "ref"]; odd = {s["id"] for s in cam[1::2]}
        for s in C["samples"]:
            e = C["entries"].get(s["id"])
            if e is None: continue
            d = DS.load(s, e); We, mask, _, _ = DS.eye_geom(d)
            it = dict(id=s["id"], src="shyam", set=set_name, pid="shyam", s=s, e=e, hp=head_py(d["rv"], d["tv"], d["K"]), mask=mask)
            if s["kind"] == "ref" and (set_name == "stress" or s["id"] in odd): it["img"] = warp_e(d["full"], We); r.append(it)
            elif s["kind"] == "calib" and (set_name == "stress" or s["id"][:-2] not in odd): P["calib"].append(it)
            elif s["kind"] == "test": o.append(it)
        R, O = match(r, o, 10 ** 6); P["real"] += R; P["ours_in"] += O
    for it in P["real"] + P["ours_in"]: it["s_pid"] = it["s"]["pid"] if "s" in it else it["pid"]
    return P


# ---------------------------------------------------------------- candidate outputs
def calibrate(A, P):
    if A.space != "crop512": return
    for set_name in ("mpii", "shyam", "stress"):
        cal = []
        for it in P["calib"]:
            if it["set"] != set_name: continue
            d = DS.load(it["s"], it["e"]); c = DS.crop_of(d)
            if c is not None: cal.append((c, dict(id=it["id"], set=set_name, pid=it["s"]["pid"], lmk=it["e"]["lmk512"])))
        A.calibrate(set_name, cal)


def gen(A, it, keep=False, native=False):
    meta = dict(id=it["id"], set=it["set"], pid=it.get("s_pid", it["pid"]), gt=None, seq=None, t=0.0, lmk=None); A.reset()
    if "s" not in it:   # patch-space source
        if native: return None
        if A.space != "eye256": return None
        eo = A.edit(it["img"], dict(meta, target=np.zeros(2))); m = CMASK[..., None]
        return np.clip(it["img"] * (1 - m) + eo * m + 0.5, 0, 255).astype(np.uint8)
    d = DS.load(it["s"], it["e"]); We, mask, tgt_e, _ = DS.eye_geom(d); meta["lmk"] = it["e"]["lmk512"]
    if hasattr(A, "edit_full"): full_out = A.edit_full(d["full"], We, dict(meta, target=tgt_e), mask)   # full-res single remap
    elif A.space == "eye256":
        x_in = warp_in(d["full"], We); full_out = paste_back(d["full"], A.edit(x_in, dict(meta, target=tgt_e)), We, mask, x_in)
    else:
        crop = DS.crop_of(d)
        if crop is None: return None
        co = A.edit(crop, dict(meta, target=np.zeros(2))); full_out = co if it["set"] == "shyam" else paste_changed(d["full"], crop, co, d["Wc"])
    if native: return cv2.warpPerspective(full_out, S2 @ We, (512, 128))   # native-res (2x patch) crop straight from the frame: paste blur / full-res artifacts stay visible
    return warp_e(full_out, We)


# ---------------------------------------------------------------- regions + univariate cues
def regions(img, m):
    core, seam, out = m > 0.85, (m > 0.1) & (m <= 0.85), m <= 0.1
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1)
    if core.sum() < 30: z = np.zeros_like(core); return dict(iris=z, sclera=z, lidskin=z, seam=seam, outside=out)
    q30, q75 = np.percentile(g[core], [30, 75]); iris, scl = core & (g <= q30), core & (g >= q75)
    return dict(iris=iris, sclera=scl, lidskin=core & ~iris & ~scl, seam=seam, outside=out)


def occlude(img, R):
    o = img.copy()
    if R.sum(): o[R] = img[R].reshape(-1, 3).mean(0).astype(np.uint8)
    return o


def cue_feats(img, m):
    core = m > 0.85; ring = cv2.dilate((m > 0.1).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=2).astype(bool) & (m <= 0.1); seam = (m > 0.1) & (m <= 0.85)
    if core.sum() < 30 or ring.sum() < 30 or seam.sum() < 10: return [np.nan] * 5
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32); g = lab[..., 0]
    lap = cv2.Laplacian(g, cv2.CV_32F); hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    gr = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    dL = lab[core, 0].mean() - lab[ring, 0].mean(); dab = float(np.hypot(*(lab[core, 1:].mean(0) - lab[ring, 1:].mean(0))))
    return [float(dL), dab, float(np.log((lap[core].var() + 1) / (lap[ring].var() + 1))), float(np.log((hp[core].std() + .1) / (hp[ring].std() + .1))),
            float(np.log((gr[seam].mean() + 1) / (gr[ring].mean() + 1)))]


CUE_NAMES = ["colour_dL_core_vs_skin", "colour_dab_core_vs_skin", "sharp_core_vs_skin", "noise_core_vs_skin", "seam_gradient"]


# ---------------------------------------------------------------- statistics
def auc(y, p):
    from scipy.stats import rankdata
    y = np.asarray(y); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(y, p, pid, nb=None):
    """AUC + 95% CI from a bootstrap over PEOPLE (each person's frames move together)."""
    y, p, pid = map(np.asarray, (y, p, pid)); keep = ~np.isnan(p); y, p, pid = y[keep], p[keep], pid[keep]
    U = np.unique(pid); ix = {u: np.where(pid == u)[0] for u in U}; rs = np.random.RandomState(0); B = []
    for _ in range(nb or NB):
        I = np.concatenate([ix[u] for u in rs.choice(U, len(U))]); a = auc(y[I], p[I])
        if not np.isnan(a): B.append(a)
    return dict(auc=round(auc(y, p), 3), lo=round(float(np.percentile(B, 2.5)), 3) if B else None, hi=round(float(np.percentile(B, 97.5)), 3) if B else None, n=int(len(y)), people=int(len(U)))


# ---------------------------------------------------------------- detector
def folds_of(pid, src):
    f = {}; k = 0
    for s_ in sorted(set(src)):
        for u in sorted({p for p, q in zip(pid, src) if q == s_}, key=h8): f[u] = k % NF; k += 1
    return np.array([f[p] for p in pid])


def meet_n(x): return cv2.resize(jpg(cv2.resize(x, (128, 32), interpolation=cv2.INTER_AREA), 60), (512, 128), interpolation=cv2.INTER_CUBIC)   # native-res meet: same 128x32 / q60 bottleneck


def meet(x): return cv2.resize(jpg(cv2.resize(x, (128, 32), interpolation=cv2.INTER_AREA), 60), (256, 64), interpolation=cv2.INTER_CUBIC)


def detector_cv(X, y, pid, src, M, tag, cues=True, EP=EP):
    import torch, torchvision, torch.nn as nn, torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
    mu = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); sd = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
    prep = lambda xb: (F.interpolate(torch.from_numpy(xb).to(dev).permute(0, 3, 1, 2).float() / 255, size=(128, 512), mode="bilinear", align_corners=False) - mu) / sd
    fo = folds_of(pid, src); P = np.full(len(y), np.nan); RN = ["iris", "sclera", "lidskin", "seam", "outside"]
    PO = {r: np.full(len(y), np.nan) for r in RN}; enr = {r: [] for r in RN}; cam_sum = np.zeros((64, 256)); cam_n = 0; t0 = time.time()
    for k in range(NF):
        tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
        if len(te) == 0 or len(set(y[tr])) < 2: continue
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = nn.Linear(512, 1); net = net.to(dev)
        bs = 96; steps = EP * math.ceil(len(tr) / bs); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps); scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
        rs = np.random.RandomState(k); net.train()
        for ep in range(EP):
            perm = rs.permutation(tr)
            for b in range(0, len(tr) - bs // 2, bs):
                I = perm[b:b + bs]
                xb = prep(X[I]); yb = torch.from_numpy(y[I].astype(np.float32)).to(dev)
                if rs.rand() < 0.5: xb = xb.flip(3)                      # augmentation identical for both classes
                dx, dy = rs.randint(-8, 9), rs.randint(-4, 5); xb = torch.roll(xb, (dy, dx), (2, 3))
                xb = xb * float(1 + rs.uniform(-.1, .1)) + float(rs.uniform(-.1, .1))
                with torch.autocast(dev, enabled=dev == "cuda"):
                    loss = F.binary_cross_entropy_with_logits(net(xb)[:, 0], yb)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        net.eval()

        def pred(Xs):
            o = []
            with torch.no_grad():
                for b in range(0, len(Xs), 256): o.append(torch.sigmoid(net(prep(Xs[b:b + 256]))[:, 0].float()).cpu().numpy())
            return np.concatenate(o)
        P[te] = pred(X[te])
        if cues:
            Rg = [regions(X[i], M[i]) for i in te]
            for r in RN: PO[r][te] = pred(np.stack([occlude(X[i], g[r]) for i, g in zip(te, Rg)]))
            acts = {}; h1 = net.layer3.register_forward_hook(lambda m_, i_, o_: acts.__setitem__("a", o_))
            pos = [j for j, i in enumerate(te) if y[i] == 1]
            for b in range(0, len(pos), 64):
                J = pos[b:b + 64]; xb = prep(X[te[J]]); out = net(xb)[:, 0]; a = acts["a"]
                g_ = torch.autograd.grad(out.sum(), a)[0]; cam = F.relu((g_.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
                cam = F.interpolate(cam, size=(64, 256), mode="bilinear", align_corners=False)[:, 0].detach().cpu().numpy()
                for c, j in zip(cam, J):
                    if c.sum() <= 0: continue
                    c = c / c.sum(); cam_sum += c; cam_n += 1; g = Rg[j]
                    for r in RN:
                        if g[r].sum(): enr[r].append(float(c[g[r]].sum() / (g[r].sum() / g[r].size)))
            h1.remove()
        del net; torch.cuda.empty_cache()
    res = dict(all=boot(y, P, pid)); res["per_src"] = {s_: boot(y[src == s_], P[src == s_], pid[src == s_]) for s_ in sorted(set(src))}
    if cues:
        res["occlusion_auc"] = {r: round(auc(y[~np.isnan(PO[r])], PO[r][~np.isnan(PO[r])]), 3) for r in RN}
        res["gradcam_enrichment"] = {r: round(float(np.mean(v)), 2) if v else None for r, v in enr.items()}
        if cam_n: np.save(os.path.join(OUT, f"cam_{tag}.npy"), cam_sum / cam_n)
    ps = ", ".join("%s: %s" % (k, v["auc"]) for k, v in res["per_src"].items()); say(f"  [{tag}] AUC {res['all']}  per_src {ps}  ({time.time() - t0:.0f}s)")
    return res, P


def run_detect(X, y, pid, src, M, tag, cues=True):
    X, y, pid, src = np.stack(X), np.asarray(y), np.asarray(pid), np.asarray(src)
    r, P = detector_cv(X, y, pid, src, M, tag, cues)
    rm, Pm = detector_cv(np.stack([meet(x) for x in X]), y, pid, src, M, tag + "_meet", cues=False, EP=max(1, EP * 2 // 3)); r["meet"] = rm["all"]
    np.savez_compressed(os.path.join(OUT, f"oof_{tag}_meet.npz"), p=Pm, y=y, pid=pid, src=src)
    if cues:
        Fm = np.array([cue_feats(x, m) for x, m in zip(X, M)])
        r["cue_auc_ci"] = {n: boot(y, Fm[:, j], pid, 300) for j, n in enumerate(CUE_NAMES)}
    np.savez_compressed(os.path.join(OUT, f"oof_{tag}.npz"), p=P, y=y, pid=pid, src=src)
    return r


def sheet(Xr, Xo, tag):
    n = min(8, len(Xr), len(Xo)); idx = np.linspace(0, len(Xo) - 1, n).astype(int)
    rows = [np.concatenate([Xr[i], Xo[i]], 1) for i in idx]
    cv2.imwrite(os.path.join(OUT, f"sheet_{tag}.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------- temporal (the user's clips; real reference = camera-look clip)
MP_L, MP_R = [33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]


def ear(p):
    if p is None: return np.nan
    e = lambda I: (np.linalg.norm(p[I[1]] - p[I[5]]) + np.linalg.norm(p[I[2]] - p[I[4]])) / (2 * np.linalg.norm(p[I[0]] - p[I[3]]))
    return float((e(MP_L) + e(MP_R)) / 2)


def clips():
    C = DS.build_cache("stress"); S = {}
    for s in C["samples"]:
        if s["kind"] == "test" and C["entries"].get(s["id"]) is not None: S.setdefault(("stress", s["seq"]), []).append((s, C["entries"][s["id"]]))
    V = DS.build_cache("video")
    S[("video", "reading")] = [(s, V["entries"][s["id"]]) for s in V["samples"] if V["entries"].get(s["id"]) is not None]
    seg = json.load(open(os.path.join(ROOT, "logs", "stress_test", "segments.json")))["seg"]["camera"]; K = DS.Kf(1280, 720, 640 / math.tan(math.radians(40))); L = []
    for f in range(seg[0] + 10, min(seg[1], seg[0] + 10 + (12 if SMOKE else 45))):
        full = np.ascontiguousarray(DS._stress_frames()[f][:, :, ::-1]); p = DS.lmk(full)
        if p is None: continue
        rv, tv = DS.pnp(p, K); Wc = W_crop512(rv, tv, K); crop = cv2.warpPerspective(full, Wc, (512, 512))
        L.append((dict(id=f"stress/{f}", pid="shyam_stress", kind="test", src=("stress", f), seq="camera_real", t=f / 22.238), dict(pose=(rv, tv), lmk512=DS.lmk(crop), gt=None)))
    S[("stress", "camera_real")] = L
    if SMOKE: S = {k: v[:12] for k, v in S.items()}
    return S


def temporal(A, S):
    R = {}
    for (set_name, seq), L in S.items():
        A.reset(); G, Gi, E, Ei, Fo, Fi = [], [], [], [], [], []; prev = None
        for s, e in L:
            d = DS.load(s, e); We, mask, tgt_e, _ = DS.eye_geom(d); crop = DS.crop_of(d)
            meta = dict(id=s["id"], set=set_name, pid=s["pid"], gt=None, seq=seq, t=s.get("t", 0.), lmk=e.get("lmk512"))
            if A.space == "eye256":
                x_in = warp_in(d["full"], We); full_out = paste_back(d["full"], A.edit(x_in, dict(meta, target=tgt_e)), We, mask, x_in); co = cv2.warpPerspective(full_out, d["Wc"], (512, 512))
            else: co = A.edit(crop, dict(meta, target=np.zeros(2)))
            G.append(judge_eth_crop(co)); Gi.append(judge_eth_crop(crop)); E.append(ear(DS.lmk(co))); Ei.append(ear(e.get("lmk512")))
            ci, cc = crop[150:300, 100:412].astype(np.float32), co[150:300, 100:412].astype(np.float32)
            if prev is not None: Fi.append(np.abs(ci - prev[0]).mean()); Fo.append(np.abs(cc - prev[1]).mean())
            prev = (ci, cc)
        G, Gi, E, Ei = np.array(G, float), np.array(Gi, float), np.array(E), np.array(Ei)
        dg = lambda g: np.array([ang(g[i], g[i - 1]) for i in range(1, len(g))])
        blinks = lambda x: int(np.sum(np.diff((x < 0.7 * np.nanmedian(x)).astype(int)) == 1)) if np.isfinite(x).sum() > 3 else -1
        ok = np.isfinite(E) & np.isfinite(Ei)
        R[f"{set_name}/{seq}"] = dict(n=len(L), jit_med_out=round(float(np.median(dg(G))), 2), jit_med_in=round(float(np.median(dg(Gi))), 2),
            jit_p95_out=round(float(np.percentile(dg(G), 95)), 2), jit_p95_in=round(float(np.percentile(dg(Gi), 95)), 2),
            flicker_ratio=round(float(np.mean(Fo) / max(np.mean(Fi), 1e-6)), 2), flicker_out=round(float(np.mean(Fo)), 2),
            ear_ratio=round(float(np.nanmedian(E) / np.nanmedian(Ei)), 3), ear_corr=round(float(np.corrcoef(E[ok], Ei[ok])[0, 1]), 2) if ok.sum() > 3 else None,
            blinks_out=blinks(E), blinks_in=blinks(Ei), aim_out_deg=round(float(np.median(np.hypot(*G.T))), 1))
        say("    temporal", A.name, f"{set_name}/{seq}:", R[f"{set_name}/{seq}"])
    return R


# ---------------------------------------------------------------- main
def main():
    import adapters as AD
    t0 = time.time(); P = pools(); real, oin = P["real"], P["ours_in"]
    say(f"pools: real {len(real)}, ours_in {len(oin)}, calib {len(P['calib'])}; per src " +
        str({s_: (sum(r['src'] == s_ for r in real), sum(o['src'] == s_ for o in oin)) for s_ in ('col', 'eott', 'mpii', 'shyam')}) + f" ({time.time() - t0:.0f}s)")
    # data-scientist checks: per person |REAL| == |OURS|; no id appears in both classes
    from collections import Counter
    cr, co = Counter(r["pid"] for r in real), Counter(o["pid"] for o in oin); assert cr == co, "per-person class counts differ"
    assert not ({r["id"] for r in real} & {o["id"] for o in oin}), "a frame is in both classes"
    Xr = [jpg(r["img"]) for r in real]; Mr = [r["mask"] for r in real]; res = dict(meta=dict(smoke=SMOKE, fast=FAST, folds=NF, epochs=EP, boot=NB))
    if LOCAL:
        sheet(Xr[::max(1, len(Xr) // 8)], [jpg(o["img"]) for o in oin][::max(1, len(oin) // 8)], "local_inputs"); say("local ok"); return
    # controls
    rs = np.random.RandomState(1); half = {}
    for r in real: half.setdefault(r["pid"], []).append(r)
    A_, B_ = [], []
    for pid, L in half.items():
        L = sorted(L, key=lambda r: h8("c" + r["id"])); A_ += L[0::2][:len(L) // 2]; B_ += L[1::2][:len(L) // 2]
    J = lambda L: [jpg(r["img"]) for r in L]
    if not FAST: res["C0_real_vs_real"] = run_detect(J(A_) + J(B_), [0] * len(A_) + [1] * len(B_), [r["pid"] for r in A_ + B_], [r["src"] for r in A_ + B_], [r["mask"] for r in A_ + B_], "C0")
    idA = AD.make("ident=identity"); B1 = [jpg(gen(idA, r)) for r in B_] if (not FAST or os.environ.get("DET_C1", "0") == "1") else []
    if not FAST or os.environ.get("DET_C1", "0") == "1": res["C1_real_vs_identity_pipeline"] = run_detect(J(A_) + B1, [0] * len(A_) + [1] * len(B_), [r["pid"] for r in A_ + B_], [r["src"] for r in A_ + B_], [r["mask"] for r in A_ + B_], "C1")
    cc = [r for r in real if r["src"] == "col"]; ee = [r for r in real if r["src"] == "eott"]; n = min(len(cc), len(ee)); cc, ee = cc[:n], ee[:n]
    if not FAST: res["C2_col_real_vs_eott_real"] = run_detect(J(cc) + J(ee), [0] * n + [1] * n, [r["pid"] for r in cc + ee], ["mixed"] * (2 * n), [r["mask"] for r in cc + ee], "C2", cues=False)
    json.dump(res, open(os.path.join(OUT, "detect.json"), "w"), indent=1, default=str)
    S = {} if FAST else clips()
    if not FAST: res["temporal_real_reference"] = temporal(idA, {k: v for k, v in S.items() if k[1] == "camera_real"})
    for spec in CANDS:
        name = spec.split("=", 1)[0]; t1 = time.time()
        try:
            A = AD.make(spec); calibrate(A, P); Xo, keep = [], []
            for i, o in enumerate(oin):
                out = gen(A, o)
                if out is not None: Xo.append(jpg(out)); keep.append(i)
            ks = set(keep); pids_kept = {oin[i]["pid"] for i in keep}
            # keep the per-person balance: drop REAL rows whose paired OURS row is missing (GeoWarp has no patch-space sources)
            R_ = [r for j, r in enumerate(real) if j in ks]; Xr_ = [x for j, x in enumerate(Xr) if j in ks]
            sheet(Xr_, Xo, name)
            r = run_detect(Xr_ + Xo, [0] * len(R_) + [1] * len(Xo), [x["pid"] for x in R_] + [oin[i]["pid"] for i in keep],
                           [x["src"] for x in R_] + [oin[i]["src"] for i in keep], [x["mask"] for x in R_] + [oin[i]["mask"] for i in keep], name, cues=not FAST)
            if A.space == "crop512":   # video clip: calibrate on the shyam camera frames, like the scorecard
                A.calibrate("video", [(DS.crop_of(DS.load(it["s"], it["e"])), dict(id=it["id"], set="video", pid="shyam", lmk=it["e"]["lmk512"])) for it in P["calib"] if it["set"] == "shyam"])
            if not FAST and os.environ.get("DET_NATIVE", "1") == "1" and any("s" in x for x in oin):   # C: native-res detector on frame-sourced items (mpii/shyam/stress), no cues
                try:
                    ids = [i for i in keep if "s" in oin[i]]; Xn, Rn = [], []
                    for i in ids:
                        o_ = gen(A, oin[i], native=True)
                        if o_ is None: continue
                        d_ = DS.load(real[i]["s"], real[i]["e"]); We_ = DS.eye_geom(d_)[0]; Xn.append((cv2.warpPerspective(d_["full"], S2 @ We_, (512, 128)), o_, i))
                    if len(Xn) >= 20:
                        Xa = [jpg(a) for a, _, _ in Xn]; Xb = [jpg(b) for _, b, _ in Xn]; ii = [i for _, _, i in Xn]
                        Xnat = np.stack(Xa + Xb); yn = np.array([0] * len(Xn) + [1] * len(Xn)); pn = np.array([real[i]["pid"] for i in ii] + [oin[i]["pid"] for i in ii]); sn = np.array([real[i]["src"] for i in ii] + [oin[i]["src"] for i in ii])
                        Mn = [real[i]["mask"] for i in ii] + [oin[i]["mask"] for i in ii]
                        rn = detector_cv(Xnat, yn, pn, sn, Mn, name + "_native", cues=False)[0]
                        rn["meet"] = detector_cv(np.stack([meet_n(x) for x in Xnat]), yn, pn, sn, Mn, name + "_native_meet", cues=False, EP=max(1, EP * 2 // 3))[0]["all"]
                        r["native"] = rn
                except Exception as ex:
                    import traceback; say(f"!! native {name}: {ex}\n{traceback.format_exc()[-800:]}"); r["native"] = dict(error=str(ex))
            r["temporal"] = temporal(A, S) if S else None; r["sec"] = round(time.time() - t1); res[name] = r
        except Exception as ex:
            import traceback; say(f"!! {name} failed: {ex}\n{traceback.format_exc()[-1500:]}"); res[name] = dict(error=str(ex))
        json.dump(res, open(os.path.join(OUT, "detect.json"), "w"), indent=1, default=str)
    say(f"done in {time.time() - t0:.0f}s -> {OUT}/detect.json")


if __name__ == "__main__":
    main()
