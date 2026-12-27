"""EyeLock two-eye redirection model: fine-tune public ST-ED (128x128 face) into a 256x64 TWO-EYE model.

Runs on Kaggle (2x T4). Downloads everything itself:
  - MPIIFaceGaze (CC BY-NC-SA, MPI) + FAZE supplementary labels (ETH)  -> FAZE-normalised 256x64 two-eye patches
  - ST-ED code + pretrained weights (GPL / NVIDIA NC parts)             -> weights load unchanged (bottleneck 2x2 -> 1x4)
Personal / non-commercial research use.

ROUND 13 VARIANT "GAZE-BLIND CORE" (proto/r13_gazeblind; copy of train/kaggle_twoeye/inner_twoeye.py, original untouched).
The ST-ED encoder's own gaze/head estimate (pa[-1], pa[-2]) is NOT used any more. The image losses collapsed it in every round.
  GB_MODE=est (default): a SEPARATE estimator net (EstNet, ResNet18/MobileNetV3 on the 256x64 patch -> gaze+head) is trained
              first with label loss only and then FROZEN. It supplies the rotation angles: e = R(target) R(est)^-1 e.
              Image losses can never reach it. Optional personal bias (est_bias input at inference) removes per-user offset.
  GB_MODE=abs: absolute target. The gaze slot is decoded as R(target) e (no inverse rotation, no current-gaze estimate at
              inference). The embedding is made gaze-free by an adversary behind a gradient-reversal layer (ADV_W).
              Head still uses the frozen estimator in training (relative); at inference head rotation = identity.
  ADV_W>0 also works with GB_MODE=est (adversary on the estimator-canonicalised embedding = leakage clean-up).
  ROT_SRC=est|label|mix:<p>: which angles rotate the input in TRAINING (label = FAZE-style teacher forcing).
Local CPU smoke test: GB_LOCAL=1 GB_T=<dir> GB_W=<dir> (no pip, no downloads if the files exist, runs on CPU).
"""
import os, sys, math, time, json, random, subprocess, zipfile
SEED = int(os.environ.get("SEED", "0")); RUN = os.environ.get("RUN", f"seed{SEED}")
HOURS = float(os.environ.get("HOURS", "5.0")); CHUNK_MIN = float(os.environ.get("CHUNK_MIN", "40")); ME_P = float(os.environ.get("ME_P", "0.3"))
W = os.environ.get("GB_W", "/kaggle/working"); T = os.environ.get("GB_T", "/kaggle/temp"); os.makedirs(T, exist_ok=True); os.makedirs(W, exist_ok=True); STATE = f"{T}/state.pt"
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)

if os.environ.get("GB_LOCAL", "0") != "1": sh("pip -q install lpips gdown h5py")
if not os.path.isdir(f"{T}/STED-gaze"): sh(f"git clone -q --depth 1 https://github.com/zhengyuf/STED-gaze.git {T}/STED-gaze")
if not os.path.exists(f"{T}/sted.pt"): sh(f"gdown -q 1PGb1GKy31WE692rvk_iBYQdeO_OK9BRi -O {T}/sted.pt")
if not os.path.exists(f"{T}/MPIIFaceGaze.zip"): sh(f"wget -q --tries=8 --waitretry=30 --retry-on-http-error=429,500,502,503,504 -O {T}/MPIIFaceGaze.zip http://datasets.d2.mpi-inf.mpg.de/MPIIGaze/MPIIFaceGaze.zip")
if not os.path.exists(f"{T}/sup.h5"): sh(f"wget -q --tries=8 --waitretry=30 --retry-on-http-error=429,500,502,503,504 -O {T}/sup.h5 https://files.ait.ethz.ch/projects/faze/preprocessing/MPIIFaceGaze_supplementary.h5")
if not os.path.exists(f"{T}/sfm.npy"): sh(f"wget -q --tries=8 --waitretry=30 --retry-on-http-error=429,500,502,503,504 -O {T}/sfm.npy https://raw.githubusercontent.com/swook/faze_preprocess/master/sfm_face_coordinates.npy")
if not os.path.isdir(f"{T}/MPIIFaceGaze"): zipfile.ZipFile(f"{T}/MPIIFaceGaze.zip").extractall(T)

import numpy as np, cv2, h5py, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); CUDA = DEV.type == "cuda"   # CPU only for the local smoke test
def amp(): return torch.autocast("cuda", dtype=torch.float16) if CUDA else torch.autocast("cpu", enabled=False)

# ---------------------------------------------------------------- 1. FAZE two-eye patches (focal 1300, distance 600, 256x64)
FACE3D = np.load(f"{T}/sfm.npy")
def pitchyaw(v):
    v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])], np.float32)
def one(a):
    fname, cam, dist, hp, tgt = a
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
DATA = {}
if not os.path.exists(f"{T}/patches.npz"):
    sup = h5py.File(f"{T}/sup.h5", "r")
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        for pid in sorted(sup.keys()):
            g = sup[pid]; jobs = [(g["file_name"][i].decode(), g["camera_parameters"][i], g["distortion_parameters"][i], g["head_pose"][i], g["3d_gaze_target"][i]) for i in range(g["file_name"].shape[0])]
            r = [x for x in ex.map(one, jobs, chunksize=64) if x is not None]
            DATA[pid] = (np.stack([x[0] for x in r]), np.stack([np.concatenate([x[1], x[2]]) for x in r]))
            print(pid, len(r), flush=True)
    np.savez(f"{T}/patches.npz", **{f"{k}_x": v[0] for k, v in DATA.items()}, **{f"{k}_y": v[1] for k, v in DATA.items()})
else:
    z = np.load(f"{T}/patches.npz"); DATA = {k[:-2]: (z[k], z[k[:-2] + "_y"]) for k in z.files if k.endswith("_x")}
import glob as _g
ME = []
for f in _g.glob("/kaggle/input/**/mydots.npz", recursive=True):   # private personal recordings (if attached)
    z = np.load(f, allow_pickle=True)
    for k in z.files:
        if k.endswith("_y"):
            g = k[:-2]; X = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for b in z[g + "_jpg"]])
            DATA[g] = (X, z[k]); ME.append(g); print("personal", g, len(X), flush=True)
TP = []   # LivePortrait teacher pairs (private): (reading frame, camera-look edit of the SAME frame, labels from screen geometry)
for f in _g.glob("/kaggle/input/**/lp_pairs.npz", recursive=True):
    z = np.load(f, allow_pickle=True)
    for k in z.files:
        if k.endswith("_ty"):
            g = k[:-3]; dj = lambda B: np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for b in B])
            TP.append((dj(z[g + "_jpg"]), dj(z[g + "_tjpg"]), z[g + "_y"].astype(np.float32), z[g + "_ty"].astype(np.float32))); print("teacher pairs", g, len(TP[-1][2]), flush=True)
TP_P = float(os.environ.get("TP_P", "0"))   # share of training pairs drawn from TP (0 = off: older rounds unchanged)
USE_TG = os.environ.get("USE_TG", "1") == "1"
for f in (sorted(_g.glob("/kaggle/input/**/tabletgaze_*.npz", recursive=True)) if USE_TG else []):   # TabletGaze (Rice): 51 more people
    z = np.load(f, allow_pickle=True)
    for k in z.files:
        if k.endswith("_y"):
            g = k[:-2]; X = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for b in z[g + "_jpg"]])
            TGM = int(os.environ.get("TG_MAX", "100000")); idx = np.linspace(0, len(X) - 1, min(TGM, len(X))).astype(int)
            DATA[g] = (X[idx], z[k][idx]); print("tabletgaze", g, len(idx), flush=True)
class Jpg:   # lazy image list (big datasets stay compressed in RAM)
    def __init__(s, b): s.b = b
    def __len__(s): return len(s.b)
    def __getitem__(s, i): return np.ascontiguousarray(cv2.imdecode(np.frombuffer(s.b[i], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])
for f in ((sorted(_g.glob("/kaggle/input/**/columbia_*.npz", recursive=True)) if os.environ.get("USE_CG", "1") == "1" else [])
          + (sorted(_g.glob("/kaggle/input/**/eott_*.npz", recursive=True)) if os.environ.get("USE_ET", "1") == "1" else [])
          + (sorted(_g.glob("/kaggle/input/**/gi4e_*.npz", recursive=True)) if os.environ.get("USE_GI", "1") == "1" else [])   # + GI4E (gi*, estimator+grid labels)
          + (sorted(_g.glob("/kaggle/input/**/sj_*.npz", recursive=True)) if os.environ.get("USE_SJ", "1") == "1" else [])
          + (sorted(_g.glob("/kaggle/input/**/sx_*.npz", recursive=True)) if os.environ.get("USE_SX", "0") == "1" else [])):   # SaccadeJS appearance-only reserve (estimator labels, no label loss)   # + SaccadeJS (sj*, fitted screen geometry); Columbia cg*, EOTT et*
    z = np.load(f, allow_pickle=True)
    for k in z.files:
        if k.endswith("_y"):
            g = k[:-2]
            if g.startswith("sh"): continue   # SaccadeJS held-out people: never trained on (unseen-people test set)
            if g.startswith(("sj", "sx")): DATA[g] = (Jpg(z[g + "_jpg"]), z[k].astype(np.float32)); continue   # 1,700 people: keep jpg bytes, decode per batch
            DATA[g] = (np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for b in z[g + "_jpg"]]), z[k].astype(np.float32))
for _k in [k for k, v in DATA.items() if len(v[1]) == 0]: del DATA[_k]; print("skip empty person", _k, flush=True)   # finalize kept 2 people with 0 frames -> randint(0) crash
if any(k.startswith("cg") for k in DATA): print("columbia people", sum(k.startswith("cg") for k in DATA), flush=True)
if any(k.startswith("sx") for k in DATA): print("saccadejs appearance-only people", sum(k.startswith("sx") for k in DATA), flush=True)
if any(k.startswith("sj") for k in DATA): print("saccadejs people", sum(k.startswith("sj") for k in DATA), "frames", sum(len(v[0]) for k, v in DATA.items() if k.startswith("sj")), flush=True)
if any(k.startswith("gi") for k in DATA): print("gi4e people", sum(k.startswith("gi") for k in DATA), "frames", sum(len(v[0]) for k, v in DATA.items() if k.startswith("gi")), flush=True)
if any(k.startswith("et") for k in DATA): print("eott people", sum(k.startswith("et") for k in DATA), "frames", sum(len(v[0]) for k, v in DATA.items() if k.startswith("et")), flush=True)
_GZ = _g.glob("/kaggle/input/**/gaze_best.pt", recursive=True)   # on-the-fly TabletGaze label cleaning (same as train/clean_tabletgaze.py)
if _GZ and any(k.startswith("tg") for k in DATA):
    import torchvision
    _dev = "cuda" if torch.cuda.is_available() else "cpu"; gm = torchvision.models.resnet18(); gm.fc = nn.Linear(512, 2)
    gm.load_state_dict(torch.load(_GZ[0], map_location="cpu")); gm = gm.to(_dev).eval()
    _mu = torch.tensor([.485, .456, .406], device=_dev).view(1, 3, 1, 1); _sd = torch.tensor([.229, .224, .225], device=_dev).view(1, 3, 1, 1)
    _vec = lambda q: np.stack([np.cos(q[:, 0]) * np.sin(q[:, 1]), np.sin(q[:, 0]), np.cos(q[:, 0]) * np.cos(q[:, 1])], 1)
    for g in [k for k in DATA if k.startswith("tg")]:
        X, Y = DATA[g]; Y = Y.astype(np.float32); P = []
        with torch.no_grad():
            for i in range(0, len(X), 512): P.append(gm((torch.from_numpy(X[i:i + 512]).to(_dev).permute(0, 3, 1, 2).float() / 255 - _mu) / _sd).float().cpu().numpy())
        P = np.concatenate(P); bias = np.median(P - Y[:, :2], 0); Yc = Y.copy(); Yc[:, :2] += bias
        keep = np.degrees(np.arccos(np.clip((_vec(P) * _vec(Yc[:, :2])).sum(1), -1, 1))) < 6.0
        DATA[g] = (X[keep], Yc[keep]); print(f"cleaned {g}: kept {keep.sum()}/{len(keep)} bias {np.degrees(bias).round(1)}", flush=True)
    del gm
    if _dev == "cuda": torch.cuda.empty_cache()
LAB = ["p13", "p14"]   # the lab test people: never trained on
VAL = os.environ.get("VAL_SET", "p13,p14").split(","); TRAIN = [p for p in DATA if p not in VAL and p not in ME and p not in LAB]   # round 11: VAL_SET=p11,p12 = pick checkpoints on people the lab test does not use   # pick the best checkpoint on clean MPII labels only
MPII_P = float(os.environ.get("MPII_P", "0.5")); MP = [p for p in TRAIN if not p.startswith(("tg", "cg", "et", "gi", "sj", "sx"))]; OTH = [p for p in TRAIN if p.startswith(("tg", "cg", "et", "gi", "sj", "sx"))]
OTH_GI = [p for p in OTH if p.startswith("gi")]; OTH_SJ = [p for p in OTH if p.startswith("sj")]; OTH_SX = [p for p in OTH if p.startswith("sx")]; OTH_NG = [p for p in OTH if not p.startswith(("gi", "sj", "sx"))]
LOOKS = tuple(os.environ.get("LOOKS_ONLY", "sx").split(","))   # round 8 "sj,sx,gi": faces used for looks only, their (estimated, biased) gaze labels ignored
SX_P = float(os.environ.get("SX_P", "0.15")); BW = None   # share of non-MPII draws from the reserve; BW = per-sample label-loss weight of the last batch
GI_P = float(os.environ.get("GI_P", "0.25")); SJ_P = float(os.environ.get("SJ_P", "0.6"))   # shares of the non-MPII draws
print("TRAIN people:", len(TRAIN), f"(MPII {len(MP)} at p={MPII_P}, other {len(OTH)})", "VAL:", VAL, flush=True)

def prep(x):  # ST-ED preprocessing: equalise luma, RGB in [-1, 1]
    y = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
    return (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)

CAM_P = float(os.environ.get("CAM_P", "0"))   # share of pairs whose target b looks (almost) at the camera = the eye-contact job
NEAR = {}
def near_cam(p):
    if p not in NEAR: Y = DATA[p][1]; NEAR[p] = np.where(np.degrees(np.hypot(Y[:, 0], Y[:, 1])) < 5)[0]
    return NEAR[p]
DEG_P = float(os.environ.get("DEG_P", "0"))   # bad-webcam robustness: same degradation on both images of a pair (output keeps the input's quality)
def degrade(a, b):
    k = random.randrange(4)
    if k == 0:   # soft focus / motion-free blur
        sg = random.uniform(.6, 1.6); f = lambda x: cv2.GaussianBlur(x, (0, 0), sg)
    elif k == 1:   # sensor noise (independent per image, same strength)
        sd = random.uniform(3, 10); f = lambda x: np.clip(x + np.random.normal(0, sd, x.shape), 0, 255).astype(np.uint8)
    elif k == 2:   # heavy compression (video call codecs)
        q = random.randint(20, 55); f = lambda x: cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)
    else:   # dim room: darker + noisier
        g, sd = random.uniform(.45, .75), random.uniform(2, 6); f = lambda x: np.clip(x * g + np.random.normal(0, sd, x.shape), 0, 255).astype(np.uint8)
    return f(a), f(b)
def batch(pids, n):
    A, B, LA, LB, WT = [], [], [], [], []
    for _ in range(n):
        if TP and pids is TRAIN and random.random() < TP_P:   # teacher pair: input = real reading frame, target = LP camera-look edit
            q = random.choice(TP); i = np.random.randint(len(q[2])); a, b = q[0][i], q[1][i]
            if random.random() < .5:
                gain = np.random.uniform(.8, 1.2, 3); a = np.clip(a * gain, 0, 255).astype(np.uint8); b = np.clip(b * gain, 0, 255).astype(np.uint8)
            if DEG_P and random.random() < DEG_P: a, b = degrade(a, b)
            A.append(prep(a)); B.append(prep(b)); LA.append(q[2][i]); LB.append(q[3][i]); WT.append(1.); continue
        if ME and pids is TRAIN and random.random() < ME_P: p = random.choice(ME)
        elif pids is TRAIN and OTH:   # MPII (clean labels) gets a fixed share; GI4E (11 photos/person) capped at GI_P of the rest
            if random.random() < MPII_P: p = random.choice(MP)
            else:
                u = random.random()
                if OTH_SX and random.random() < SX_P: p = random.choice(OTH_SX)
                elif OTH_SJ and (u < SJ_P or not (OTH_NG or OTH_GI)): p = random.choice(OTH_SJ)
                elif OTH_GI and (u < SJ_P * bool(OTH_SJ) + GI_P or not OTH_NG): p = random.choice(OTH_GI)
                else: p = random.choice(OTH_NG)
        else: p = random.choice(pids)
        X, Y = DATA[p]; i, j = np.random.randint(len(X), size=2)
        if p.startswith("tg"): j = int(np.clip(i + np.random.randint(-50, 51), 0, len(X) - 1))   # same video: same light + posture
        if CAM_P and random.random() < CAM_P and len(near_cam(p)): j = int(np.random.choice(near_cam(p)))
        a, b = X[i], X[j]
        if random.random() < .5:  # colour / brightness jitter applied identically to the pair
            gain = np.random.uniform(.8, 1.2, 3); a = np.clip(a * gain, 0, 255).astype(np.uint8); b = np.clip(b * gain, 0, 255).astype(np.uint8)
        if DEG_P and random.random() < DEG_P: a, b = degrade(a, b)
        A.append(prep(a)); B.append(prep(b)); LA.append(Y[i]); LB.append(Y[j]); WT.append(0. if p.startswith(LOOKS) else 1.)
    t = lambda v: torch.from_numpy(np.stack(v)).to(DEV, non_blocking=True)
    global BW; BW = torch.tensor(WT, device=DEV).view(-1, 1)
    return t(A), t(B), t(LA), t(LB)

# ---------------------------------------------------------------- 2. model: public ST-ED, two-eye bottleneck
sys.path.insert(0, f"{T}/STED-gaze")
from core import DefaultConfig
cfg = DefaultConfig(); cfg.import_dict(dict(densenet_blocks=5, growth_rate=32, size_0d_unit=1024, num_1d_units=4, size_1d_unit=16, num_2d_units=4, size_2d_unit=16), strict=False)
from models.encoder import Encoder
from models.decoder import Decoder
import lpips
CONF = [(0, 1024)] + [(1, 16)] * 4 + [(2, 16)] * 4
enc = Encoder(sum(d for d, _ in CONF), sum((d + 1) * k for d, k in CONF), CONF)
dec = Decoder(sum((d + 1) * k for d, k in CONF)); dec.bottleneck_shape = (1, 4)   # 64x256 input -> 1x4 bottleneck (same #features as 2x2)
ck = torch.load(f"{T}/sted.pt", map_location="cpu", weights_only=False); enc.load_state_dict(ck["encoder"]); dec.load_state_dict(ck["decoder"])
enc, dec = nn.DataParallel(enc.to(DEV)), nn.DataParallel(dec.to(DEV))
lp = lpips.LPIPS(net="alex", verbose=False).to(DEV).eval()
for q in lp.parameters(): q.requires_grad = False

# warp output: move the REAL eye pixels (keeps iris sharpness + size); the decoder only fills what warping cannot show
WARP = os.environ.get("WARP", "1") == "1"
class WarpHead(nn.Module):
    def __init__(s, c=32, max_shift=float(os.environ.get("MAX_SHIFT", "0.35"))):   # move-first runs: 0.5 = room for bigger real-pixel moves
        super().__init__(); s.ms = max_shift
        L = [nn.Conv2d(6, c, 3, padding=1), nn.LeakyReLU(.2)]
        for d in (1, 2, 4, 8, 1): L += [nn.Conv2d(c, c, 3, padding=d, dilation=d), nn.LeakyReLU(.2)]
        s.body = nn.Sequential(*L); s.out = nn.Conv2d(c, 3, 3, padding=1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, src, gen):
        o = s.out(s.body(torch.cat([src, gen], 1))).float(); n, _, h, w = src.shape
        flow = torch.tanh(o[:, :2]) * s.ms; m = torch.sigmoid(o[:, 2:3])
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=src.device), torch.linspace(-1, 1, w, device=src.device), indexing="ij")
        grid = torch.stack([xx, yy], -1).unsqueeze(0) + flow.permute(0, 2, 3, 1)
        warped = F.grid_sample(src.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
        return m * gen.float() + (1 - m) * warped, m, flow
wh = nn.DataParallel(WarpHead().to(DEV)) if WARP else None
_IN = _g.glob("/kaggle/input/**/init_twoeye.pt", recursive=True) if os.environ.get("INIT", "0") == "1" else []
if _IN:   # fine-tune OUR current best model instead of plain ST-ED (same architecture: encoder/decoder/warp)
    _ck = torch.load(_IN[0], map_location="cpu", weights_only=False)
    enc.module.load_state_dict(_ck["encoder"]); dec.module.load_state_dict(_ck["decoder"])
    if WARP and _ck.get("warp") is not None: wh.module.load_state_dict(_ck["warp"])
    print("INIT from our model:", _IN[0], "it", _ck.get("it"), "seed", _ck.get("seed"), flush=True)
elif os.environ.get("INIT", "0") == "1": print("WARNING: INIT=1 but no init_twoeye.pt attached -> plain ST-ED start", flush=True)
# gaze loss: our own ResNet18 estimator (NOT the lab judge, which is ST-ED's EvalNet) checks the output looks where the real target image looks
GN = None
if os.environ.get("GAZE_LOSS", "1") == "1" and (_GZ or os.environ.get("TRAIN_GN", "0") == "1"):
    import torchvision
    GN = torchvision.models.resnet18(); GN.fc = nn.Linear(512, 2)
    if _GZ: GN.load_state_dict(torch.load(_GZ[0], map_location="cpu")); GN = GN.to(DEV).eval()
    else: GN = None
GS = None   # SELECTION estimator: a second, independent MPII-only ResNet18 (a model trained against GN would fool GN itself)
if os.environ.get("TRAIN_GN", "0") == "1":
    import torchvision
    GS = torchvision.models.resnet18(); GS.fc = nn.Linear(512, 2)
    if os.path.exists(f"{T}/gn_mpii.pt"): GS.load_state_dict(torch.load(f"{T}/gn_mpii.pt", map_location="cpu")); GS = GS.to(DEV)
    else:   # train people only (never p13/p14), raw RGB like gaze_best.pt, ~10 min on a T4
        GS = torchvision.models.resnet18(weights="IMAGENET1K_V1"); GS.fc = nn.Linear(512, 2); GS = GS.to(DEV).train()
        go = torch.optim.AdamW(GS.parameters(), 3e-4); _m = torch.tensor([.485, .456, .406], device=DEV).view(1, 3, 1, 1); _s = torch.tensor([.229, .224, .225], device=DEV).view(1, 3, 1, 1)
        GSP = MP + ([p for p in TRAIN if p.startswith("et")] if os.environ.get("GS_ET", "0") == "1" else [])   # + EOTT people (verified real webcam labels)
        for k in range(int(os.environ.get("GN_IT", "4000"))):
            ps = [random.choice(GSP) for _ in range(128)]; ix = [np.random.randint(len(DATA[q][0])) for q in ps]
            x = torch.from_numpy(np.stack([DATA[q][0][i] for q, i in zip(ps, ix)])).to(DEV).permute(0, 3, 1, 2).float() / 255
            y = torch.from_numpy(np.stack([DATA[q][1][i][:2] for q, i in zip(ps, ix)])).to(DEV)
            with amp(): l = F.l1_loss(GS((x - _m) / _s).float(), y)
            go.zero_grad(); l.backward(); go.step()
            if k % 1000 == 0: print("gaze estimator", k, round(l.item(), 4), flush=True)
        torch.save(GS.state_dict(), f"{T}/gn_mpii.pt")
    GS = GS.eval()
    for q in GS.parameters(): q.requires_grad = False
if GN is None and GS is not None and os.environ.get("GAZE_LOSS", "1") == "1": GN = GS   # no personal estimator: train against the MPII one (selection then less independent)
if GN is not None:
    for q in GN.parameters(): q.requires_grad = False
    _gm = torch.tensor([.485, .456, .406], device=DEV).view(1, 3, 1, 1); _gs = torch.tensor([.229, .224, .225], device=DEV).view(1, 3, 1, 1)
    gaze_of = lambda x: GN(((x.float().clamp(-1, 1) + 1) / 2 - _gm) / _gs)
    sel_of = (lambda x: GS(((x.float().clamp(-1, 1) + 1) / 2 - _gm) / _gs)) if GS is not None else gaze_of
print("WARP", WARP, "GAZE_LOSS", GN is not None, "SELECT_BY", "independent MPII estimator" if (GS is not None and GS is not GN) else "same estimator", "CAM_P", CAM_P, "USE_TG", USE_TG, flush=True)
_yy, _xx = torch.meshgrid(torch.arange(64.), torch.arange(256.), indexing="ij")   # eyes sit at x = 128 -/+ 65, y = 32 in the FAZE patch
EYE = sum(torch.exp(-((_xx - cx) / 30) ** 2 - ((_yy - 32) / 15) ** 2) for cx in (63, 193)).clamp(0, 1).view(1, 1, 64, 256).to(DEV)
EYE_W = float(os.environ.get("EYE_W", "0"))   # 0 = old plain L1; 1 = loss only around the eyes (rest of the face cannot be predicted from another frame)
EWM = (1 - EYE_W) + EYE_W * (0.15 + EYE)   # (never call this W: W is the output folder)
def wl1(x, y): return ((x.float() - y.float()).abs() * EWM).mean() / EWM.mean()
CAM_W = float(os.environ.get("CAM_W", "0")); SEL = os.environ.get("SEL", "looks")   # weight of: redirect a straight to the camera, check the gaze CHANGE with the estimator

def rot2d(pl, inverse=False):
    c, s = torch.cos(pl), torch.sin(pl); o, z = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0])
    m1 = torch.stack([o, z, z, z, c[:, 0], -s[:, 0], z, s[:, 0], c[:, 0]], 1).view(-1, 3, 3)
    m2 = torch.stack([c[:, 1], z, s[:, 1], z, o, z, -s[:, 1], z, c[:, 1]], 1).view(-1, 3, 3)
    m = m2 @ m1; return m.transpose(1, 2) if inverse else m


# ---------------------------------------------------------------- 3. round 13: gaze-blind core
# The encoder's own pseudo-labels pa[-1]/pa[-2] collapsed in rounds 1-12 (image losses pull them to a constant -> ~1/3 of the
# input gaze leaks). Here the current gaze/head come from a SEPARATE net that only ever sees label loss and is frozen before
# the redirection training starts, so no image-loss gradient can reach it.
GB_MODE = os.environ.get("GB_MODE", "est")        # est = relative rotation with the frozen estimator | abs = absolute target, gaze-free embedding
ROT_SRC = os.environ.get("ROT_SRC", "est")        # training-time rotation source: est | label (teacher forcing, FAZE-style) | mix:<p>
ADV_W = float(os.environ.get("ADV_W", "0.1" if GB_MODE == "abs" else "0")); ADV_RAMP = int(os.environ.get("ADV_RAMP", "1000"))
ENC_LBL_W = float(os.environ.get("ENC_LBL_W", "0"))   # optional aux label loss on the (now unused) encoder pseudo-label head
EST_ARCH = os.environ.get("EST_ARCH", "r18"); EST_IT = int(os.environ.get("EST_IT", "3000")); EST_LR = float(os.environ.get("EST_LR", "3e-4"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "500")); VAL_B = int(os.environ.get("VAL_B", "8"))
if os.environ.get("DETACH_EST", "0") == "1": print("NOTE: DETACH_EST has no effect in the gaze-blind variant (the estimator is a separate frozen net)", flush=True)
assert GB_MODE in ("est", "abs"), GB_MODE

class EstNet(nn.Module):   # dedicated gaze + head estimator on the 256x64 two-eye patch: ST-ED-preprocessed input in [-1,1] -> (gaze p,y, head p,y) rad
    def __init__(s, arch="r18", pretrained=True):
        super().__init__(); import torchvision as tv
        w = "IMAGENET1K_V1" if pretrained else None
        try:
            m = tv.models.resnet18(weights=w) if arch == "r18" else tv.models.mobilenet_v3_small(weights=w)
        except Exception as ex:   # no internet / no cached weights (local smoke test): random init
            print("EstNet: pretrained weights unavailable -> random init", ex, flush=True)
            m = tv.models.resnet18() if arch == "r18" else tv.models.mobilenet_v3_small()
        if arch == "r18": m.fc = nn.Linear(512, 4); last = m.fc
        else: m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 4); last = m.classifier[-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias); s.m = m
        s.register_buffer("mu", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)); s.register_buffer("sd", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
    def forward(s, x): return s.m(((x.float().clamp(-1, 1) + 1) / 2 - s.mu) / s.sd)

def est_aug(x):   # small shift/scale jitter: the live FAZE crop wobbles with landmark noise; gaze label is unchanged by it
    n = x.shape[0]; sc = 1 + (torch.rand(n, device=x.device) - .5) * .1
    tx = (torch.rand(n, device=x.device) - .5) * 2 * 3 / 128; ty = (torch.rand(n, device=x.device) - .5) * 2 * 3 / 32
    th = torch.zeros(n, 2, 3, device=x.device); th[:, 0, 0] = sc; th[:, 1, 1] = sc; th[:, 0, 2] = tx; th[:, 1, 2] = ty
    return F.grid_sample(x.float(), F.affine_grid(th, list(x.shape), align_corners=False), padding_mode="border", align_corners=False)

def _r(x, y):
    x = x - x.mean(); y = y - y.mean(); return float((x * y).sum() / (x.norm() * y.norm()).clamp(min=1e-8))

EST = EstNet(EST_ARCH, pretrained=os.environ.get("EST_PRETRAINED", "1") == "1").to(DEV); EST_CK = f"{T}/est_gb.pt"
def est_eval(pids, nb=4, tag=""):
    EST.eval(); P, Y = [], []
    with torch.no_grad(), amp():
        for _ in range(nb):
            a, b, la, lb = batch(pids, BS_EST); P += [EST(a).float(), EST(b).float()]; Y += [la.float(), lb.float()]
    P, Y = torch.cat(P), torch.cat(Y); d = np.degrees
    print(f"  EST {tag}: gaze MAE {d((P[:, :2] - Y[:, :2]).abs().mean().item()):.2f}deg  r pitch {_r(P[:, 0], Y[:, 0]):.2f} yaw {_r(P[:, 1], Y[:, 1]):.2f}"
          f"  | est sd {d(P[:, 0].std().item()):.1f}/{d(P[:, 1].std().item()):.1f} vs label sd {d(Y[:, 0].std().item()):.1f}/{d(Y[:, 1].std().item()):.1f}"
          f"  | head MAE {d((P[:, 2:] - Y[:, 2:]).abs().mean().item()):.2f}deg", flush=True)
BS_EST = int(os.environ.get("BS", "64"))
_EI = _g.glob("/kaggle/input/**/est_gb.pt", recursive=True)
if os.path.exists(EST_CK) or _EI:
    EST.load_state_dict(torch.load(EST_CK if os.path.exists(EST_CK) else _EI[0], map_location="cpu")); print("EST loaded", EST_CK if os.path.exists(EST_CK) else _EI[0], flush=True)
else:   # stage 1: estimator only, label loss only (looks-only people excluded: their labels are estimates)
    eo = torch.optim.AdamW(EST.parameters(), EST_LR, weight_decay=1e-4); es = torch.cuda.amp.GradScaler(enabled=CUDA); te = time.time()
    LABP = [p for p in LAB if p in DATA]
    est_eval(TRAIN, 2, "train it 0"); est_eval(VAL, 2, "VAL   it 0")
    for k in range(EST_IT):
        EST.train(); a, b, la, lb = batch(TRAIN, BS_EST); x = torch.cat([a, b]); y = torch.cat([la, lb]).float(); w = torch.cat([BW, BW]).float()
        for g_ in eo.param_groups: g_["lr"] = EST_LR * min(1, (k + 1) / 200) * 0.5 * (1 + math.cos(math.pi * k / max(1, EST_IT)))
        with amp(): p = EST(est_aug(x)).float()
        l = ((p - y).abs() * w).sum() / (w.sum() * 4).clamp(min=1)
        eo.zero_grad(set_to_none=True); es.scale(l).backward(); es.step(eo); es.update()
        if (k + 1) % max(1, EST_IT // 10) == 0: print(f"est it {k + 1} L1 {l.item():.4f} rad ({time.time() - te:.0f}s)", flush=True)
    est_eval(TRAIN, 4, f"train it {EST_IT}"); est_eval(VAL, 4, f"VAL   it {EST_IT}")
    if LABP: est_eval(LABP, 4, f"LAB   it {EST_IT} (diagnostic only, never used for selection)")
    torch.save(EST.state_dict(), EST_CK)
EST.eval()
for q in EST.parameters(): q.requires_grad = False   # FROZEN from here on: image losses cannot reach it
print("EST params", sum(q.numel() for q in EST.parameters()), "GB_MODE", GB_MODE, "ROT_SRC", ROT_SRC, "ADV_W", ADV_W, flush=True)

class _GRL(torch.autograd.Function):   # gradient reversal (Ganin & Lempitsky 2015): adversary learns gaze, encoder learns to hide it
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None
EMB_D = sum((d + 1) * k for d, k in CONF)
ADV = nn.Sequential(nn.Linear(EMB_D, 256), nn.LeakyReLU(.2), nn.Linear(256, 256), nn.LeakyReLU(.2), nn.Linear(256, 2)).to(DEV) if ADV_W > 0 else None

def src_of(q, l, wl, train):   # angles that undo the CURRENT gaze/head of the input
    if not train or ROT_SRC == "est": return q   # validation/inference: always the frozen estimator
    use = (wl > 0) if ROT_SRC == "label" else (torch.rand(q.shape[0], 1, device=q.device) < float(ROT_SRC.split(":")[1])) & (wl > 0)
    return torch.where(use, l.float(), q)

def redirect(src, embs, gaze, head):
    e = list(embs)
    e[-1] = rot2d(gaze) @ e[-1] if GB_MODE == "abs" else rot2d(gaze) @ (rot2d(src[:, :2], True) @ e[-1])   # abs: the slot IS the canonical gaze code
    e[-2] = rot2d(head) @ (rot2d(src[:, 2:], True) @ e[-2])
    return e

LBL_W = float(os.environ.get("LBL_W", "0.5")); EST_PRE = int(os.environ.get("EST_PRE", "0"))   # LBL_W unused here (see ENC_LBL_W); EST_PRE only gates checkpoint selection
def step(a, b, la, lb, train=True):
    pa, ea = enc(a); pb, eb = enc(b)
    wl = BW if (train and BW is not None and BW.shape[0] == a.shape[0]) else torch.ones(a.shape[0], 1, device=a.device)   # sx reserve: no label loss
    lw = lambda x, y: ((x.float() - y.float()).abs() * wl).sum() / (wl.sum() * x.shape[1]).clamp(min=1)
    with torch.no_grad(): qa = EST(a).float(); qb = EST(b).float()
    la = la.float().clone(); lb = lb.float().clone()
    if train and bool((wl == 0).any()):   # looks-only people: gaze target = the frozen estimator's reading (no dataset label bias)
        k = (wl > 0); la[:, :2] = torch.where(k, la[:, :2], qa[:, :2]); lb[:, :2] = torch.where(k, lb[:, :2], qb[:, :2])
    elbl = lw(qa[:, :2], la[:, :2]) + lw(qa[:, 2:], la[:, 2:]) + lw(qb[:, :2], lb[:, :2]) + lw(qb[:, 2:], lb[:, 2:])   # same 4-term sum as the old "label" (log only)
    lbl = lw(pa[-1], la[:, :2]) + lw(pa[-2], la[:, 2:]) + lw(pb[-1], lb[:, :2]) + lw(pb[-2], lb[:, 2:])
    sa, sb = src_of(qa, la, wl, train), src_of(qb, lb, wl, train)
    rec = dec(redirect(sa, ea, la[:, :2], sa[:, 2:])) if GB_MODE == "abs" else dec(ea)   # est: R(s)R(s)^-1 = I, identical to the old dec(ea)
    bh = dec(redirect(sa, ea, lb[:, :2], lb[:, 2:]))
    z2 = lambda v: torch.zeros_like(v[:, :2])
    ca = redirect(sa, ea, z2(la), z2(la)); cb = redirect(sb, eb, z2(lb), z2(lb))
    cons = sum(F.l1_loss(x, y) for x, y in zip(ca[1:], cb[1:])) / (len(ca) - 1)
    l1r, l1g = F.l1_loss(rec, a), wl1(bh, b); extra = {}
    adv = torch.zeros((), device=a.device)
    if ADV is not None:   # adversary reads the canonical embedding; whatever gaze it can still find is leakage
        lam = min(1., it / max(1, ADV_RAMP)) if train else 1.
        fa = torch.cat([x.float().flatten(1) for x in ca], 1); fb = torch.cat([x.float().flatten(1) for x in cb], 1)
        adv = lw(ADV(_GRL.apply(fa, lam)), la[:, :2]) + lw(ADV(_GRL.apply(fb, lam)), lb[:, :2]); extra["adv_deg"] = float(np.degrees(adv.item() / 2))
    if WARP:
        out, msk, flow = wh(a, bh); tv = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean() + (flow[:, :, 1:] - flow[:, :, :-1]).abs().mean()
        l1b = wl1(out, b); extra.update(mask=msk.mean().item(), tv=tv.item())
        reg = float(os.environ.get("MASK_W", "0.05")) * msk.mean() + .5 * tv   # MASK_W high = punish painting -> move real pixels instead
        reg = reg + .5 * l1g   # prefer real (warped) pixels; smooth flow; keep the decoder good for gaps
    else: out, l1b, reg = bh, l1g, 0
    lpb = lp(out.float(), b.float()).mean()
    oc = None
    if (GN is not None and CAM_W) or not train:   # eye contact: target (0, 0), head kept = exactly the inference graph
        gc = dec(redirect(sa, ea, z2(la), sa[:, 2:])); oc = wh(a, gc)[0] if WARP else gc
    if GN is not None:
        gl = F.l1_loss(gaze_of(out), gaze_of(b).detach()); reg = reg + gl; extra["gaze"] = gl.item()
        if oc is not None:   # estimator change must equal the label change (bias cancels)
            ce = (gaze_of(oc) - gaze_of(a).detach() - (0 - la[:, :2])).abs()
            if not train: ce = (sel_of(oc) - sel_of(a) - (0 - la[:, :2])).abs()   # judged by the independent estimator
            keep = ((oc.float() - a.float()).abs() * (1 - EYE)).mean()   # outside the eyes nothing should change
            reg = reg + CAM_W * (ce.mean() + .5 * keep); extra["cam"] = ce.mean().item()
    if not train:   # leakage: slope of output yaw vs true input yaw when asked for (0,0); r11 diagnosis = 0.31-0.41, Locked Gaze 0.03
        judge = sel_of if GN is not None else (lambda x: EST(x)[:, :2])
        yo, yi = judge(oc).float()[:, 1], la[:, 1]; yi_c = yi - yi.mean()
        extra["leak"] = float(((yo - yo.mean()) * yi_c).sum() / (yi_c ** 2).sum().clamp(min=1e-8))
    extra["est_deg"] = float(np.degrees((qa[:, :2] - la[:, :2]).abs().mean().item())); extra["est_std"] = float(np.degrees(qa[:, 1].std().item())); extra["lab_std"] = float(np.degrees(la[:, 1].std().item()))
    extra["est_r"] = _r(qa[:, 1], la[:, 1])
    loss = 2 * l1b + l1r + lpb + ENC_LBL_W * lbl + .5 * cons + reg + ADV_W * adv
    return loss, dict(l1_redirect=l1b.item(), lpips_redirect=lpb.item(), l1_rec=l1r.item(), label=elbl.item(), enc_label=lbl.item(), cons=cons.item(), **extra)

params = list(enc.parameters()) + list(dec.parameters()) + (list(wh.parameters()) if WARP else []) + (list(ADV.parameters()) if ADV is not None else [])   # EST is NOT in here
LR = float(os.environ.get("LR", "1e-4"))   # round 8: gentler 3e-5 when fine-tuning our own model
opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4); scaler = torch.cuda.amp.GradScaler(enabled=CUDA)
BS, t0, it, best = int(os.environ.get("BS", "64")), time.time(), 0, 1e9; log = []; done_h = 0.
import resource
if os.path.exists(STATE):   # resume after a chunk restart (fresh process = fresh memory)
    st = torch.load(STATE, map_location="cpu", weights_only=False)
    enc.module.load_state_dict(st["enc"]); dec.module.load_state_dict(st["dec"]); WARP and wh.module.load_state_dict(st["warp"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
    if ADV is not None and st.get("adv") is not None: ADV.load_state_dict(st["adv"])
    it, best, log, done_h = st["it"], st["best"], st["log"], st["done_h"]; print(f"resumed at it {it}, {done_h:.2f} h done", flush=True)
t0 = time.time() - done_h * 3600; chunk_start = time.time()
def save_state():
    torch.save(dict(enc=enc.module.state_dict(), dec=dec.module.state_dict(), warp=wh.module.state_dict() if WARP else None, adv=ADV.state_dict() if ADV is not None else None, opt=opt.state_dict(), scaler=scaler.state_dict(), it=it, best=best, log=log, done_h=(time.time() - t0) / 3600), STATE + ".tmp"); os.replace(STATE + ".tmp", STATE)
def save(tag):
    torch.save({"encoder": enc.module.state_dict(), "decoder": dec.module.state_dict(), "warp": wh.module.state_dict() if WARP else None, "bottleneck": [1, 4], "it": it, "seed": SEED, "max_shift": wh.module.ms if WARP else None,
                "estimator": EST.state_dict(), "est_arch": EST_ARCH, "gb_mode": GB_MODE, "rot_src": ROT_SRC}, f"{W}/{RUN}_{tag}.pt")
while time.time() - t0 < HOURS * 3600:
    if time.time() - chunk_start > CHUNK_MIN * 60: save_state(); print(f'chunk end at it {it}, rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB', flush=True); sys.exit(3)
    enc.train(); dec.train(); WARP and wh.train(); ADV is not None and ADV.train(); a, b, la, lb = batch(TRAIN, BS)
    for g_ in opt.param_groups: g_["lr"] = LR * min(1, (it + 1) / 500) * (0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / (HOURS * 3600)))))
    with amp():
        loss, m = step(a, b, la, lb)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 5.0); scaler.step(opt); scaler.update(); it += 1
    if it % EVAL_EVERY == 0:
        enc.eval(); dec.eval(); WARP and wh.eval(); ADV is not None and ADV.eval(); vm = []
        with torch.no_grad(), amp():
            for _ in range(VAL_B): vm.append(step(*batch(VAL, BS), train=False)[1])
        v = {k: float(np.mean([x[k] for x in vm])) for k in vm[0]}; score = v["cam"] if ("cam" in v and SEL == "gaze") else v["l1_redirect"] + v["lpips_redirect"]   # 3. pick the best version by eye-contact accuracy
        log.append(dict(it=it, hours=(time.time() - t0) / 3600, train=m, val=v)); json.dump(log, open(f"{W}/{RUN}_log.json", "w"))
        print(f"it {it} h {(time.time()-t0)/3600:.2f} train {m['l1_redirect']:.4f}/{m['lpips_redirect']:.4f} VAL {v['l1_redirect']:.4f}/{v['lpips_redirect']:.4f} label {v['label']:.4f} est {v['est_deg']:.2f}deg std {v['est_std']:.2f} (labels {v['lab_std']:.2f}) r {v['est_r']:.2f} leak {v['leak']:.2f}"
              + (f" adv {v['adv_deg']:.2f}deg" if "adv_deg" in v else "") + (f" cam {v['cam']:.4f}" if "cam" in v else ""), flush=True)
        if score < best and it > EST_PRE: best = score; save("best")
        if it % 5000 == 0: save("last")
save("last"); open(f"{T}/DONE", "w").write("ok"); print("done", it, "best", best)
