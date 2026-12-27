# EyeLock: GazeGaussian teacher, step 2. New-person pipeline on ONE PUBLIC MPIIFaceGaze person (p00).
#  A. our own preprocessing from 512x512 normalised crops only: landmarks (face_alignment), head/eye masks
#     (BiSeNet face parsing, as GazeNeRF), BFM09 fit (id shared, expr/pose per frame) in GazeGaussian's exact
#     convention, gaze labels from the ETH-XGaze gaze estimator -> h5 in GazeGaussian format.
#     Validated against the authors' own preprocessed h5 for the same person.
#  B. per-person fine-tune of the pretrained checkpoint on 80 frames; 20 held-out frames for test.
#  C. camera-look rendering (keep head pose), verified + closed-loop corrected with the gaze estimator.
# Public data only. Personal non-commercial research use; outputs never published.
import os, sys, time, json, subprocess, types, glob, math

OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
W = "/tmp/gg"; os.makedirs(W, exist_ok=True)
T0 = time.time(); TIM = {}; RES = {}
LOG = open(f"{OUT}/log.txt", "a")
FT_ITERS = int(os.environ.get("FT_ITERS", "600")); N_TRAIN = 80
SUBJ = os.environ.get("SUBJ", "p00"); ICHK = None   # ICHK: optional independent gaze check (set later for Shyam)


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def save():
    json.dump(dict(timing=TIM, results=RES), open(f"{OUT}/result.json", "w"), indent=1, default=float)


def sh(cmd, cwd=None, env=None):
    t = time.time(); r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, env=env)
    log(f"$ {cmd[:140]}  -> rc={r.returncode} in {time.time() - t:.0f}s")
    if r.returncode: log((r.stdout + r.stderr)[-4000:]); raise RuntimeError(f"failed: {cmd[:80]}")
    return r.stdout


def step(name):
    def deco(f):
        t = time.time(); log(f"=== {name}")
        try: return f()
        finally: TIM[name] = round(time.time() - t, 1); save()
    return deco


D3D = f"{W}/Deep3DFaceRecon_pytorch"
D3D_SCRIPT = r'''
import sys, numpy as np, torch, types, re
np.VisibleDeprecationWarning = getattr(np, "VisibleDeprecationWarning", np.exceptions.VisibleDeprecationWarning)
for _k, _v in (("float", float), ("int", int), ("bool", bool), ("object", object)):
    if not hasattr(np, _k): setattr(np, _k, _v)
from PIL import Image
sys.path.insert(0, "."); from util.preprocess import POS, extract_5p, resize_n_crop_img; from util.load_mats import load_lm3d
src = open("models/networks.py").read().replace("from .arcface_torch.backbones import get_model", "get_model = None").replace("from kornia.geometry import warp_affine", "warp_affine = None")
mod = types.ModuleType("d3dnet"); exec(compile(src, "networks.py", "exec"), mod.__dict__)
net = mod.ReconNetWrapper("resnet50", use_last_fc=False).cuda().eval()
ck = torch.load(sys.argv[3], map_location="cpu", weights_only=False); net.load_state_dict(ck["net_recon"])
z = np.load(sys.argv[1]); imgs, lms = z["rgb"], z["lm"]; lm3d = load_lm3d("BFM"); out = []
for flip in (0, 1):
    co = []
    for im, lm in zip(imgs, lms):
        if flip: im = im[:, ::-1].copy(); lm = lm.copy(); lm[:, 0] = im.shape[1] - 1 - lm[:, 0]; lm = lm[[16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,26,25,24,23,22,21,20,19,18,17,27,28,29,30,35,34,33,32,31,45,44,43,42,47,46,39,38,37,36,41,40,54,53,52,51,50,49,48,59,58,57,56,55,64,63,62,61,60,67,66,65]]
        H = im.shape[0]; l = lm.astype(np.float32).copy(); l[:, 1] = H - 1 - l[:, 1]
        t, sc = POS(extract_5p(l).transpose(), lm3d.transpose()); sc = 102. / float(np.asarray(sc).ravel()[0]); t = np.asarray(t, np.float64).ravel()
        a, _, _ = resize_n_crop_img(Image.fromarray(im), l, t, np.float64(sc), target_size=224.)
        x = torch.tensor(np.array(a) / 255., dtype=torch.float32).permute(2, 0, 1)[None].cuda()
        with torch.no_grad(): co.append(net(x)[0].cpu().numpy())
    out.append(np.stack(co))
np.savez(sys.argv[2], coeff=out[0], coeff_flip=out[1])
'''
REPO = f"{W}/GazeGaussian"; P3D = f"{W}/pytorch3d"; GN = f"{W}/GazeNeRF"; HF = "https://huggingface.co/ucwxb/GazeGaussian/resolve/main"


@step("setup")
def _():
    log(sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python -c 'import torch;print(torch.__version__)'"))
    sh(f"git clone -q --depth 1 https://github.com/ucwxb/GazeGaussian.git {REPO}")
    sh(f"git clone -q --depth 1 https://github.com/facebookresearch/pytorch3d.git {P3D}")
    sh(f"git clone -q --depth 1 https://github.com/AlessandroRuzzi/GazeNeRF.git {GN}")
    sh(f"git clone -q --depth 1 https://github.com/sicxu/Deep3DFaceRecon_pytorch.git {D3D}")
    sh("pip install -q gdown")
    sh(f"cd {W} && gdown -q --folder https://drive.google.com/drive/folders/1liaIxn9smpudjjqMaWWRpP0mXRW_qRPP -O d3d_ckpt || true")
    log(sh(f"find {W}/d3d_ckpt -name '*.pth' | head"))
    sh("pip install -q einops plyfile remotezip lpips face-alignment")
    import torch
    cc = torch.cuda.get_device_capability(0); env = dict(os.environ, TORCH_CUDA_ARCH_LIST=f"{cc[0]}.{cc[1]}", MAX_JOBS="4")
    for h in glob.glob(f"{REPO}/submodules/diff-gaussian-rasterization/cuda_rasterizer/*.h"):
        s = open(h).read()
        if "<cstdint>" not in s: open(h, "w").write("#include <cstdint>\n" + s)
    sh("pip install --no-build-isolation -q ./submodules/diff-gaussian-rasterization", cwd=REPO, env=env)
    sh("pip install --no-build-isolation -q ./submodules/simple-knn", cwd=REPO, env=env)


@step("download")
def _():
    from remotezip import RemoteZip
    os.makedirs(f"{REPO}/checkpoint", exist_ok=True)
    sh(f"wget -q -O {REPO}/checkpoint/gazegaussian_ckp.pth {HF}/gazegaussian_ckp.pth")
    with RemoteZip(f"{HF}/config_models.zip") as z:
        for m in ("BFM09_model_info.mat", "faceparsing_model.pth", "epoch_60_512_ckpt.pth.tar"): z.extract(f"config_models/{m}", f"{REPO}/configs")
    with RemoteZip(f"{HF}/MPIIFaceGaze.zip") as z: z.extract("MPIIFaceGaze/mpii_subject0000.h5", f"{W}/data")
    log(sh(f"ls -la {REPO}/configs/config_models {W}/data/MPIIFaceGaze"))


# ------------------------------------------------------------------ shims (as in the smoke test)
import numpy as np
if not hasattr(np, "int"): np.int = int
if not hasattr(np, "float"): np.float = float
import torch, torch.nn.functional as F
sys.modules["kaolin"] = types.ModuleType("kaolin")
sys.path.insert(0, P3D)
import pytorch3d.transforms as p3t
if not hasattr(p3t, "so3_exponential_map"): p3t.so3_exponential_map = p3t.so3_exp_map
from collections import namedtuple
_KNN = namedtuple("KNN", "dists idx knn")


def knn_gather(x, idx, lengths=None):
    B, N, K = idx.shape
    return torch.gather(x.unsqueeze(1).expand(B, N, x.shape[1], x.shape[2]), 2, idx.unsqueeze(-1).expand(B, N, K, x.shape[2]))


def knn_points(p1, p2, K=1, return_nn=False, **kw):
    d = torch.cdist(p1.float(), p2.float()) ** 2; dists, idx = d.topk(K, dim=-1, largest=False)
    return _KNN(dists, idx, knn_gather(p2, idx) if return_nn else None)


ops = types.ModuleType("pytorch3d.ops"); knn = types.ModuleType("pytorch3d.ops.knn")
knn.knn_points = ops.knn_points = knn_points; knn.knn_gather = ops.knn_gather = knn_gather
sys.modules["pytorch3d.ops"] = ops; sys.modules["pytorch3d.ops.knn"] = knn
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.append(GN)   # GazeNeRF last: only its pre_processing package is used

import cv2, h5py, scipy.io
from configs.gazegaussian_options import BaseOptions
from models.gaze_gaussian import GazeGaussianNet
from dataloader.eth_xgaze import GazeDataset, trans
from losses.gazenerf_loss import GazeNeRFLoss
from gaze_estimation.xgaze_baseline_vgg import gaze_network
from torch.utils.data import default_collate
dev = torch.device("cuda")
SRC = f"{W}/data/MPIIFaceGaze/mpii_subject0000.h5"
AUTH = SUBJ == "p00"   # p00: public MPII person, compared against the authors' own preprocessing
if AUTH:
    src = h5py.File(SRC, "r", swmr=True); IMG_BGR = src["face_patch"][:]
    K_ = src["inmat"][0].astype(np.float64); RW = src["w2c_Rmat"][0].astype(np.float64); TW = src["w2c_Tvec"][0].astype(np.float64)
else:   # private dataset of 512x512 GazeNeRF-normalised crops (focal 1400, distance 680)
    src = None; zf = glob.glob("/kaggle/input/**/gg_shyam.npz", recursive=True)[0]; z = np.load(zf, allow_pickle=True)
    IMG_BGR = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in z["jpg"]]); META = z["meta"]
    K_ = np.array([[1600., 0, 256], [0, 1600., 256], [0, 0, 1]]); RW = np.diag([1., -1., -1.]); TW = np.array([0., 0., 4.])
N = len(IMG_BGR)
log("subject", SUBJ, "frames", N, "K f", K_[0, 0], "c", K_[0, 2], "w2c T", TW)


def is_test(fi): return fi >= N_TRAIN if AUTH else fi % 15 == 7

# ------------------------------------------------------------------ gaze estimator (ETH-XGaze VGG, shipped with GazeGaussian)
EST = gaze_network().to(dev).eval()
EST.load_state_dict(torch.load("configs/config_models/epoch_60_512_ckpt.pth.tar", map_location="cpu", weights_only=False)["model_state"])
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def est(rgb01):   # (B,3,H,W) RGB in [0,1] -> (B,2) pitch,yaw (normalised camera)
    x = F.interpolate((rgb01.float() - MEAN) / STD, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return EST(x)[0]


def t_rgb(bgr): return torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)


def py2vec_eth(p, sy=-1.):   # ETH-XGaze convention: (-cos p sin y, -sin p, -cos p cos y)
    return np.array([-math.cos(p[0]) * math.sin(p[1]), sy * math.sin(p[0]), -math.cos(p[0]) * math.cos(p[1])])


def vec2py_gn(v):   # GazeNeRF head-coordinate convention (utils.gaze_estimation_utils.vector_to_pitchyaw)
    v = v / np.linalg.norm(v); return np.array([math.asin(np.clip(v[1], -1, 1)), math.atan2(-v[0], -v[2])])


def vec2py_eth(v, sy=-1.):
    v = v / np.linalg.norm(v); return np.array([math.asin(np.clip(sy * v[1], -1, 1)), math.atan2(-v[0], -v[2])])


# ------------------------------------------------------------------ A1. landmarks
LM = {}


@step("A1_landmarks")
def _():
    import face_alignment
    # exactly as Multiview-3DMM-Fitting/detect_landmarks.py (the fitter GazeGaussian's h5 files come from): 3D FAN + blazeface, keep scores
    LT = getattr(face_alignment.LandmarksType, "THREE_D", None) or getattr(face_alignment.LandmarksType, "_3D")
    try: fa = face_alignment.FaceAlignment(LT, flip_input=False, face_detector="blazeface", device="cuda")
    except Exception as e: log("blazeface unavailable, default detector:", e); fa = face_alignment.FaceAlignment(LT, flip_input=False, device="cuda")
    out = np.full((N, 68, 2), np.nan, np.float32); sc = np.zeros((N, 68), np.float32)
    for i in range(N):
        r = fa.get_landmarks_from_image(IMG_BGR[i][..., ::-1].copy(), return_landmark_score=True)
        if r is not None and r[0] is not None and len(r[0]):
            j = int(np.argmax([np.sum(x) for x in r[1]])); out[i] = r[0][j][:, :2]; sc[i] = np.asarray(r[1][j]).reshape(-1)[:68]
    ok = ~np.isnan(out[:, 0, 0]); LM["lm"] = out; LM["ok"] = ok; LM["score"] = sc
    RES["landmarks"] = dict(detected=int(ok.sum()), of=N, mean_score=float(sc[ok].mean()))
    if AUTH:
        err = np.linalg.norm(out[ok] - src["facial_landmarks"][:][ok], axis=-1)
        RES["landmarks"].update(px_err_vs_authors_mean=float(err.mean()), px_err_eyes_mean=float(err[:, 36:48].mean()))
    log("landmarks", RES["landmarks"])


# ------------------------------------------------------------------ A2. masks (BiSeNet face parsing, GazeNeRF recipe)
MK = {}


@step("A2_masks")
def _():
    from pre_processing.bisenet import BiSeNet
    from pre_processing.correct_head_mask import correct_hair_mask
    net = BiSeNet(n_classes=19).to(dev).eval(); net.load_state_dict(torch.load("configs/config_models/faceparsing_model.pth", map_location=dev))
    lut = np.zeros(256, np.uint8); lut[1:14] = 1; lut[17] = 2
    head = np.zeros((N, 512, 512), np.uint8); le = head.copy(); re = head.copy()
    for i in range(N):
        x = (t_rgb(IMG_BGR[i]) - MEAN) / STD
        with torch.no_grad(): lab = net(x)[0][0].argmax(0).byte().cpu().numpy()
        h = correct_hair_mask(cv2.LUT(lab, lut)); head[i] = (h != 0) * 255
        e = ((lab == 4) | (lab == 5)).astype(np.uint8) * 255
        le[i, :, :256] = e[:, :256]; re[i, :, 256:] = e[:, 256:]
    iou = lambda a, b: ((a > 127) & (b > 127)).sum() / max(1, ((a > 127) | (b > 127)).sum())
    RES["masks"] = dict(frames_missing_an_eye=int(sum((le[i].max() == 0) or (re[i].max() == 0) for i in range(N))))
    if AUTH: RES["masks"].update(head_iou_vs_authors=float(np.mean([iou(head[i], src["head_mask"][i]) for i in range(N)])),
                                 eye_iou_vs_authors=float(np.mean([iou(le[i] | re[i], src["left_eye_mask"][i] | src["right_eye_mask"][i]) for i in range(N)])))
    MK.update(head=head, le=le, re=re); log("masks", RES["masks"])


# ------------------------------------------------------------------ A3. BFM09 fit in GazeGaussian's convention
# verified offline on the authors' h5: vert_cam = Rw (S * (BFM(id,exp) - mean(meanshape)) @ R^T + T) + Tw,
# R = Rodrigues(pose[:3]), Rw = diag(1,-1,-1), Tw = (0,0,4), K f=1600 c=256 on 512 px; id/tex/gamma shared per person.
BFM = scipy.io.loadmat("configs/config_models/BFM09_model_info.mat")
KP = BFM["keypoints"][0].astype(int) - 1; MS = BFM["meanshape"][0].reshape(-1, 3).astype(np.float64); CEN = MS.mean(0)
FIT = {}


def bfm_verts(idc, exc, rows=None):
    ms = MS if rows is None else MS[rows]
    idb = BFM["idBase"].reshape(-1, 3, 80); exb = BFM["exBase"].reshape(-1, 3, 64)
    if rows is not None: idb, exb = idb[rows], exb[rows]
    return ms - CEN + np.einsum("vck,k->vc", idb, idc) + np.einsum("vck,k->vc", exb, exc)


@step("A3_bfm_fit")
def _():
    # codes from Deep3DFaceRecon (same BFM09 front model, id80/exp64/tex80/gamma27 = GazeGaussian's 251 layout); id/tex/gamma averaged
    # over the person's frames (the authors' files keep them constant per person); then fit only scale + pose to the landmarks.
    ok = LM["ok"]; rgb = np.stack([im[..., ::-1] for im in IMG_BGR]); ck = glob.glob(f"{W}/d3d_ckpt/**/epoch_20.pth", recursive=True)[0]
    np.savez(f"{W}/d3d_in.npz", rgb=rgb[ok], lm=LM["lm"][ok]); open(f"{D3D}/run_codes.py", "w").write(D3D_SCRIPT)
    sh(f"python run_codes.py {W}/d3d_in.npz {W}/d3d_out.npz {ck}", cwd=D3D)
    z = np.load(f"{W}/d3d_out.npz"); C = {"plain": z["coeff"], "flipavg": (z["coeff"] + z["coeff_flip"]) / 2}
    best = None
    for name, c in C.items():
        cid = c[:, :80].mean(0); cor = float(np.corrcoef(cid, src["latent_codes"][0, :80])[0, 1]) if AUTH else float("nan")
        cex = float(np.corrcoef(c[:, 80:144].ravel(), src["latent_codes"][:][ok][:, 80:144].ravel())[0, 1]) if AUTH else float("nan")
        RES.setdefault("d3d", {})[name] = dict(id_corr=cor, exp_corr=cex, id_norm=float(np.linalg.norm(cid)), exp_norm_mean=float(np.linalg.norm(c[:, 80:144], axis=1).mean()))
        if best is None or (AUTH and cor > best[1]): best = (name, cor)
    if AUTH: RES["d3d"]["authors_norms"] = dict(id=float(np.linalg.norm(src["latent_codes"][0, :80])), exp_mean=float(np.linalg.norm(src["latent_codes"][:, 80:144], axis=1).mean()))
    log("deep3d", RES["d3d"]); c = C[best[0]]; RES["d3d"]["used"] = best[0]
    exp_all = np.zeros((N, 64), np.float32); exp_all[ok] = c[:, 80:144]
    FIT["tex"], FIT["gamma"] = c[:, 144:224].mean(0), c[:, 227:254].mean(0)
    L = torch.tensor(np.nan_to_num(LM["lm"]), device=dev, dtype=torch.float32); Wt = torch.tensor(LM["score"] * ok[:, None], device=dev, dtype=torch.float32)[..., None]
    ms = torch.tensor(MS[KP] - CEN, device=dev, dtype=torch.float32)
    idb = torch.tensor(BFM["idBase"].reshape(-1, 3, 80)[KP], device=dev, dtype=torch.float32); exb = torch.tensor(BFM["exBase"].reshape(-1, 3, 64)[KP], device=dev, dtype=torch.float32)
    Rw = torch.tensor(RW, device=dev, dtype=torch.float32); Tw = torch.tensor(TW, device=dev, dtype=torch.float32); Kt = torch.tensor(K_, device=dev, dtype=torch.float32)
    idc = torch.tensor(c[:, :80].mean(0), device=dev, dtype=torch.float32); exc = torch.tensor(exp_all, device=dev)
    scl = torch.full((1,), .29, device=dev, requires_grad=True); p0 = torch.zeros(N, 6, device=dev); p0[:, 5] = 1.85; pose = p0.clone().requires_grad_(True)
    with torch.no_grad(): V = ms + torch.einsum("vck,k->vc", idb, idc)[None] + torch.einsum("vck,nk->nvc", exb, exc)

    def proj():
        R = p3t.so3_exp_map(pose[:, :3]); X = torch.bmm(V * scl, R.transpose(1, 2)) + pose[:, None, 3:]
        Xc = X @ Rw.T + Tw; q = Xc @ Kt.T; return q[..., :2] / q[..., 2:]
    for stage, groups in enumerate(([{"params": [scl], "lr": 1e-3}, {"params": [pose], "lr": 1e-2}], [{"params": [scl, pose], "lr": 1e-3}])):
        o = torch.optim.Adam(groups); prev = pprev = 1e8
        for it in range(100000):
            loss = (((proj() / 512 - L / 512) * Wt) ** 2).sum(-1).sum(-1).mean()
            o.zero_grad(); loss.backward(); o.step(); lv = loss.item()
            if abs(lv - prev) < 1e-10 and abs(lv - pprev) < 1e-9: break
            pprev, prev = prev, lv
        log(f"pose fit stage {stage}: {it + 1} iters, loss {lv:.3e}")
    FIT.update(id=c[:, :80].mean(0), exp=exp_all, S=float(scl.detach()), rot=pose.detach().cpu().numpy()[:, :3], T=pose.detach().cpu().numpy()[:, 3:])
    with torch.no_grad(): px = (proj() - L).norm(dim=-1)[torch.tensor(ok, device=dev)].mean().item()
    RES["bfm_fit"] = dict(lm_px_err=px, S_mine=FIT["S"]); log("bfm", RES["bfm_fit"])
    if not AUTH: return
    A = src["latent_codes"][:]; P = src["pose"][:]
    ang = [np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(FIT["rot"][i].astype(np.float64))[0].T @ cv2.Rodrigues(P[i, :3].astype(np.float64))[0])[0])) for i in range(N)]
    RES["bfm_fit"] = dict(lm_px_err=px, S_mine=FIT["S"], S_authors=float(src["scale"][0, 0]), id_corr=float(np.corrcoef(FIT["id"], A[0, :80])[0, 1]),
                          exp_corr=float(np.corrcoef(FIT["exp"].ravel(), A[:, 80:144].ravel())[0, 1]), rot_diff_deg_mean=float(np.mean(ang)),
                          T_diff_mean=np.abs(FIT["T"] - P[:, 3:]).mean(0).tolist())
    log("bfm", RES["bfm_fit"])


# ------------------------------------------------------------------ A4. gaze labels (estimator) -> head coordinates; choose axis convention
HEAD = {}


def head_rot(rotvec, D): return RW @ cv2.Rodrigues(np.asarray(rotvec, np.float64))[0] @ D


@step("A4_gaze_labels")
def _():
    g = torch.cat([est(t_rgb(IMG_BGR[i])) for i in range(N)]).cpu().numpy(); HEAD["est_real"] = g
    if not AUTH:   # axis convention found on p00
        HEAD["D"], HEAD["sy"] = np.diag([1., -1., -1.]), -1.
        HEAD["py_head"] = np.stack([vec2py_gn(head_rot(FIT["rot"][i], HEAD["D"]).T @ py2vec_eth(g[i], HEAD["sy"])) for i in range(N)]).astype(np.float32)
        RES["gaze_labels"] = dict(est_real_deg_mean=np.degrees(g.mean(0)).tolist(), est_real_deg_std=np.degrees(g.std(0)).tolist()); return
    ref = src["pitchyaw_head"][:]; P = src["pose"][:]; best = None
    for sx in (1, -1):
        for sy_ in (1, -1):
            for sz in (1, -1):
                D = np.diag([sx, sy_, sz]).astype(np.float64)
                for sy in (1., -1.):
                    py = np.stack([vec2py_gn(head_rot(P[i, :3], D).T @ py2vec_eth(g[i], sy)) for i in range(N)])
                    err = np.degrees(np.linalg.norm(py - ref, axis=1)).mean()
                    if best is None or err < best[0]: best = (err, D, sy)
    HEAD["D"], HEAD["sy"] = best[1], best[2]
    HEAD["py_head"] = np.stack([vec2py_gn(head_rot(FIT["rot"][i], HEAD["D"]).T @ py2vec_eth(g[i], HEAD["sy"])) for i in range(N)]).astype(np.float32)
    RES["gaze_labels"] = dict(best_err_deg_vs_authors_pitchyaw_head=float(best[0]), D=np.diag(best[1]).tolist(), est_sy=best[2],
                              mine_vs_authors_deg=float(np.degrees(np.linalg.norm(HEAD["py_head"] - ref, axis=1)).mean()))
    log("gaze labels", RES["gaze_labels"])


# ------------------------------------------------------------------ A5. write our h5 in GazeGaussian format
MINE = f"{W}/mine"; os.makedirs(MINE, exist_ok=True)


@step("A5_write_h5")
def _():
    kp66 = np.delete(KP, [48, 54]); keep = np.where(LM["ok"])[0]
    with h5py.File(f"{MINE}/mpii_subject0000.h5", "w") as h:
        V = []; HP = []
        for i in keep:
            v = bfm_verts(FIT["id"], FIT["exp"][i]); R = cv2.Rodrigues(FIT["rot"][i].astype(np.float64))[0]
            V.append(((FIT["S"] * v @ R.T + FIT["T"][i]) @ RW.T + TW).astype(np.float32))
            z = -(RW @ R)[:, 2]; HP.append([math.asin(z[1]), math.atan2(z[0], z[2])])
        V = np.stack(V); n = len(keep)
        d = dict(face_patch=IMG_BGR[keep], head_mask=MK["head"][keep], left_eye_mask=MK["le"][keep], right_eye_mask=MK["re"][keep],
                 facial_landmarks=LM["lm"][keep], facial_landmarks_3d=V[:, kp66], vertice=V,
                 w2c_Rmat=np.repeat(RW[None], n, 0), w2c_Tvec=np.repeat(TW[None], n, 0), inmat=np.repeat(K_[None], n, 0),
                 c2w_Rmat=np.repeat(RW.T[None], n, 0), c2w_Tvec=np.repeat((-RW.T @ TW)[None], n, 0), inv_inmat=np.repeat(np.linalg.inv(K_)[None], n, 0),
                 cam_index=np.zeros((n, 1)), frame_index=keep[:, None], latent_codes=np.c_[np.repeat(FIT["id"][None], n, 0), FIT["exp"][keep], np.repeat(FIT["tex"][None], n, 0), np.repeat(FIT["gamma"][None], n, 0)],
                 pose=np.c_[FIT["rot"][keep], FIT["T"][keep]], scale=np.full((n, 1), FIT["S"]), pitchyaw_head=HEAD["py_head"][keep],
                 pitchyaw=np.zeros((n, 2)), pitchyaw_3d=np.zeros((n, 3)), face_head_pose=np.array(HP))
        for k, v in d.items(): h.create_dataset(k, data=v if k in ("face_patch", "head_mask", "left_eye_mask", "right_eye_mask") else np.asarray(v, np.float32))
    HEAD["keep"] = keep; log("wrote", n, "frames")


# ------------------------------------------------------------------ gate (p00): render only if the Deep3D identity matches the authors'
if AUTH and RES["d3d"][RES["d3d"]["used"]]["id_corr"] < 0.9:
    log("GATE FAIL: id corr", RES["d3d"][RES["d3d"]["used"]]["id_corr"], "< 0.9 -> no rendering"); save(); sys.exit(0)

# ------------------------------------------------------------------ B. model, render helpers, fine-tune
opt = BaseOptions(); opt.load_gazegaussian_checkpoint = "checkpoint/gazegaussian_ckp.pth"; opt.clip_grad = True
SD = torch.load(opt.load_gazegaussian_checkpoint, map_location=dev, weights_only=False)


def new_net(): return GazeGaussianNet(opt, load_state_dict={k: v.clone() for k, v in SD["gazegaussian"].items()}).to(dev)


def mk_ds(path): return GazeDataset(opt, dataset_name="mpii_", dataset_path=path, keys_to_use=["subject0000.h5"], sub_folder="test", transform=trans, is_shuffle=False)


CK = ['image', 'face_mask', 'left_eye_mask', 'right_eye_mask', 'ldms', 'ldms_3d', 'cam_ind', 'world_view_transform', 'projection_matrix', 'full_proj_transform', 'camera_center']
NK = ['code', 'intrinsics', "extrinsics", 'pitchyaw', 'head_pose', 'pose', 'scale', 'iden_code', 'expr_code']


def prep(ds, i, iden_off=None, expr_off=None):
    ds.index_fix = None; d = default_collate([ds[i]])
    for k in CK: d[k] = d[k].to(dev).float() if d[k].is_floating_point() else d[k].to(dev)
    for k in NK:
        d['nl3dmm_para_dict'][k] = d['nl3dmm_para_dict'][k].to(dev).float()
        if k in ("intrinsics", "extrinsics"): d['nl3dmm_para_dict'][k] = d['nl3dmm_para_dict'][k].unsqueeze(0)
    nl = d['nl3dmm_para_dict']; z = lambda n: torch.zeros(1, n, device=dev)
    io = z(80) if iden_off is None else iden_off; eo = z(64) if expr_off is None else expr_off
    nl['shape_code'] = torch.cat([nl['expr_code'] + eo, nl['iden_code'] + io], -1).float()
    d["opt_code_dict"] = {"iden": io, "expr": eo}; d["opt_cam_dict"] = None
    return d


def render(net, d, py=None, full=False):
    if py is not None: d["nl3dmm_para_dict"]["pitchyaw"] = torch.tensor([py], dtype=torch.float32, device=dev)
    return net(d, full_pipe=full)


def img_np(t): return (t[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def mpsnr(a, b, m):  # masked PSNR on uint8 RGB
    m = m > 127; e = ((a.astype(np.float32) - b.astype(np.float32)) ** 2)[m].mean(); return 10 * math.log10(255 ** 2 / max(e, 1e-6))


NETS = {}
INV_ITERS = int(os.environ.get("INV_ITERS", "0")); TEST_INV = int(os.environ.get("TEST_INV", "0"))   # attempt 1 (inversion) absorbed lighting into the codes -> off
FT_LR = float(os.environ.get("FT_LR", "2e-5"))
import lpips
LP = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
for p_ in LP.parameters(): p_.requires_grad_(False)


def gt_masked(d): m = d["face_mask"]; return d["image"] * m + (1 - m), m


def light_loss(net, d, io, eo):
    """inversion loss: masked L1 + LPIPS on the final image, extra weight on the eyes, code prior."""
    nl = d['nl3dmm_para_dict']; nl['shape_code'] = torch.cat([nl['expr_code'] + eo, nl['iden_code'] + io], -1)
    out = net(d, full_pipe=False)['total_render_dict']["merge_img_pro"]; gt, m = gt_masked(d)
    eye = ((d["left_eye_mask"] + d["right_eye_mask"]) > .5).float()
    eye = F.max_pool2d(eye, 31, 1, 15)   # eye region incl. lids
    l1 = (out - gt).abs().mean() + 4 * ((out - gt).abs() * eye).sum() / (3 * eye.sum() + 1)
    return l1 + LP(out * 2 - 1, gt * 2 - 1).mean() + 1e-3 * (io ** 2).mean() + .05 * (eo ** 2).mean()


def frozen(net):
    for p_ in net.parameters(): p_.requires_grad_(False)
    return net.eval()


@step("B1_inversion")
def _():
    """frozen pretrained net: shared identity offset + per-frame expression offsets."""
    ds = mk_ds(MINE); n = len(HEAD["keep"]); tr = [i for i in range(n) if not is_test(HEAD["keep"][i])]
    base = frozen(new_net()); NETS["base"] = base; NETS["ds"] = ds; NETS["tr"] = tr
    io = torch.zeros(1, 80, device=dev, requires_grad=True); eo = torch.zeros(n, 64, device=dev, requires_grad=True)
    optim = torch.optim.Adam([{"params": [io], "lr": 3e-2}, {"params": [eo], "lr": 3e-2}])
    cache = {i: prep(ds, i) for i in tr}; NETS["cache"] = cache; rng = np.random.default_rng(0); t = time.time(); h = []
    for it in range(INV_ITERS):
        i = int(rng.choice(tr)); d = dict(cache[i]); d['nl3dmm_para_dict'] = dict(d['nl3dmm_para_dict'])
        L = light_loss(base, d, io, eo[i:i + 1]); optim.zero_grad(); L.backward(); optim.step(); h.append(L.item())
        if it % 200 == 0 or it == INV_ITERS - 1: log(f"inv it {it} loss {np.mean(h[-200:]):.4f} {(time.time() - t) / (it + 1):.2f}s/it")
    NETS["io"] = io.detach(); NETS["eo"] = eo.detach()
    RES["inversion"] = dict(iters=INV_ITERS, s_per_it=(time.time() - t) / max(1, INV_ITERS), iden_off_norm=float(io.norm()))


@step("B2_finetune")
def _():
    ds, tr, cache = NETS["ds"], NETS["tr"], NETS["cache"]; n = len(HEAD["keep"])
    net = new_net(); net.train()
    io = NETS["io"].clone().requires_grad_(True); eo = NETS["eo"].clone().requires_grad_(True)
    groups = [{"params": [io], "lr": 1e-3}, {"params": [eo], "lr": 1e-3}] + net.get_optimization_group(FT_LR)
    optim = torch.optim.Adam(groups)
    lossf = GazeNeRFLoss(gaze_loss_importance=opt.gaze_loss_importance, eye_loss_importance=opt.eye_loss_importance, face_loss_importance=opt.face_loss_importance,
                         vgg_importance=opt.vgg_importance, use_vgg_loss=True, use_ssim_loss=True, use_l1_loss=True,
                         use_angular_loss=True, use_patch_gan_loss=False, vgg_loss_begin=0, angular_loss_begin=0, device=dev)
    rng = np.random.default_rng(1); t = time.time(); h = []
    for it in range(FT_ITERS):
        i = int(rng.choice(tr)); d = dict(cache[i]); d['nl3dmm_para_dict'] = dict(d['nl3dmm_para_dict'])
        nl = d['nl3dmm_para_dict']; e_ = eo[i:i + 1]
        nl['shape_code'] = torch.cat([nl['expr_code'] + e_, nl['iden_code'] + io], -1); d["opt_code_dict"] = {"iden": io, "expr": e_}
        d = net(d); L = lossf.calc_total_loss(d, epoch=10, batch_num=it)
        optim.zero_grad(); L["total_loss"].backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); optim.step(); h.append(float(L["total_loss"]))
        if it % 200 == 0 or it == FT_ITERS - 1: log(f"ft it {it} loss {np.mean(h[-200:]):.4f} {(time.time() - t) / (it + 1):.2f}s/it mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB")
    NETS["ft"] = frozen(net); NETS["io_ft"] = io.detach()
    RES["finetune"] = dict(iters=FT_ITERS, lr=FT_LR, s_per_it=(time.time() - t) / max(1, FT_ITERS))


# ------------------------------------------------------------------ C. evaluate on held-out frames
def cam_look_target(d):
    v = d["ldms_3d"][0, 36:48].mean(0).cpu().numpy().astype(np.float64) @ RW.T + TW
    pose = d["nl3dmm_para_dict"]["pose"][0, :3].cpu().numpy(); g = -v / np.linalg.norm(v)
    return vec2py_gn(head_rot(pose, HEAD["D"]).T @ g), vec2py_eth(g, HEAD["sy"])


def lab(im, s):
    im = cv2.resize(np.ascontiguousarray(im), (256, 256)); cv2.putText(im, s, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 0, 0), 1); return im


def set_code(d, io, eo):
    nl = d['nl3dmm_para_dict']; nl['shape_code'] = torch.cat([nl['expr_code'] + eo, nl['iden_code'] + io], -1).float(); return d


def sharp(img, box):  # variance of Laplacian in the eye box
    y0, y1, x0, x1 = box; g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY); return float(cv2.Laplacian(g, cv2.CV_64F).var())


def eye_box(d):
    e = ((d["left_eye_mask"] + d["right_eye_mask"])[0, 0] > .5).cpu().numpy(); ys, xs = np.where(e)
    if len(ys) == 0: return 150, 330, 80, 432
    return max(0, ys.min() - 30), min(512, ys.max() + 30), max(0, xs.min() - 30), min(512, xs.max() + 30)


def closed_loop(net, d):
    py, tgt = cam_look_target(d); py = np.asarray(py, np.float64)
    f_ = lambda p: est(render(net, d, list(map(float, p)))['total_render_dict']["merge_img_pro"])[0].cpu().numpy().astype(np.float64)
    g0 = f_(py); e0 = float(np.degrees(np.linalg.norm(g0 - tgt))); h = .05
    J = np.stack([(f_(py + h * e) - g0) / h for e in np.eye(2)], 1); g = g0
    for _ in range(3):
        if np.degrees(np.linalg.norm(g - tgt)) < 1.5: break
        py = py - np.clip(np.linalg.lstsq(J, g - tgt, rcond=None)[0], -.3, .3); g = f_(py)
    img_t = render(net, d, list(map(float, py)))['total_render_dict']["merge_img_pro"]
    return img_t, e0, float(np.degrees(np.linalg.norm(g - tgt))), py


EVAL = {}


@step("C_eval")
def _():
    ds = NETS["ds"]; base = NETS["base"]; ft = NETS.get("ft"); n = len(HEAD["keep"])
    test = [j for j in range(n) if is_test(HEAD["keep"][j])]; rows = []; st = {}; RAW = {}
    add = lambda k, v: st.setdefault(k, []).append(v)
    have_auth = os.path.exists(f"{W}/data/MPIIFaceGaze/mpii_subject0000.h5") and SUBJ == "p00"
    ds_a = mk_ds(f"{W}/data/MPIIFaceGaze") if have_auth else None
    for j in test:
        fi = int(HEAD["keep"][j]); d0 = prep(ds, j)
        # per-frame expression inversion, identity fixed, frozen base net
        eo = torch.zeros(1, 64, device=dev, requires_grad=True); o = torch.optim.Adam([eo], lr=3e-2)
        for _ in range(TEST_INV):
            d = dict(d0); d['nl3dmm_para_dict'] = dict(d0['nl3dmm_para_dict']); L = light_loss(base, d, NETS["io"], eo); o.zero_grad(); L.backward(); o.step()
        eo = eo.detach()
        with torch.no_grad():
            gtm, m = gt_masked(d0); gt = img_np(d0["image"]); gtm_np = img_np(gtm); box = eye_box(d0)
            outs = {}
            if have_auth: outs["authors_fit"] = render(base, prep(ds_a, fi))['total_render_dict']["merge_img_pro"]
            outs["inv"] = render(base, set_code(prep(ds, j), NETS["io"], eo))['total_render_dict']["merge_img_pro"]
            if ft is not None: outs["inv_ft"] = render(ft, set_code(prep(ds, j), NETS["io_ft"], eo))['total_render_dict']["merge_img_pro"]
            g_real = est(d0["image"])[0].cpu().numpy(); add("sharp_gt", sharp(gtm_np, box))
            for k, v in outs.items():
                add(f"lpips_{k}", float(LP(v * 2 - 1, gtm * 2 - 1).mean())); add(f"sharp_{k}", sharp(img_np(v), box))
                add(f"est_vs_real_deg_{k}", float(np.degrees(np.linalg.norm(est(v)[0].cpu().numpy() - g_real))))
        row = [lab(gt, f"real f{fi}")] + [lab(img_np(v), k) for k, v in outs.items()]; eyes = [gt[box[0]:box[1], box[2]:box[3]]] + [img_np(v)[box[0]:box[1], box[2]:box[3]] for v in outs.values()]
        for k, net, io in (("inv", base, NETS["io"]),) + ((("inv_ft", ft, NETS["io_ft"]),) if ft is not None else ()):
            d = set_code(prep(ds, j), io, eo)
            with torch.no_grad(): img_t, e0, e1, py = closed_loop(net, d)
            add(f"cam_err0_{k}", e0); add(f"cam_err_{k}", e1); ci = img_np(img_t)
            if ICHK is not None: add(f"indep_cam_deg_{k}", ICHK(ci, d))
            RAW.setdefault(f"cam_{k}", []).append(ci); row.append(lab(ci, f"{k} cam-look {e1:.1f}d")); eyes.append(ci[box[0]:box[1], box[2]:box[3]])
        for k, v in [("real", gt)] + [(k, img_np(v)) for k, v in outs.items()]: RAW.setdefault(k, []).append(v)
        RAW.setdefault("frame", []).append(fi)
        rows.append(np.concatenate(row, 1)); cv2.imwrite(f"{OUT}/test_f{fi:03d}.png", cv2.cvtColor(rows[-1], cv2.COLOR_RGB2BGR))
        hh = min(e.shape[0] for e in eyes); cv2.imwrite(f"{OUT}/eyes_f{fi:03d}.png", cv2.cvtColor(np.concatenate([e[:hh] for e in eyes], 0), cv2.COLOR_RGB2BGR))
    np.savez_compressed(f"{OUT}/test_raw512.npz", **{k: np.stack(v) for k, v in RAW.items()})
    cv2.imwrite(f"{OUT}/test_grid_first6.png", cv2.cvtColor(np.concatenate(rows[:6], 0), cv2.COLOR_RGB2BGR))
    RES["eval"] = {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), max=float(np.max(v))) for k, v in st.items()}; RES["eval"]["n_test"] = len(test)
    for k, v in RES["eval"].items(): log("eval", k, v)


save(); log("DONE total", round(time.time() - T0, 1), "s")
