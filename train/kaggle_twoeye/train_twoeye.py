"""EyeLock two-eye redirection model: fine-tune public ST-ED (128x128 face) into a 256x64 TWO-EYE model.

Runs on Kaggle (2x T4). Downloads everything itself:
  - MPIIFaceGaze (CC BY-NC-SA, MPI) + FAZE supplementary labels (ETH)  -> FAZE-normalised 256x64 two-eye patches
  - ST-ED code + pretrained weights (GPL / NVIDIA NC parts)             -> weights load unchanged (bottleneck 2x2 -> 1x4)
Personal / non-commercial research use.
"""
import os, sys, math, time, json, random, subprocess, zipfile
SEED = int(os.environ.get("SEED", "0")); RUN = os.environ.get("RUN", f"seed{SEED}")
HOURS = float(os.environ.get("HOURS", "5.0")); ME_P = float(os.environ.get("ME_P", "0.3"))
W = "/kaggle/working"; T = "/kaggle/temp"; os.makedirs(T, exist_ok=True)
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)

sh("pip -q install lpips gdown h5py")
if not os.path.isdir(f"{T}/STED-gaze"): sh(f"git clone -q --depth 1 https://github.com/zhengyuf/STED-gaze.git {T}/STED-gaze")
if not os.path.exists(f"{T}/sted.pt"): sh(f"gdown -q 1PGb1GKy31WE692rvk_iBYQdeO_OK9BRi -O {T}/sted.pt")
if not os.path.exists(f"{T}/MPIIFaceGaze.zip"): sh(f"wget -q -O {T}/MPIIFaceGaze.zip http://datasets.d2.mpi-inf.mpg.de/MPIIGaze/MPIIFaceGaze.zip")
if not os.path.exists(f"{T}/sup.h5"): sh(f"wget -q -O {T}/sup.h5 https://files.ait.ethz.ch/projects/faze/preprocessing/MPIIFaceGaze_supplementary.h5")
if not os.path.exists(f"{T}/sfm.npy"): sh(f"wget -q -O {T}/sfm.npy https://raw.githubusercontent.com/swook/faze_preprocess/master/sfm_face_coordinates.npy")
if not os.path.isdir(f"{T}/MPIIFaceGaze"): zipfile.ZipFile(f"{T}/MPIIFaceGaze.zip").extractall(T)

import numpy as np, cv2, h5py, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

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
VAL = ["p13", "p14"]; TRAIN = [p for p in DATA if p not in VAL and p not in ME]

def prep(x):  # ST-ED preprocessing: equalise luma, RGB in [-1, 1]
    y = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
    return (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)

def batch(pids, n):
    A, B, LA, LB = [], [], [], []
    for _ in range(n):
        p = random.choice(ME) if (ME and pids is TRAIN and random.random() < ME_P) else random.choice(pids)
        X, Y = DATA[p]; i, j = np.random.randint(len(X), size=2)
        a, b = X[i], X[j]
        if random.random() < .5:  # colour / brightness jitter applied identically to the pair
            gain = np.random.uniform(.8, 1.2, 3); a = np.clip(a * gain, 0, 255).astype(np.uint8); b = np.clip(b * gain, 0, 255).astype(np.uint8)
        A.append(prep(a)); B.append(prep(b)); LA.append(Y[i]); LB.append(Y[j])
    t = lambda v: torch.from_numpy(np.stack(v)).cuda(non_blocking=True)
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
enc, dec = nn.DataParallel(enc.cuda()), nn.DataParallel(dec.cuda())
lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
for q in lp.parameters(): q.requires_grad = False

def rot2d(pl, inverse=False):
    c, s = torch.cos(pl), torch.sin(pl); o, z = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0])
    m1 = torch.stack([o, z, z, z, c[:, 0], -s[:, 0], z, s[:, 0], c[:, 0]], 1).view(-1, 3, 3)
    m2 = torch.stack([c[:, 1], z, s[:, 1], z, o, z, -s[:, 1], z, c[:, 1]], 1).view(-1, 3, 3)
    m = m2 @ m1; return m.transpose(1, 2) if inverse else m

def redirect(pls, embs, gaze, head):
    e = list(embs)
    e[-1] = rot2d(gaze) @ (rot2d(pls[-1], True) @ e[-1])
    e[-2] = rot2d(head) @ (rot2d(pls[-2], True) @ e[-2])
    return e

def step(a, b, la, lb, train=True):
    pa, ea = enc(a); pb, eb = enc(b)
    lbl = F.l1_loss(pa[-1], la[:, :2]) + F.l1_loss(pa[-2], la[:, 2:]) + F.l1_loss(pb[-1], lb[:, :2]) + F.l1_loss(pb[-2], lb[:, 2:])
    rec = dec(ea); bh = dec(redirect(pa, ea, lb[:, :2], lb[:, 2:]))
    # embedding consistency: a and b of the same person must agree once both are rotated to canonical gaze/head
    ca = redirect(pa, ea, torch.zeros_like(la[:, :2]), torch.zeros_like(la[:, 2:])); cb = redirect(pb, eb, torch.zeros_like(lb[:, :2]), torch.zeros_like(lb[:, 2:]))
    cons = sum(F.l1_loss(x, y) for x, y in zip(ca[1:], cb[1:])) / (len(ca) - 1)
    l1r, l1b = F.l1_loss(rec, a), F.l1_loss(bh, b)
    lpb = lp(bh.float(), b.float()).mean()
    loss = 2 * l1b + l1r + lpb + .5 * lbl + .5 * cons
    return loss, dict(l1_redirect=l1b.item(), lpips_redirect=lpb.item(), l1_rec=l1r.item(), label=lbl.item(), cons=cons.item())

params = list(enc.parameters()) + list(dec.parameters())
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4); scaler = torch.cuda.amp.GradScaler()
BS, t0, it, best = 64, time.time(), 0, 1e9; log = []
def save(tag):
    torch.save({"encoder": enc.module.state_dict(), "decoder": dec.module.state_dict(), "bottleneck": [1, 4], "it": it, "seed": SEED}, f"{W}/{RUN}_{tag}.pt")
while time.time() - t0 < HOURS * 3600:
    enc.train(); dec.train(); a, b, la, lb = batch(TRAIN, BS)
    for g_ in opt.param_groups: g_["lr"] = 1e-4 * min(1, (it + 1) / 500) * (0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / (HOURS * 3600)))))
    with torch.autocast("cuda", dtype=torch.float16):
        loss, m = step(a, b, la, lb)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 5.0); scaler.step(opt); scaler.update(); it += 1
    if it % 500 == 0:
        enc.eval(); dec.eval(); vm = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(8): vm.append(step(*batch(VAL, BS), train=False)[1])
        v = {k: float(np.mean([x[k] for x in vm])) for k in vm[0]}; score = v["l1_redirect"] + v["lpips_redirect"]
        log.append(dict(it=it, hours=(time.time() - t0) / 3600, train=m, val=v)); json.dump(log, open(f"{W}/{RUN}_log.json", "w"))
        print(f"it {it} h {(time.time()-t0)/3600:.2f} train {m['l1_redirect']:.4f}/{m['lpips_redirect']:.4f} VAL {v['l1_redirect']:.4f}/{v['lpips_redirect']:.4f} label {v['label']:.4f}", flush=True)
        if score < best: best = score; save("best")
        if it % 5000 == 0: save("last")
save("last"); print("done", it, "best", best)
