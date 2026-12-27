"""EyeLock 'Real pixels' model: predicts a FLOW field + brightness map that moves the user's REAL eye pixels to a new gaze.
Two-eye patch 256x64 in, conditioned on the requested gaze change (d_pitch, d_yaw); trained on same-person pairs (a -> b).
Output is applied to the original high-res pixels at run time (sharp, true colour). Kaggle 2x T4. Personal/non-commercial data.
"""
import os, sys, math, time, json, random, subprocess, zipfile, glob
HOURS = float(os.environ.get("HOURS", "4.5")); W = "/kaggle/working"; T = "/kaggle/temp"; STATE = "/kaggle/temp/state.pt"; CHUNK_MIN = 40; import resource; os.makedirs(T, exist_ok=True)
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
if not os.path.exists(f"{T}/MPIIFaceGaze.zip"): sh(f"wget -q -O {T}/MPIIFaceGaze.zip http://datasets.d2.mpi-inf.mpg.de/MPIIGaze/MPIIFaceGaze.zip")
if not os.path.exists(f"{T}/sup.h5"): sh(f"wget -q -O {T}/sup.h5 https://files.ait.ethz.ch/projects/faze/preprocessing/MPIIFaceGaze_supplementary.h5")
if not os.path.exists(f"{T}/sfm.npy"): sh(f"wget -q -O {T}/sfm.npy https://raw.githubusercontent.com/swook/faze_preprocess/master/sfm_face_coordinates.npy")
if not os.path.isdir(f"{T}/MPIIFaceGaze"): zipfile.ZipFile(f"{T}/MPIIFaceGaze.zip").extractall(T)
import numpy as np, cv2, h5py, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
torch.manual_seed(0); np.random.seed(0); random.seed(0)

FACE3D = np.load(f"{T}/sfm.npy")
def pitchyaw(v):
    v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])], np.float32)
def one(a):
    fname, cam, dist, hp, tgt = a
    img = cv2.imread(f"{T}/MPIIFaceGaze/{fname}")
    if img is None: return None
    fx, fy, cx, cy = cam; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]); img = cv2.undistort(img, K, dist)[:, :, ::-1]
    Rh, _ = cv2.Rodrigues(hp[:3].reshape(3, 1)); lm = (Rh @ FACE3D.T).T + hp[3:].reshape(1, 3); g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
    fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right); R = np.stack([right, down, fwd])
    patch = cv2.warpPerspective(np.ascontiguousarray(img), np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ R @ np.linalg.inv(K), (256, 64))
    g = tgt - g_o; g /= np.linalg.norm(g); hm = R @ Rh
    return patch.astype(np.uint8), pitchyaw(-(R @ g)), np.array([math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])], np.float32)
DATA = {}
if os.path.exists(f'{T}/patches.npz'):
    z = np.load(f'{T}/patches.npz'); DATA = {k[:-2]: (z[k], z[k[:-2] + '_y']) for k in z.files if k.endswith('_x')}
else:
  sup = h5py.File(f"{T}/sup.h5", "r")
  with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
      for pid in sorted(sup.keys()):
          g = sup[pid]; r = [x for x in ex.map(one, [(g["file_name"][i].decode(), g["camera_parameters"][i], g["distortion_parameters"][i], g["head_pose"][i], g["3d_gaze_target"][i]) for i in range(g["file_name"].shape[0])], chunksize=64) if x is not None]
          DATA[pid] = (np.stack([x[0] for x in r]), np.stack([np.concatenate([x[1], x[2]]) for x in r])); print(pid, len(r), flush=True)
  np.savez(f'{T}/patches.npz', **{f'{k}_x': v[0] for k, v in DATA.items()}, **{f'{k}_y': v[1] for k, v in DATA.items()})
ME = []
for f in glob.glob("/kaggle/input/**/mydots.npz", recursive=True):
    z = np.load(f, allow_pickle=True)
    for k in z.files:
        if k.endswith("_y"):
            gk = k[:-2]; DATA[gk] = (np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for b in z[gk + "_jpg"]]), z[k]); ME.append(gk)
VAL = ["p13", "p14"]; TRAIN = [p for p in DATA if p not in VAL and p not in ME]

def pair(pids):
    """same person, similar head pose (<4 deg), different gaze: pure eye motion is what a warp can model"""
    p = random.choice(ME) if (ME and pids is TRAIN and random.random() < .3) else random.choice(pids); X, Y = DATA[p]
    for _ in range(20):
        i, j = np.random.randint(len(X), size=2)
        if np.abs(Y[i, 2:] - Y[j, 2:]).max() < math.radians(4) and np.abs(Y[i, :2] - Y[j, :2]).max() < math.radians(25): break
    return X[i], X[j], Y[j, :2] - Y[i, :2]
def batch(pids, n):
    A, B, D = zip(*[pair(pids) for _ in range(n)])
    t = lambda v, s: torch.from_numpy(np.stack(v).astype(np.float32) * s).cuda()
    return t(A, 1 / 255).permute(0, 3, 1, 2), t(B, 1 / 255).permute(0, 3, 1, 2), t(D, 180 / math.pi)  # delta in degrees

class FiLMBlock(nn.Module):
    def __init__(s, cin, cout):
        super().__init__(); s.c1 = nn.Conv2d(cin, cout, 3, padding=1); s.c2 = nn.Conv2d(cout, cout, 3, padding=1); s.g = nn.GroupNorm(8, cout); s.film = nn.Linear(16, 2 * cout)
    def forward(s, x, z):
        x = F.silu(s.c1(x)); gb = s.film(z)[:, :, None, None]; g, b = gb.chunk(2, 1)
        return F.silu(s.g(s.c2(x)) * (1 + g) + b)
class WarpNet(nn.Module):  # ~1.3M params, U-Net with FiLM conditioning on the gaze change
    def __init__(s):
        super().__init__(); s.emb = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 16))
        ch = [32, 64, 96, 128]; s.down = nn.ModuleList(); c = 3
        for k in ch: s.down.append(FiLMBlock(c, k)); c = k
        s.up = nn.ModuleList([FiLMBlock(ch[i] + ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        s.head = nn.Conv2d(ch[0], 3, 3, padding=1); nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)
    def forward(s, x, d):
        z = s.emb(d / 20); skips = []
        for i, b in enumerate(s.down):
            x = b(x, z); skips.append(x)
            if i < len(s.down) - 1: x = F.avg_pool2d(x, 2)
        for b, sk in zip(s.up, reversed(skips[:-1])):
            x = F.interpolate(x, size=sk.shape[-2:], mode="bilinear", align_corners=False); x = b(torch.cat([x, sk], 1), z)
        o = s.head(x); return torch.tanh(o[:, :2]) * .25, torch.tanh(o[:, 2:3]) * .5   # flow (fraction of patch), brightness
def apply(img, flow, bright):
    n, _, h, w = img.shape; yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=img.device), torch.linspace(-1, 1, w, device=img.device), indexing="ij")
    grid = torch.stack([xx, yy], -1)[None] + flow.permute(0, 2, 3, 1) * 2
    return (F.grid_sample(img, grid, align_corners=True, padding_mode="border") + bright).clamp(0, 1)

net = nn.DataParallel(WarpNet().cuda()); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); scaler = torch.cuda.amp.GradScaler()
print("params", sum(p.numel() for p in net.parameters()) / 1e6, "M", flush=True)
t0, it, best, log = time.time(), 0, 1e9, []; done_h = 0.
if os.path.exists(STATE):
    st = torch.load(STATE, map_location="cpu", weights_only=False); net.module.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
    it, best, log, done_h = st["it"], st["best"], st["log"], st["done_h"]; print(f"resumed at it {it}", flush=True)
t0 = time.time() - done_h * 3600; chunk_start = time.time()
def step(a, b, d):
    flow, br = net(a, d); out = apply(a, flow, br)
    smooth = (flow[:, :, 1:] - flow[:, :, :-1]).abs().mean() + (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
    l1 = F.l1_loss(out, b); ident = F.l1_loss(apply(a, *net(a, torch.zeros_like(d))), a)
    return l1 + .05 * smooth + .5 * ident + .02 * br.abs().mean(), l1.item()
while time.time() - t0 < HOURS * 3600:
    if time.time() - chunk_start > CHUNK_MIN * 60:
        torch.save(dict(net=net.module.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), it=it, best=best, log=log, done_h=(time.time() - t0) / 3600), STATE + ".tmp"); os.replace(STATE + ".tmp", STATE)
        print(f"chunk end at it {it}, rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB", flush=True); sys.exit(3)
    net.train(); a, b, d = batch(TRAIN, 128)
    for g_ in opt.param_groups: g_["lr"] = 3e-4 * 0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / (HOURS * 3600))))
    with torch.autocast("cuda", dtype=torch.float16): loss, l1 = step(a, b, d)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); it += 1
    if it % 500 == 0:
        net.eval()
        with torch.no_grad(): v = float(np.mean([step(*batch(VAL, 128))[1] for _ in range(8)]))
        log.append(dict(it=it, h=(time.time() - t0) / 3600, train_l1=l1, val_l1=v)); json.dump(log, open(f"{W}/warp_log.json", "w"))
        print(f"it {it} h {(time.time()-t0)/3600:.2f} train {l1:.4f} VAL {v:.4f}", flush=True)
        if v < best: best = v; torch.save(net.module.state_dict(), f"{W}/warp_best.pt")
torch.save(net.module.state_dict(), f"{W}/warp_last.pt"); print("done", it, best)
