"""EyeLock gaze estimator on two-eye patches (256x64): ResNet18 (ImageNet init) -> (pitch, yaw), trained on MPIIFaceGaze +
the user's own recordings. Gives the pipeline a precise, stable 'where am I looking' signal. Kaggle 2x T4. Personal use.
"""
import os, sys, math, time, json, random, subprocess, zipfile, glob
HOURS = float(os.environ.get("HOURS", "3.0")); W = "/kaggle/working"; T = "/kaggle/temp"; STATE = "/kaggle/temp/state.pt"; CHUNK_MIN = 40; import resource; os.makedirs(T, exist_ok=True)
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
if not os.path.exists(f"{T}/MPIIFaceGaze.zip"): sh(f"wget -q -O {T}/MPIIFaceGaze.zip http://datasets.d2.mpi-inf.mpg.de/MPIIGaze/MPIIFaceGaze.zip")
if not os.path.exists(f"{T}/sup.h5"): sh(f"wget -q -O {T}/sup.h5 https://files.ait.ethz.ch/projects/faze/preprocessing/MPIIFaceGaze_supplementary.h5")
if not os.path.exists(f"{T}/sfm.npy"): sh(f"wget -q -O {T}/sfm.npy https://raw.githubusercontent.com/swook/faze_preprocess/master/sfm_face_coordinates.npy")
if not os.path.isdir(f"{T}/MPIIFaceGaze"): zipfile.ZipFile(f"{T}/MPIIFaceGaze.zip").extractall(T)
import numpy as np, cv2, h5py, torch, torch.nn as nn, torch.nn.functional as F, torchvision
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
    g = tgt - g_o; g /= np.linalg.norm(g); return patch.astype(np.uint8), pitchyaw(-(R @ g))
DATA = {}
if os.path.exists(f'{T}/patches.npz'):
    z = np.load(f'{T}/patches.npz'); DATA = {k[:-2]: (z[k], z[k[:-2] + '_y']) for k in z.files if k.endswith('_x')}
else:
  sup = h5py.File(f"{T}/sup.h5", "r")
  with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
      for pid in sorted(sup.keys()):
          g = sup[pid]; r = [x for x in ex.map(one, [(g["file_name"][i].decode(), g["camera_parameters"][i], g["distortion_parameters"][i], g["head_pose"][i], g["3d_gaze_target"][i]) for i in range(g["file_name"].shape[0])], chunksize=64) if x is not None]
          DATA[pid] = (np.stack([x[0] for x in r]), np.stack([x[1] for x in r])); print(pid, len(r), flush=True)
  np.savez(f'{T}/patches.npz', **{f'{k}_x': v[0] for k, v in DATA.items()}, **{f'{k}_y': v[1] for k, v in DATA.items()})
ME = []
for f in glob.glob("/kaggle/input/**/mydots.npz", recursive=True):
    z = np.load(f, allow_pickle=True)
    for k in z.files:
        if k.endswith("_y"):
            gk = k[:-2]; X = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for b in z[gk + "_jpg"]])
            n = len(X); cut = int(n * .85); DATA[gk] = (X[:cut], z[k][:cut, :2]); DATA[gk + "_val"] = (X[cut:], z[k][cut:, :2]); ME.append(gk)
VAL = ["p13", "p14"]; MEVAL = [m + "_val" for m in ME]; TRAIN = [p for p in DATA if p not in VAL and p not in MEVAL and p not in ME]
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
def batch(pids, n, aug=True):
    X, Y = [], []
    for _ in range(n):
        p = random.choice(ME) if (ME and aug and random.random() < .35) else random.choice(pids); xs, ys = DATA[p]; i = np.random.randint(len(xs))
        x = xs[i].astype(np.float32) / 255
        if aug: x = np.clip(x * np.random.uniform(.75, 1.25, 3) + np.random.uniform(-.06, .06), 0, 1)
        X.append(((x - MEAN) / STD).transpose(2, 0, 1)); Y.append(ys[i])
    return torch.from_numpy(np.stack(X).astype(np.float32)).cuda(), torch.from_numpy(np.stack(Y).astype(np.float32)).cuda()
m = torchvision.models.resnet18(weights="IMAGENET1K_V1"); m.fc = nn.Linear(512, 2); net = nn.DataParallel(m.cuda())
opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4); scaler = torch.cuda.amp.GradScaler()
def ang(a, b):
    va = torch.stack([torch.cos(a[:, 0]) * torch.sin(a[:, 1]), torch.sin(a[:, 0]), torch.cos(a[:, 0]) * torch.cos(a[:, 1])], 1)
    vb = torch.stack([torch.cos(b[:, 0]) * torch.sin(b[:, 1]), torch.sin(b[:, 0]), torch.cos(b[:, 0]) * torch.cos(b[:, 1])], 1)
    return torch.rad2deg(torch.acos((F.normalize(va, dim=1) * F.normalize(vb, dim=1)).sum(1).clamp(-1 + 1e-6, 1 - 1e-6))).mean()
t0, it, best, log = time.time(), 0, 1e9, []; done_h = 0.
if os.path.exists(STATE):
    st = torch.load(STATE, map_location="cpu", weights_only=False); net.module.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
    it, best, log, done_h = st["it"], st["best"], st["log"], st["done_h"]; print(f"resumed at it {it}", flush=True)
t0 = time.time() - done_h * 3600; chunk_start = time.time()
while time.time() - t0 < HOURS * 3600:
    if time.time() - chunk_start > CHUNK_MIN * 60:
        torch.save(dict(net=net.module.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), it=it, best=best, log=log, done_h=(time.time() - t0) / 3600), STATE + ".tmp"); os.replace(STATE + ".tmp", STATE)
        print(f"chunk end at it {it}, rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB", flush=True); sys.exit(3)
    net.train(); x, y = batch(TRAIN, 128)
    for g_ in opt.param_groups: g_["lr"] = 5e-4 * 0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / (HOURS * 3600))))
    with torch.autocast("cuda", dtype=torch.float16): loss = F.l1_loss(net(x).float(), y)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); it += 1
    if it % 500 == 0:
        net.eval()
        with torch.no_grad():
            vm = float(np.mean([ang(net(a).float(), b).item() for a, b in [batch(VAL, 256, False) for _ in range(4)]]))
            vme = float(np.mean([ang(net(a).float(), b).item() for a, b in [batch(MEVAL, 256, False) for _ in range(2)]])) if MEVAL else 0.
        log.append(dict(it=it, h=(time.time() - t0) / 3600, val_mpii_deg=vm, val_you_deg=vme)); json.dump(log, open(f"{W}/gaze_log.json", "w"))
        print(f"it {it} h {(time.time()-t0)/3600:.2f} VAL held-out people {vm:.2f} deg | VAL you {vme:.2f} deg", flush=True)
        if vm + vme < best: best = vm + vme; torch.save(net.module.state_dict(), f"{W}/gaze_best.pt")
open("/kaggle/temp/DONE", "w").write("ok")
print("done", it, best)
