# EyeLock: GazeGaussian (ICCV 2025) smoke test as an offline teacher.
# Installs GazeGaussian on a stock Kaggle GPU image (no conda env), loads the public
# pretrained checkpoint, and renders gaze redirection on a few frames of ONE public
# ETH-XGaze test subject from the authors' Hugging Face repo. No personal data.
# Personal non-commercial research use only; outputs are never published.
import os, sys, time, json, subprocess, types, traceback, glob

OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
W = "/tmp/gg"; os.makedirs(W, exist_ok=True)
T0 = time.time(); TIM = {}
LOG = open(f"{OUT}/log.txt", "a")


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def sh(cmd, cwd=None, env=None):
    t = time.time(); r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, env=env)
    log(f"$ {cmd[:140]}  -> rc={r.returncode} in {time.time() - t:.0f}s")
    if r.returncode: log((r.stdout + r.stderr)[-4000:]); raise RuntimeError(f"failed: {cmd[:80]}")
    return r.stdout


def step(name):
    def deco(f):
        t = time.time(); log(f"=== {name}")
        try: return f()
        finally: TIM[name] = round(time.time() - t, 1); json.dump(TIM, open(f"{OUT}/timing.json", "w"), indent=1)
    return deco


# ------------------------------------------------------------------ 1. environment
@step("env")
def _():
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    log(sh("nvcc --version | tail -2; python -c 'import torch,sys;print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'"))


REPO = f"{W}/GazeGaussian"; P3D = f"{W}/pytorch3d"


@step("clone+pip")
def _():
    sh(f"git clone --depth 1 https://github.com/ucwxb/GazeGaussian.git {REPO}")
    sh(f"git clone --depth 1 https://github.com/facebookresearch/pytorch3d.git {P3D}")   # pure-python transforms only
    sh("pip install -q einops plyfile remotezip")


@step("build_cuda_ext")
def _():
    import torch
    cc = torch.cuda.get_device_capability(0)
    env = dict(os.environ, TORCH_CUDA_ARCH_LIST=f"{cc[0]}.{cc[1]}", MAX_JOBS="4")
    for h in glob.glob(f"{REPO}/submodules/diff-gaussian-rasterization/cuda_rasterizer/*.h"):   # gcc>=11 needs <cstdint>
        s = open(h).read()
        if "<cstdint>" not in s: open(h, "w").write("#include <cstdint>\n" + s)
    sh("pip install --no-build-isolation -q ./submodules/diff-gaussian-rasterization", cwd=REPO, env=env)
    sh("pip install --no-build-isolation -q ./submodules/simple-knn", cwd=REPO, env=env)


@step("download")
def _():
    from remotezip import RemoteZip
    HF = "https://huggingface.co/ucwxb/GazeGaussian/resolve/main"
    os.makedirs(f"{REPO}/checkpoint", exist_ok=True); os.makedirs(f"{W}/data", exist_ok=True)
    sh(f"wget -q -O {REPO}/checkpoint/gazegaussian_ckp.pth {HF}/gazegaussian_ckp.pth")
    with RemoteZip(f"{HF}/ETH-XGaze_test.zip") as z: z.extract("ETH-XGaze_test/xgaze_subject0012.h5", f"{W}/data")
    log(sh(f"ls -la {REPO}/checkpoint {W}/data/ETH-XGaze_test"))


# ------------------------------------------------------------------ 2. shims (no pytorch3d/kaolin compile)
import numpy as np
if not hasattr(np, "int"): np.int = int
import torch
sys.modules["kaolin"] = types.ModuleType("kaolin")          # only used by the mesh-head path, not by gaussian rendering
sys.path.insert(0, P3D)
import pytorch3d.transforms as p3t
if not hasattr(p3t, "so3_exponential_map"): p3t.so3_exponential_map = p3t.so3_exp_map
from collections import namedtuple
_KNN = namedtuple("KNN", "dists idx knn")


def knn_points(p1, p2, K=1, return_nn=False, **kw):
    d = torch.cdist(p1.float(), p2.float()) ** 2
    dists, idx = d.topk(K, dim=-1, largest=False)
    return _KNN(dists, idx, knn_gather(p2, idx) if return_nn else None)


def knn_gather(x, idx, lengths=None):
    B, N, K = idx.shape
    return torch.gather(x.unsqueeze(1).expand(B, N, x.shape[1], x.shape[2]), 2, idx.unsqueeze(-1).expand(B, N, K, x.shape[2]))


ops = types.ModuleType("pytorch3d.ops"); knn = types.ModuleType("pytorch3d.ops.knn")
knn.knn_points = ops.knn_points = knn_points; knn.knn_gather = ops.knn_gather = knn_gather
sys.modules["pytorch3d.ops"] = ops; sys.modules["pytorch3d.ops.knn"] = knn
os.chdir(REPO); sys.path.insert(0, REPO)

# ------------------------------------------------------------------ 3. model + data
from configs.gazegaussian_options import BaseOptions
from models.gaze_gaussian import GazeGaussianNet
from dataloader.eth_xgaze import GazeDataset, trans
from torch.utils.data import default_collate
import cv2, h5py

dev = torch.device("cuda")
opt = BaseOptions(); opt.load_gazegaussian_checkpoint = "checkpoint/gazegaussian_ckp.pth"
NET = {}


@step("load_model")
def _():
    sd = torch.load(opt.load_gazegaussian_checkpoint, map_location=dev, weights_only=False)
    log("ckpt keys:", list(sd.keys()), "iden_offset", tuple(sd["iden_offset"].shape))
    NET["net"] = GazeGaussianNet(opt, load_state_dict=sd["gazegaussian"]).to(dev).eval()
    log("params(M):", sum(p.numel() for p in NET["net"].parameters()) / 1e6, "gpu mem GB:", torch.cuda.memory_allocated() / 1e9)


H5 = f"{W}/data/ETH-XGaze_test/xgaze_subject0012.h5"
with h5py.File(H5, "r") as f:
    log("h5 keys:", {k: tuple(f[k].shape) for k in f.keys()})
    NFR = f["face_patch"].shape[0]
ds = GazeDataset(opt, dataset_name="xgaze_", dataset_path=f"{W}/data/ETH-XGaze_test", keys_to_use=["subject0012.h5"], sub_folder="test", transform=trans, is_shuffle=False)
CUDA_KEYS = ['image', 'face_mask', 'left_eye_mask', 'right_eye_mask', 'ldms', 'ldms_3d', 'cam_ind', 'world_view_transform', 'projection_matrix', 'full_proj_transform', 'camera_center']
NL_KEYS = ['code', 'intrinsics', "extrinsics", 'pitchyaw', 'head_pose', 'pose', 'scale', 'iden_code', 'expr_code']


def prep(i):
    d = default_collate([ds[i]])
    for k in CUDA_KEYS: d[k] = d[k].to(dev)
    for k in NL_KEYS:
        d['nl3dmm_para_dict'][k] = d['nl3dmm_para_dict'][k].to(dev)
        if k in ("intrinsics", "extrinsics"): d['nl3dmm_para_dict'][k] = d['nl3dmm_para_dict'][k].unsqueeze(0)
    nl = d['nl3dmm_para_dict']
    nl['shape_code'] = torch.cat([nl['expr_code'], nl['iden_code']], -1).float()
    d["opt_code_dict"] = {"iden": torch.zeros(1, opt.iden_code_dims, device=dev), "expr": torch.zeros(1, opt.expr_code_dims, device=dev)}
    d["opt_cam_dict"] = None
    return d


@torch.no_grad()
def render(d, py):
    d["nl3dmm_para_dict"]["pitchyaw"] = torch.tensor([py], dtype=torch.float32, device=dev)
    torch.cuda.synchronize(); t = time.time()
    img = NET["net"](d, full_pipe=False)['total_render_dict']["merge_img_pro"]
    torch.cuda.synchronize(); dt = time.time() - t
    return (img[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), dt


def lab(im, s):
    im = cv2.resize(np.ascontiguousarray(im), (256, 256)); cv2.putText(im, s, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1); return im


RES = []


@step("render")
def _():
    times = []
    frames = [int(x) for x in np.linspace(0, NFR - 1, 6)]
    for i in frames:
        d = prep(i); nl = d["nl3dmm_para_dict"]
        gt = (d["image"][0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        py0 = nl["pitchyaw"][0].tolist(); hp = nl["head_pose"][0].tolist()
        cands = {"recon(orig gaze)": py0, "py=(0,0) head-frontal": [0.0, 0.0],
                 "py=-headpose": [-hp[0], -hp[1]], "py=+headpose": [hp[0], hp[1]]}
        row = [lab(gt, f"input f{i}")]
        for k, py in cands.items():
            im, dt = render(d, py); times.append(dt); row.append(lab(im, k))
        cv2.imwrite(f"{OUT}/frame{i:04d}.png", cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))
        RES.append(dict(frame=i, pitchyaw_head=py0, head_pose=hp))
        log(f"frame {i}: pitchyaw_head={np.round(py0, 3)} head_pose={np.round(hp, 3)}")
    # gaze sweep grid on the first frame (pitch rows x yaw cols)
    d = prep(frames[0]); rows = []
    for p in (-0.3, 0.0, 0.3):
        rows.append(np.concatenate([lab(render(d, [p, y])[0], f"p{p:+.1f} y{y:+.1f}") for y in (-0.4, -0.2, 0.0, 0.2, 0.4)], 1))
    cv2.imwrite(f"{OUT}/sweep_frame{frames[0]:04d}.png", cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    t = np.array(times[2:]) if len(times) > 3 else np.array(times)
    RES.append(dict(render_ms_mean=float(t.mean() * 1e3), render_ms_p90=float(np.percentile(t, 90) * 1e3), n=len(times),
                    peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9))
    log("render stats:", RES[-1])


json.dump(dict(results=RES, timing=TIM), open(f"{OUT}/result.json", "w"), indent=1)
log("DONE total", round(time.time() - T0, 1), "s")
