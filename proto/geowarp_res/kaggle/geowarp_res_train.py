# GeoWarp + residual: training. Kaggle-ready (GPU) and local (MPS/CPU sanity).
#   Kaggle : dataset contains data.npz (from build_data.py) + model.py; outputs go to /kaggle/working/out.
#   local  : .venv/bin/python proto/geowarp_res/train.py --data logs/geowarp_res/data.npz --steps 300 --out logs/geowarp_res/sanity
# Losses (no judge anywhere; checkpoint = lowest masked val loss on held-out LP + self-sup samples):
#   LP pairs (kind 0)   : L1 on Gaussian-blurred images (shape/lid level, sigma 1.5) + 0.25 x full-res L1, inside gate*lmask
#   self-sup (kind 1)   : full-res L1 + blurred L1 inside gate (target = the real camera-look frame)
#   regularisers        : TV(dflow) and |res| (keep the correction small and smooth)
# Every log line also reports the same loss for the identity model (out = GeoWarp), so "ratio < 1" means better than GeoWarp.
import os, sys, glob, json, time, math, argparse
import numpy as np, torch, torch.nn.functional as F

KAGGLE = os.path.exists("/kaggle/input")
here = os.path.dirname(os.path.abspath(__file__))
mp_ = (glob.glob("/kaggle/input/**/model.py", recursive=True) if KAGGLE else []) + [f"{here}/model.py"]
sys.path.insert(0, os.path.dirname(mp_[0]))
from model import GeoRes, n_params

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=(glob.glob("/kaggle/input/**/data.npz", recursive=True) or [""])[0] if KAGGLE else "logs/geowarp_res/data.npz")
ap.add_argument("--out", default="/kaggle/working/out" if KAGGLE else "logs/geowarp_res/run")
ap.add_argument("--steps", type=int, default=6000 if KAGGLE else 300); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--w_lp", type=float, default=1.0); ap.add_argument("--w_ss", type=float, default=0.5)
ap.add_argument("--w_tv", type=float, default=0.02); ap.add_argument("--w_res", type=float, default=0.05)
ap.add_argument("--width", default=os.environ.get("GR_WIDTH", "8,16,32,64")); ap.add_argument("--eval_every", type=int, default=50); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default=""); ap.add_argument("--subset", type=int, default=0, help="local sanity: keep N train + N/3 val samples")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); torch.manual_seed(A.seed); np.random.seed(A.seed)
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
dev = torch.device(A.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
LOG = open(f"{A.out}/train_log.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

Z = np.load(A.data, allow_pickle=True)
assert not any("judge" in k for k in Z.files), "no judge outputs may enter training"
t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
SRC = t(Z["src"]).permute(0, 3, 1, 2); GEO = t(Z["geo"]).permute(0, 3, 1, 2); TGT = t(Z["tgt"]).permute(0, 3, 1, 2)
FLOW = t(Z["flow"].astype(np.float32)).permute(0, 3, 1, 2); GATE = t(Z["gate"])[:, None]; LM = t(Z["lmask"])[:, None]
KIND = Z["kind"]; SPLIT = Z["split"]
tr, va = np.where(SPLIT == 0)[0], np.where(SPLIT == 1)[0]
if A.subset:
    rs = np.random.RandomState(0); tr = np.sort(rs.choice(tr, A.subset, replace=False)); va = np.sort(rs.choice(va, max(A.subset // 3, 8), replace=False))
P(f"device {dev} | data {A.data} | train {len(tr)} (lp {int((KIND[tr] == 0).sum())}, ss {int((KIND[tr] == 1).sum())}) | val {len(va)} "
  f"(lp {int((KIND[va] == 0).sum())}, ss {int((KIND[va] == 1).sum())}) | window {SRC.shape[-2:]}")


def batch(ix, aug):
    f = lambda T_: T_[ix].float().to(dev) / 255
    src, geo, tgt, gate, lm = f(SRC), f(GEO), f(TGT), f(GATE), f(LM); flow = FLOW[ix].to(dev); kind = torch.from_numpy(KIND[ix]).to(dev)
    if aug:
        fl = torch.rand(len(ix), device=dev) < 0.5                                    # horizontal flip (swaps eyes; flow x negated)
        if fl.any():
            for T_ in (src, geo, tgt, gate, lm, flow): T_[fl] = T_[fl].flip(-1)
            flow[fl, 0] = -flow[fl, 0]
        g = (1 + 0.15 * (torch.rand(len(ix), 1, 1, 1, device=dev) - 0.5)); b = 0.04 * (torch.rand(len(ix), 1, 1, 1, device=dev) - 0.5)
        src, geo, tgt = [(T_ * g + b).clamp(0, 1) for T_ in (src, geo, tgt)]             # same photometric jitter for all three
    return src, geo, flow, gate, tgt, lm, kind


_k = torch.exp(-torch.arange(-4, 5, dtype=torch.float32) ** 2 / (2 * 1.5 ** 2)); _k = (_k / _k.sum()).to(dev)
def blur(x):
    C = x.shape[1]; kx = _k.view(1, 1, 1, -1).repeat(C, 1, 1, 1); ky = _k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    return F.conv2d(F.conv2d(F.pad(x, (4, 4, 4, 4), mode="replicate"), kx, groups=C), ky, groups=C)


def losses(out, tgt, gate, lm, kind):
    w = gate * (lm > 0.5).float(); den = w.sum((1, 2, 3)).clamp(min=1) * 3
    l1 = ((out - tgt).abs() * w).sum((1, 2, 3)) / den
    lb = ((blur(out) - blur(tgt)).abs() * w).sum((1, 2, 3)) / den
    per = torch.where(kind == 0, A.w_lp * (lb + 0.25 * l1), A.w_ss * (l1 + lb))
    return per, l1, lb


def tv(d): return (d[..., 1:, :] - d[..., :-1, :]).abs().mean() + (d[..., :, 1:] - d[..., :, :-1]).abs().mean()


net = GeoRes(tuple(int(x) for x in A.width.split(","))).to(dev)
P(f"params {n_params(net) / 1e6:.3f} M")
opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=A.steps, pct_start=max(0.05, 3 / A.steps))


@torch.no_grad()
def evaluate():
    net.eval(); acc = {k: [] for k in ("lp", "lp_id", "ss", "ss_id")}; dmax = []
    for j in range(0, len(va), 8):
        ix = va[j:j + 8]; src, geo, flow, gate, tgt, lm, kind = batch(ix, False)
        out, dflow, res = net(src, geo, flow, gate); per, _, _ = losses(out, tgt, gate, lm, kind); per_id, _, _ = losses(geo, tgt, gate, lm, kind)
        for n in range(len(ix)):
            k = "lp" if kind[n] == 0 else "ss"; acc[k].append(float(per[n])); acc[k + "_id"].append(float(per_id[n]))
        dmax.append(float(dflow.abs().max()))
    net.train(); m = {k: float(np.mean(v)) if v else float("nan") for k, v in acc.items()}
    m["total"] = np.nanmean([m["lp"], m["ss"]]); m["total_id"] = np.nanmean([m["lp_id"], m["ss_id"]]); m["dflow_max"] = max(dmax); return m


# ---- init check: the untrained net must reproduce GeoWarp exactly ----
with torch.no_grad():
    net.eval(); src, geo, flow, gate, tgt, lm, kind = batch(np.arange(min(8, len(SRC))), False); out, _, _ = net(src, geo, flow, gate); net.train()
init_diff = float((out - geo).abs().max() * 255); P(f"init check: max |out - GeoWarp| = {init_diff:.6f} grey levels"); assert init_diff < 1e-3

hist = []; best = (1e9, -1); m = evaluate(); hist.append(dict(step=0, **m)); P("step 0 val", json.dumps({k: round(v, 5) for k, v in m.items()}))
t0 = time.time(); run = []
for step in range(1, A.steps + 1):
    ix = np.random.choice(tr, A.bs, replace=len(tr) < A.bs); src, geo, flow, gate, tgt, lm, kind = batch(ix, True)
    out, dflow, res = net(src, geo, flow, gate); per, l1, lb = losses(out, tgt, gate, lm, kind)
    loss = per.mean() + A.w_tv * tv(dflow) + A.w_res * res.abs().mean()
    with torch.no_grad(): per_id, _, _ = losses(geo, tgt, gate, lm, kind)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    run.append((float(per.mean()), float(per_id.mean())))
    if step % A.eval_every == 0 or step == A.steps:
        m = evaluate(); tl = np.mean(run, 0); run = []
        hist.append(dict(step=step, train=float(tl[0]), train_id=float(tl[1]), **m))
        P(f"step {step} train {tl[0]:.5f} (GeoWarp {tl[1]:.5f}, ratio {tl[0] / tl[1]:.3f}) | val lp {m['lp']:.5f}/{m['lp_id']:.5f} "
          f"ss {m['ss']:.5f}/{m['ss_id']:.5f} total ratio {m['total'] / m['total_id']:.3f} | dflow max {m['dflow_max']:.2f}px | {time.time() - t0:.0f}s")
        if m["total"] < best[0]:
            best = (m["total"], step); torch.save(dict(state=net.state_dict(), width=A.width, step=step, val={k: float(v) for k, v in m.items()}), f"{A.out}/best.pt")
torch.save(dict(state=net.state_dict(), width=A.width, step=A.steps, val={k: float(v) for k, v in hist[-1].items()}), f"{A.out}/last.pt")
json.dump(dict(args=vars(A), params=n_params(net), init_max_diff_grey=init_diff, best_step=best[1], history=hist), open(f"{A.out}/train_summary.json", "w"), indent=1)
P("best step", best[1], "val total", round(best[0], 5))
# ---- export the best checkpoint to ONNX (CPU) + batch-1 latency on this machine (Kaggle CPU != Mac ANE; indicative only) ----
try:
    S = torch.load(f"{A.out}/best.pt", map_location="cpu", weights_only=False); cpu = GeoRes(tuple(int(x) for x in S["width"].split(","))); cpu.load_state_dict(S["state"]); cpu.eval()
    x = (torch.rand(1, 3, 128, 256), torch.rand(1, 3, 128, 256), torch.zeros(1, 2, 128, 256), torch.ones(1, 1, 128, 256))
    torch.onnx.export(cpu, x, f"{A.out}/georesidual.onnx", input_names=["src", "geo", "flow", "gate"], output_names=["out", "dflow", "res"], opset_version=17, dynamo=False)
    with torch.no_grad():
        for _ in range(5): cpu(*x)
        ts = []
        for _ in range(30): a = time.perf_counter(); cpu(*x); ts.append((time.perf_counter() - a) * 1000)
    P(f"onnx exported; torch CPU batch-1 latency min/median {min(ts):.2f}/{np.median(ts):.2f} ms ({torch.get_num_threads()} threads)")
except Exception as e:
    P("export/latency failed:", repr(e)[:300])
