"""CPU smoke test of the Kaggle trainer's model + loss code (train/kaggle_twoeye/inner_twoeye.py) on real MPII patches.
usage: EYE_W=1 CAM_W=2 SEL=gaze .venv/bin/python train/smoke_inner.py [out.pt]"""
import sys, os, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, h5py, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); src = open(f"{R}/train/kaggle_twoeye/inner_twoeye.py").read()
model = src[src.index("# ---------------------------------------------------------------- 2. model"):src.index("params = ")]
for a, b in ((".cuda()", ""), ('device="cuda"', 'device="cpu"'), ('f"{T}/STED-gaze"', f'"{R}/benchdata/STED-gaze"'), ('f"{T}/sted.pt"', f'"{R}/benchdata/sted_weights/206865.pt"'), ("nn.DataParallel(", "(")):
    model = model.replace(a, b)
g = dict(random=random, os=os, sys=sys, torch=torch, nn=nn, F=F, np=np, T=os.environ.get("SMOKE_T", "/tmp"), CAM_P=float(os.environ.get("CAM_P", "0")), USE_TG=False, MP=[], _GZ=[f"{R}/train/outputs/gaze/gaze_best.pt"])
if os.environ.get("TRAIN_GN") == "1":   # tiny MPII data for the in-run selection estimator
    _f = h5py.File(f"{R}/train/mpii_twoeye_256x64.h5", "r"); g["DATA"] = {q: (_f[q]["pixels"][:256], _f[q]["labels"][:256].astype(np.float32)) for q in ("p00", "p01")}; g["MP"] = ["p00", "p01"]
    if os.environ.get("NO_PERSONAL") == "1": g["_GZ"] = []
import re as _re   # guard: the model section must never reassign script-level names (8 Dec: W = eye weights clobbered the output folder)
_clash = [l for l in model.splitlines() if _re.match(r"\s*(W|T|STATE|RUN|HOURS|SEED|DATA|TRAIN|VAL|ME|MP|OTH)\s*=", l)]
assert not _clash, f"model code reassigns script-level names: {_clash}"
exec(model, g)
def prep(x):
    y = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0]); return (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
P = h5py.File(f"{R}/train/mpii_twoeye_256x64.h5", "r")["p00"]
a = torch.from_numpy(np.stack([prep(x) for x in P["pixels"][0:4]])); b = torch.from_numpy(np.stack([prep(x) for x in P["pixels"][10:14]]))
la = torch.from_numpy(np.asarray(P["labels"][0:4], np.float32)); lb = torch.from_numpy(np.asarray(P["labels"][10:14], np.float32))
loss, m = g["step"](a, b, la, lb); loss.backward()
print("TRAIN loss", round(loss.item(), 4), {k: round(v, 4) for k, v in m.items()})
if g.get("wh") is not None: print("warp grad flows:", sum(p.grad.abs().sum().item() for p in g["wh"].parameters() if p.grad is not None) > 0)
with torch.no_grad(): print("VAL", {k: round(v, 4) for k, v in g["step"](a, b, la, lb, train=False)[1].items()})
if len(sys.argv) > 1: torch.save({"encoder": g["enc"].state_dict(), "decoder": g["dec"].state_dict(), "warp": g["wh"].state_dict() if g.get("wh") is not None else None, "bottleneck": [1, 4]}, sys.argv[1])
