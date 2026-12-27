"""Build the TPU (PyTorch/XLA, single core of a Kaggle TPU v5e-8) copy of the two-eye trainer.

The GPU trainer train/kaggle_twoeye/inner_twoeye.py is NEVER edited: this script reads it and writes
train/kaggle_tpu/inner_tpu.py with text substitutions, so every GPU-side fix flows into the TPU copy.
usage: python train/make_tpu_inner.py   (make_multiface_driver.py calls it when TPU=1)
"""
import os, re
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = open(f"{R}/train/kaggle_twoeye/inner_twoeye.py").read()


def sub(old, new, count=None):
    global s
    n = s.count(old)
    assert n and (count is None or n == count), (old, n)
    s = s.replace(old, new)


# 1. XLA device + stand-ins for DataParallel / GradScaler (single core: no data-parallel wrapper needed)
sub("from concurrent.futures import ProcessPoolExecutor\n",
    "from concurrent.futures import ProcessPoolExecutor\n"
    "import torch_xla, torch_xla.core.xla_model as xm\n"
    "DEV = xm.xla_device(); print('TPU device', DEV, 'torch_xla', torch_xla.__version__, flush=True)\n"
    "class _Wrap(nn.Module):   # keeps the .module attribute the GPU code (DataParallel) uses\n"
    "    def __init__(s, m): super().__init__(); s.module = m\n"
    "    def forward(s, *a, **k): return s.module(*a, **k)\n"
    "class _NoScaler:   # bf16 needs no loss scaling\n"
    "    def scale(s, l): return l\n"
    "    def unscale_(s, o): pass\n"
    "    def step(s, o): o.step()\n"
    "    def update(s): pass\n"
    "    def state_dict(s): return {}\n"
    "    def load_state_dict(s, d): pass\n", 1)
sub("nn.DataParallel(", "_Wrap(")
sub(".cuda(non_blocking=True)", ".to(DEV)")
sub(".cuda()", ".to(DEV)")
sub('device="cuda"', "device=DEV")
sub('torch.autocast("cuda", dtype=torch.float16)', 'torch.autocast("xla", dtype=torch.bfloat16)')
sub("scaler = torch.cuda.amp.GradScaler()", "scaler = _NoScaler()", 1)

# 2. one XLA graph per step: mark_step after every optimizer step (main loop + selection-estimator warm-up)
sub("scaler.update(); it += 1", "scaler.update(); xm.mark_step(); it += 1\n"
    "    if it in (20, 100, 300, 1000): print(f'speed it {it} at {time.time() - chunk_start:.0f} s into chunk', flush=True)", 1)
sub("go.zero_grad(); l.backward(); go.step()", "go.zero_grad(); l.backward(); go.step(); xm.mark_step()", 1)

# 3. no host syncs inside step(): metrics stay on device, converted only when logged (every 500 its)
a, b = s.index("def step("), s.index("params = list(")
s = s[:a] + s[a:b].replace(".item()", ".detach()") + s[b:]
sub("    if it % 500 == 0:\n", "    if it % 500 == 0:\n        m = {k: float(v) for k, v in m.items()}\n", 1)
sub("vm.append(step(*batch(VAL, BS), train=False)[1])", "vm.append({k: float(v) for k, v in step(*batch(VAL, BS), train=False)[1].items()})", 1)

# 4. checkpoints: xm.save moves XLA tensors to CPU first
sub("    torch.save(dict(enc=", "    xm.save(dict(enc=", 1)
sub('    torch.save({"encoder"', '    xm.save({"encoder"', 1)
sub('torch.save(GS.state_dict(), f"{T}/gn_mpii.pt")', 'xm.save(GS.state_dict(), f"{T}/gn_mpii.pt")', 1)

assert "cuda()" not in s and "nn.DataParallel(" not in s, re.findall(r".{40}cuda.{20}", s)
import ast; ast.parse(s)
os.makedirs(f"{R}/train/kaggle_tpu", exist_ok=True)
open(f"{R}/train/kaggle_tpu/inner_tpu.py", "w").write(s)
print("wrote train/kaggle_tpu/inner_tpu.py")
