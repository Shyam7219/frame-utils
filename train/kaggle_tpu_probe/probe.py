import subprocess, sys, time, os
def sh(c, t=900):
    print("+", c, flush=True)
    try: r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); print(r.stdout[-1500:], r.stderr[-1500:], flush=True); return r.returncode
    except subprocess.TimeoutExpired: print("TIMEOUT after", t, "s", flush=True); return -1
sh("ls -la /dev/accel* /dev/vfio 2>&1 | head; env | grep -i -E 'tpu|pjrt|xla' | head -20; nproc; free -g | head -2")
sh("python -c 'import jax; print(\"JAX devices\", jax.devices())'", 180)
sh("pip install -q torch==2.8.0 torchvision==0.23.0 'torch_xla[tpu]==2.8.1' -f https://storage.googleapis.com/libtpu-releases/index.html")
sh("pip list 2>/dev/null | grep -i -E '^(torch |torch-xla|torch_xla|libtpu|jax)'")
sh("python -c 'import torch_xla.runtime as xr, torch_xla.core.xla_model as xm; d=xm.xla_device(); print(\"default\", d, xm.xla_device_hw(d), xr.global_runtime_device_count())'", 180)
sh("PJRT_DEVICE=TPU python -c 'import torch_xla.runtime as xr, torch_xla.core.xla_model as xm; d=xm.xla_device(); print(\"forced\", d, xm.xla_device_hw(d), xr.global_runtime_device_count())'", 180)
open("/kaggle/temp_test.py", "w").write('import time, torch, torch.nn as nn, torch.nn.functional as F\ntry:\n    import torch, torch.nn as nn, torch.nn.functional as F\n    import torch_xla, torch_xla.core.xla_model as xm\n    print("torch_xla", torch_xla.__version__, flush=True)\n    dev = xm.xla_device(); print("device", dev, "hw", xm.xla_device_hw(dev), flush=True)\n    try:\n        import torch_xla.runtime as xr; print("world devices", xr.global_runtime_device_count(), flush=True)\n    except Exception as e: print("runtime count err", e)\n    m = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Conv2d(64, 3, 3, padding=1)).to(dev)\n    opt = torch.optim.AdamW(m.parameters(), 1e-4)\n    for k in range(25):\n        t = time.time(); x = torch.randn(64, 3, 64, 256, device=dev)\n        with torch.autocast("xla", dtype=torch.bfloat16):\n            y = m(x).float()\n        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64, device=dev), torch.linspace(-1, 1, 256, device=dev), indexing="ij")\n        g = torch.stack([xx, yy], -1).unsqueeze(0).expand(64, -1, -1, -1) + 0.01 * y.permute(0, 2, 3, 1)[..., :2]\n        w = F.grid_sample(x, g, align_corners=True)\n        l = (w - x).abs().mean() + y.abs().mean(); opt.zero_grad(); l.backward(); opt.step(); xm.mark_step()\n        if k in (0, 1, 2, 24): print("step", k, "loss", l.item(), "s", round(time.time() - t, 3), flush=True)\n    import torch_xla.debug.metrics as met; print(met.short_metrics_report()); print("TPU_OK", flush=True)\nexcept Exception as e:\n    import traceback; traceback.print_exc(); print("TPU_FAIL", e, flush=True)\n')
sh("python /kaggle/temp_test.py", 600)
sh("PJRT_DEVICE=TPU python /kaggle/temp_test.py", 600)
print("PROBE_END", flush=True)
