import os, time, subprocess
print("ENV TPU vars:", {k: v for k, v in os.environ.items() if "TPU" in k or "XLA" in k})
try:
    import jax, jax.numpy as jnp
    d = jax.devices(); print("JAX devices:", len(d), [x.platform for x in d][:8], d[0].device_kind)
    x = jnp.ones((4096, 4096), jnp.bfloat16); f = jax.jit(lambda a: (a @ a).sum()); f(x).block_until_ready()
    t = time.time(); [f(x).block_until_ready() for _ in range(20)]; dt = (time.time() - t) / 20
    print(f"JAX matmul 4096 bf16: {dt*1e3:.2f} ms -> {2*4096**3/dt/1e12:.1f} TFLOPS")
except Exception as e: print("JAX fail:", repr(e)[:300])
try:
    import torch, torch_xla, torch_xla.core.xla_model as xm
    dev = torch_xla.device(); print("torch", torch.__version__, "torch_xla", torch_xla.__version__, "device", dev)
    a = torch.randn(2048, 2048, device=dev); b = (a @ a).sum(); xm.mark_step(); print("torch_xla matmul ok", float(b.cpu()) != 0)
except Exception as e: print("torch_xla fail:", repr(e)[:300])
print(subprocess.run("ls /dev | grep -i accel; nproc; free -g | head -2", shell=True, capture_output=True, text=True).stdout)
