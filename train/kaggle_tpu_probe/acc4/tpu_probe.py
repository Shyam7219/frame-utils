import time, subprocess, sys
print("python", sys.version)
try:
    import jax, jax.numpy as jnp
    d = jax.devices(); print("JAX devices:", len(d), d[0].device_kind if d else None)
    x = jnp.ones((8192, 8192), jnp.bfloat16); f = jax.jit(lambda a: a @ a); f(x).block_until_ready(); t = time.time()
    for _ in range(20): y = f(x)
    y.block_until_ready(); dt = time.time() - t; print("JAX bf16 matmul TFLOPs (1 chip): %.1f" % (20 * 2 * 8192**3 / dt / 1e12))
except Exception as e: print("JAX fail:", e)
try:
    import torch, torch_xla, torch_xla.core.xla_model as xm
    print("torch", torch.__version__, "torch_xla", torch_xla.__version__, "device", xm.xla_device())
except Exception as e: print("torch_xla fail:", e)
subprocess.run("pip list 2>/dev/null | grep -iE 'jax|flax|optax|torch|xla' ", shell=True)
