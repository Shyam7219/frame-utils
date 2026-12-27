"""Model-only latency of the Core ML redirector per precision / compute unit, + max diff vs ORT CPU on real-like input.
usage: bench_model_cml.py [n] [reps]"""
import sys, os, time, numpy as np, coremltools as ct, onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(HERE))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
x = np.load(f"{HERE}/sample_x.npy") if os.path.exists(f"{HERE}/sample_x.npy") else np.random.default_rng(0).uniform(-1, 1, (1, 3, 64, 256)).astype(np.float32)
t = np.array([[0.05, -0.1]], np.float32)
ref = ort.InferenceSession(f"{R}/models_ours/twoeye.onnx", providers=["CPUExecutionProvider"]).run(None, {"image": x, "target": t})
configs = [(p, cu) for p in ("fp16", "fp32") for cu in ("CPU_AND_NE", "CPU_AND_GPU", "ALL", "CPU_ONLY")]
if len(sys.argv) > 3: configs = [tuple(c.split(":")) for c in sys.argv[3].split(",")]
for prec, cu in configs:
    t0 = time.perf_counter(); m = ct.models.MLModel(f"{HERE}/models/redirector_{prec}.mlpackage", compute_units=getattr(ct.ComputeUnit, cu)); load = time.perf_counter() - t0
    o = m.predict({"image": x, "target": t}); k = sorted(o.keys())
    img = o["redirected"] if "redirected" in o else o[k[-1]]; gz = o["gaze"] if "gaze" in o else o[k[0]]
    for _ in range(5): m.predict({"image": x, "target": t})
    meds, mins = [], []
    for r in range(REPS):
        ts = []
        for _ in range(N):
            t0 = time.perf_counter(); m.predict({"image": x, "target": t}); ts.append((time.perf_counter() - t0) * 1000)
        meds.append(np.median(ts)); mins.append(min(ts))
    d = np.abs(img - ref[0]) * 127.5
    print(f"{prec} {cu:12s} load {load:5.1f}s  min {min(mins):6.2f}  med/rep {' '.join(f'{v:6.2f}' for v in meds)} ms | diff vs ORT: img max {d.max():.1f} mean {d.mean():.2f} grey, gaze {np.abs(gz - ref[1]).max():.4f} rad", flush=True)
