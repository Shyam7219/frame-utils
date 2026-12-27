"""Model-only latency: ONNX Runtime CPU vs CoreML EP variants. usage: bench_model_ort.py [model.onnx] [n]"""
import sys, time, numpy as np, onnxruntime as ort, collections, onnx
M = sys.argv[1] if len(sys.argv) > 1 else "models_ours/twoeye.onnx"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
g = onnx.load(M, load_external_data=False)
print("ops:", collections.Counter(n.op_type for n in g.graph.node).most_common(12), "nodes", len(g.graph.node))
x = np.random.uniform(-1, 1, (1, 3, 64, 256)).astype(np.float32); t = np.zeros((1, 2), np.float32)
def run(name, prov, so=None):
    try:
        t0 = time.perf_counter(); s = ort.InferenceSession(M, sess_options=so, providers=prov); load = time.perf_counter() - t0
    except Exception as e: print(f"{name:40s} LOAD FAIL {str(e)[:150]}"); return
    try:
        ref = s.run(None, {"image": x, "target": t})
        for _ in range(3): s.run(None, {"image": x, "target": t})
        ts = []
        for _ in range(N):
            t0 = time.perf_counter(); s.run(None, {"image": x, "target": t}); ts.append((time.perf_counter() - t0) * 1000)
        ts = np.array(ts); print(f"{name:40s} load {load:5.1f}s  min {ts.min():6.1f}  med {np.median(ts):6.1f}  p90 {np.percentile(ts,90):6.1f} ms", flush=True)
        return ref
    except Exception as e: print(f"{name:40s} RUN FAIL {str(e)[:200]}")
cpu = run("ORT CPU default threads", ["CPUExecutionProvider"])
for thr in (2, 4):
    so = ort.SessionOptions(); so.intra_op_num_threads = thr; run(f"ORT CPU {thr} threads", ["CPUExecutionProvider"], so)
for fmt in ("NeuralNetwork", "MLProgram"):
    for cu in ("CPUAndNeuralEngine", "CPUAndGPU", "ALL"):
        o = run(f"CoreML EP {fmt} {cu}", [("CoreMLExecutionProvider", {"ModelFormat": fmt, "MLComputeUnits": cu}), "CPUExecutionProvider"])
        if o is not None and cpu is not None: print(f"   maxdiff vs CPU: img {abs(o[0]-cpu[0]).max():.3f} gaze {abs(o[1]-cpu[1]).max():.4f}")
