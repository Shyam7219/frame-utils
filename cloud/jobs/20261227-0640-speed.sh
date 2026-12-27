# CPU speed check of v3 cx3b checkpoint (runner CPU, 2 threads)
mkdir -p /tmp/c && kg 1 kernels output KUSER1/eyelock-flow-cx3b -p /tmp/c >/dev/null 2>&1 || true
find /tmp/c -name '*.pt' | head; CK=$(find /tmp/c -name '*.pt' | head -1)
pip install -q torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -1; pip install -q onnx onnxruntime onnxscript 2>&1 | tail -1
THREADS=2 python3 proto/r13_flow/export_flow.py "$CK" /tmp/exp 2>&1 | tail -25 | cut -c1-300
python3 - <<'P' 2>&1 | tail -10
import onnxruntime as ort,numpy as np,time,glob
for f in sorted(glob.glob('/tmp/exp/*.onnx')):
    so=ort.SessionOptions(); so.intra_op_num_threads=2; s=ort.InferenceSession(f,so)
    feed={i.name:np.random.rand(*[d if isinstance(d,int) else 1 for d in i.shape]).astype('float32') for i in s.get_inputs()}
    for _ in range(5): s.run(None,feed)
    t=time.time(); [s.run(None,feed) for _ in range(30)]; print(f,'ms/frame',(time.time()-t)/30*1000)
P
