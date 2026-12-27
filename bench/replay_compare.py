"""Replay a recorded live test (left half of side_by_side.mp4 = real frames) through one model; save output video + frames.
usage: EYELOCK_OURS_MODEL=models_ours/x.onnx python bench/replay_compare.py <side_by_side.mp4> <out.npz>"""
import sys, os, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eyelock_ours as E
cap = cv2.VideoCapture(sys.argv[1]); pipe = E.Pipeline(); real, outs = [], []
while True:
    ok, f = cap.read()
    if not ok: break
    a = f[:, :f.shape[1] // 2].copy(); real.append(a); outs.append(pipe.process(a))
n = len(real); plan = [4, 3, 3, 3, 3, 3, 3, 5]; T = sum(plan); idx = []; s = 0
for d in plan: idx.append(min(n - 1, int((s + d / 2) / T * n))); s += d
np.savez_compressed(sys.argv[2], idx=np.array(idx), real=np.stack([real[i] for i in idx]), out=np.stack([outs[i] for i in idx]))
vw = cv2.VideoWriter(sys.argv[2].replace(".npz", ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (real[0].shape[1] * 2, real[0].shape[0]))
for a, b in zip(real, outs): vw.write(np.hstack([a, b]))
vw.release(); print("done", sys.argv[2], n, "frames", pipe.status)
