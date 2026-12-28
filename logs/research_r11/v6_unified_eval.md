# v6 unified-eval (28 Dec, acc2), mean abs gaze deg, mpii / sj40 (CIs ~ +-0.3 frames; best-ckpt optimistic)
baseline v3 flow3gn 5.61/6.47; flowcx3gn 6.24/6.06
v6a0 best 5.69/6.12 (last 5.62/6.17); v6a1 6.45/6.88
v6b1 6.51/6.98; v6c0 best 6.22/6.98 (last 6.12/6.83); v6c1 6.74/7.32
Verdict: no v6 ckpt beats v3 on gaze; v6a0 ~ tie (sj40 -0.35, within noise). Gaze floor 3 deg still not reached. Detector/shyam sets not summarized here (cards in cloud/results/20261228-1815-uevalout/ue).
