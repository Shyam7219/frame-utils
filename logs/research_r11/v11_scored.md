# v11a/b 1h ablations (30 Dec), in-kernel gaze on held-out (best-ckpt, optimistic)
mpii / sj40 deg: v11a0 5.98/6.00 | v11a1 6.42/6.10 | v11b0 6.04/5.88 | v11b1 7.01/6.42 (before ~12.1/12.5). v10 was 3.55-3.83. v11 1h ablation not competitive.
In-kernel detect failed for all four: score_detect/detect.json not written (error_detect). Likely same CPU randn SIGFPE; fixed in train_resynth now.
