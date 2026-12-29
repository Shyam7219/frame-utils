# v8 held-out gaze scoring (29 Dec, acc2 unified-eval v13). Gaze abs deg mean [95% CI people]; best-ckpt per cfg (optimistic).
| ckpt | mpii | sj40 |
|---|---|---|
| v3 flow3gn | 5.61 [4.74,6.52] | 6.47 [5.61,7.42] |
| v6a0 flowcx3gn | 6.24 [5.13,7.32] | 6.08 [5.25,6.93] |
| v8a0 | 5.38 [4.40,6.45] | 5.59 [4.83,6.37] |
| v8a1 | 4.99 [4.44,5.61] | 5.47 [4.68,6.24] |
| v8b0 | 5.51 [4.65,6.29] | 5.67 [4.88,6.47] |
| v8b1 | 4.95 [4.35,5.59] | 5.08 [4.36,5.79] |
| v8c0 (control, no SJ) | 5.61 [4.84,6.36] | 5.81 [4.99,6.63] |
| v8c1 | 4.93 [4.05,5.83] | 5.57 [4.80,6.37] |
Verdict: best v8b1 (LOOKS_ONLY) sj40 5.08 (target <=5.0 narrowly missed), mpii 4.95 vs v3 5.61: modest out-of-domain gain, CIs overlap. Control c0 ~ a0, so SJ sampling adds little; c1 (MAX_FLOW 12) helps mpii. Not proven: detector AUC (detect v15 still running), shyam/video/stress cards empty, sj89. 3 deg floor not reached. No live promotion without user test.
