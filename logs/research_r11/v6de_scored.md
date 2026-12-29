# v6d/e held-out scoring (29 Dec, acc2 unified-eval v12 + detect v14)
Gaze abs deg mean [95% CI people]; best-ckpt per cfg (optimistic). v6f missing (ckpt download failed).
| ckpt | mpii | sj40 |
|---|---|---|
| v3 (flow3gn) | 5.61 [4.74,6.52] | 6.47 [5.61,7.42] |
| v6a0 (flowcx3gn) | 6.25 [5.14,7.33] | 6.07 [5.25,6.93] |
| v6d0 | 6.09 [4.93,7.25] | 6.99 [6.09,7.92] |
| v6d1 | 6.18 [5.09,7.22] | 6.86 [6.01,7.70] |
| v6e0 | 6.31 [5.16,7.47] | 7.18 [6.26,8.10] |
| v6e1 | 6.18 [5.01,7.50] | 7.12 [6.19,8.09] |
Detector (5-fold, boot 1000): real-vs-real meet AUC 0.506 (control ok); identity pipeline 0.496; flowcx3gn meet 0.79 [0.76,0.83] raw 0.99.
Verdict: v6d/e no better than v3/v6a0 (CIs overlap, sj40 worse); recipe plateaued. Not proven: detector AUC for v6d/e (not in detect run), shyam/video/stress cards empty. Gaze 3 deg floor and AUC 0.5 not reached.
