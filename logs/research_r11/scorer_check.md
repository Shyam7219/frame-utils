# P0a scorer cross-check (30 Dec, unified-eval, job 20261230-1330-p0a)
Gaze abs error (deg), mean [95% CI over people]; mpii n=400/4 people, sj40 n=152.
| ckpt | mpii | sj40 |
|---|---|---|
| flow3gn (v3) | 5.61 [4.74,6.52] | 6.47 [5.61,7.42] |
| flowcx3gn | 6.25 [5.14,7.32] | 6.07 [5.25,6.92] |
| v10a0gn | 5.65 [4.73,6.33] | 5.78 [5.05,6.52] |
| v10a1gn | 5.83 [4.88,6.55] | 6.08 [5.29,6.89] |
| v12b0gn | 5.61 [4.76,6.31] | 5.88 [5.09,6.65] |
| v12b1gn | 5.75 [4.92,6.38] | 5.87 [5.08,6.62] |
Verdict: scorers agree (v12b ~5.9 under unified-eval too). The v10 3.55 does NOT replicate: v10a0 is 5.65 here. All ckpts are statistically indistinguishable (CIs overlap fully); gaze-only changes gave no real gain. LOO floor 2.83. Not proven: any ckpt reaching ~3 deg on strangers; the 3.55 was best-ckpt optimism / different scorer path.
