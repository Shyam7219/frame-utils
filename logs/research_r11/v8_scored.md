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

## Detector v15 (29 Dec, acc2 eyelock-detect, 5 folds, 80 people, bootstrap 1000)
Controls OK: real-vs-real 0.487 [0.467,0.507] (meet 0.506); identity pipeline 0.502 [0.478,0.526] (meet 0.496).
| edit | raw AUC | meet-codec AUC |
|---|---|---|
| ident (identity-edit) | 0.81 [0.77,0.85] | 0.72 [0.69,0.75] |
| flowcx3gn | 0.99 [0.98,1.00] | 0.79 [0.76,0.83] |
| flowcx3gn_fr | 0.99 [0.98,1.00] | 0.80 [0.77,0.83] |
Verdict: detector v15 scored only the cx3gn flow edit, NOT the v8 ckpts. Edit still trivially detectable raw (0.99) and clearly in meet-codec (0.79) vs target 0.5. Gaze work (v8b1 5.08) is not the bottleneck; detectability is. Not proven: v8 ckpt AUC.
