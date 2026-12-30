# P0b detector fixed (30 Dec 12:35 UTC) - eyelock-detect COMPLETE (5-fold, 6 ep, boot 1000)
Controls OK: real-vs-real AUC 0.487 [0.467,0.507]; real-vs-identity-pipeline 0.502 [0.478,0.526]; meet-codec real 0.506. Detector is valid (floor ~0.5).
Edited ckpts (raw AUC, 95% CI): flowcx3gn 0.991; v10a0gn 0.982 [0.968,0.994]; v10a1 0.990; v10b0 0.984; v10b1 0.986; v10c0 0.990; v10c1 0.974. Identity pipeline alone 0.81.
=> EVERY edit is trivially detectable (AUC ~0.98 vs goal 0.5). Gaze work so far did not touch the detectability goal. Not proven: meet-codec AUC of edited ckpts (not in this json), cross-detector generalisation.
C2 (col vs eott real) AUC 1.0: source-dataset shortcut is perfectly learnable -> detector eval must stay within one source or matched sources.
# In-kernel scores (best ckpt, held-out mpii/sj40 gaze deg, before 12.1/12.5)
v12a (5h continue v10a0): 6.34/5.85, 6.05/5.69. q13a: 5.89/5.71, 5.97/5.89. q13c: 6.13/5.93, 5.94/5.82. All ~5.7-6.3 (CI +-0.8) vs claimed v10a0 3.55 by unified-eval: scorer discrepancy still unresolved (P0a). In-kernel score_detect failed (path /kaggle/working/cfgN/score_detect missing).
