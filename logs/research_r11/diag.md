# eyelock-diag verdict (28 Dec, v3 ckpt, n=123: mpii 69, shyam 54; col/eott 0 items)
- H1 (fr input unused): REFUTED. fr path used; mean|fr-patch|=0.32 >0. But fr_vs_real 3.80 vs patch_vs_real 3.75: the edit is tiny next to the real-vs-edit gap, so fr adds nothing measurable.
- H2 (magnification blur drives detection): WEAKLY SUPPORTED. corr(det, sharp loss) patch 0.31, fr 0.34 (n=123, approx 95% CI ~0.14-0.48; bootstrap not run). Sharp cue drop in stretched regions -0.39 (patch) vs -0.09 (fr); compressed -0.14 / +0.18. Not proof of causation.
- H3 (regression to mean / near-identity): SUPPORTED. mask_mean 0.006, gain_dev 0.06, |residual| 0.36 -> the model edits very little.
- Not proven: col/eott sources had 0 items (only 2 persons-sources), so no claim for unseen people beyond mpii/shyam; no controls re-run.
- v6 direction: add detail-synthesis / sharpness-matching loss in stretched regions (not a bigger adversary); raise edit strength (mask is ~0.6%), then detect-score.
