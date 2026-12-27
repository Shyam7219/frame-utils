# v6 plan: resynthesis (fr meet AUC .79 > .72)
Remap/warp alone leaves a large detector signal (raw .99) and a sharpness gap (core blurrier than skin, .39). Plan:
1. Add a sharpness/noise-matching loss (match core-vs-skin Laplacian variance and noise stats to real) to flow training; target sharp_core AUC .5.
2. Add post-hoc grain/sharpen matched to the face crop (cheap, <=2 ms CPU), test as a no-train ablation on flowcx3gn first (byte-identical code, detector-only run).
3. Adversarial detector-in-the-loop term (small CNN trained on real vs edited, person-disjoint) with SELFTEST copy-collapse probe.
4. Compare to v5 a/b/c results when they finish. Goal: meet AUC below ident (.72), toward .50. Smoke 15 min before any full run.
