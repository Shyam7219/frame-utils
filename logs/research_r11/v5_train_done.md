# v5 a/b/c training finished (28 Dec)
6 configs (3 kernels x 2), 12k its each. Final-step val (own val split, in-train probes, NOT the meet detector):
- cam gaze 3.05-3.57 deg (floor ~3), cx_gaze 1.3-1.8 deg, lid change |<1%|.
- cue_sharp_auc / cue_noise_auc: best configs .45-.47 (one cfg per kernel, near .5); other cfg .30-.40 (still detectable, likely the no-spec-loss arm).
- best ckpt metric selected on val (12.0-12.8 composite).
Not proven: real detector AUC (raw/meet) on v5 outputs; unseen-people gaze. Next: score v5 with kernel_detect + kernel_acc2 vs ident .72.
