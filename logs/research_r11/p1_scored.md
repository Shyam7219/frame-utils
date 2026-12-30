# P1 1h ablation acc2 (p1abl1h, W_ADV .02/.05, seed 61) - scored in-kernel 30 Dec
- cfg0: gaze mpii 5.98 [5.08,6.78] (before 12.12), sj40 5.59 [4.82,6.35] (before 12.46)
- cfg1: gaze mpii 5.77 [4.89,6.55], sj40 5.54 [4.75,6.32]
- Best-ckpt on val, optimistic. Gaze is well above the 3 deg floor. Not proven: any detector AUC.
- detect FAILED in both cfgs: bench/unified/detect.py needs train_flow.py in eval-code, but r14 trains with train_resynth.py -> IndexError at line 36. No meet AUC exists for P1.
