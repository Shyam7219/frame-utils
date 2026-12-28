# v6d/e/f and v7a/b/c: internal-val summary (28 Dec)
Source: per-run flow/resynth logs, best-score checkpoint per cfg ("best-ckpt, optimistic"; val = internal val, NOT the unseen-people unified eval, so not proof of the goal).

| run | cfg | best it | cam_deg | gaze_deg | probe_auc_meet | donl_auc_meet | open_abs% | score |
|---|---|---|---|---|---|---|---|---|
| v6d | 0 | 10000 | 3.46 | 2.52 | 0.706 | 0.675 | 0.86 | 12.07 |
| v6d | 1 | 5000 | 3.25 | 2.52 | 0.699 | 0.682 | 1.21 | 12.15 |
| v6e | 0 | 7500 | 3.16 | 2.45 | 0.704 | 0.710 | 1.20 | 11.88 |
| v6e | 1 | 5000 | 3.70 | 2.69 | 0.655 | 0.679 | 0.70 | 11.87 |
| v6f | 0 | 11000 | 3.48 | 2.61 | 0.712 | 0.645 | 1.14 | 11.79 |
| v6f | 1 | 7500 | 3.21 | 2.59 | 0.686 | 0.643 | 0.97 | 11.76 |
| v7a | 0 | 4500 | 3.27 | 2.72 | 0.712 | 0.649 | 0.97 | 13.81 |
| v7a | 1 | 8000 | 3.50 | 2.81 | 0.710 | 0.680 | 0.82 | 13.76 |
| v7b | 0 | 5500 | 3.56 | 2.71 | 0.738 | 0.714 | 0.90 | 13.81 |
| v7b | 1 | 7500 | 3.41 | 2.68 | 0.714 | 0.690 | 0.87 | 13.85 |
| v7c | 0 | 8500 | 3.26 | 2.62 | 0.687 | 0.655 | 1.04 | 12.73 |
| v7c | 1 | 10000 | 3.14 | 2.59 | 0.710 | 0.629 | 0.58 | 13.08 |

Reading: all 12 configs plateau in the same band (detector probe AUC 0.65-0.74 vs target 0.5; cam gaze 3.1-3.7 deg vs ~3 floor). v7 (resynth) has a worse score than v6 (13-14 vs 12). Not proven: any held-out (mpii/sj40/shyam) result, codec AUC, CIs.
