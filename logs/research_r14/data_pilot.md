# EyeLock data pilot (28 Dec 2026)

## Stage 1 - sample + check (Kaggle CPU kernels, acc2, no GPU quota)
| Dataset | Kernel dir | Sample | Labels | Gate |
|---|---|---|---|---|
| DIRL | train/pilot/kaggle/dirl | pose-0 zip, 37 ppl x ~98 (448 MB Drive, verified downloadable) | filename H/V deg, global sign fit | corr>=0.8, abs(bias)<=10 deg (all + within 25 deg) |
| UTMultiview | train/pilot/kaggle/utmv | zip s00-09 (3.8 GB), s00-s02 x 160 x 8 cams | exact geometry (P, monitor pose, targets) | same |
| AVA-256 | train/pilot/kaggle/ava | 2 captures x 2 most frontal cams, GAZ_g001-g009 only (remotezip) | pseudo (our estimator) | within-seg std<=3, between-target spread>=5, face rate>=0.9 |
| CelebAGaze | train/pilot/kaggle/celebagaze | all class0 (3,563) + 4,000 class1 | binary only -> estimator | AUC>=0.80, class1 within 5 deg>=0.60 |
| TabletGaze | none (done Dec) | all 51 ppl on disk / eyelock-faces | raw corr median 0.49, 0/51 >= 0.8 | FAIL as labelled -> LOOKS-only |

Kernel output: report.json (commit this only), <ds>_sample.npz + montage (face data: Kaggle private only, NEVER git).

## Stage 2 - 1 h ablation (when GPU slots free)
- Baseline = v6c env (v3 run-A + CAM_W 3, NONE_P .1, W_FMAG .01, W_GAZE 10), HOURS 1, SEED 6, run twice (seed 6 and 7) -> noise.
- Needs `python train/pilot/apply_trainer_patch.py` first (dry-run OK on copies: 6 edits x 2 trainers, compiles; all hooks default OFF).
- One run per PASSING dataset, same seed, pilot npz attached via EXTRA_DS + `PILOT_GLOB=<file>.npz`:
  - dr / ut (labelled): `XP_PFX=dr` (or ut), `XP_P=0.15`
  - av / tg (estimator labels): `XP_PFX=av`, `LOOKS_ONLY=sj,sx,gi,tg,av`
  - ca (unpaired): `D_ONLY=ca`, `LOOKS_ONLY=sj,sx,gi,tg,ca`, `D_HEAD_TOL=12` (only if report d_pair_people > 50)
- Judge only held-out people: in-training val (p11,p12) + unified-eval mpii / sj40 / shyam (proto/kaggle_eval/kernel_acc2).
- Metrics: cam_deg, np_open_abs_pct, cue_sharp_auc, probe_auc_meet.
- Adopt if cam_deg improves >= 0.2 deg OR probe meet improves >= 0.02, and no metric is worse by more than noise
  (noise = max(seed gap of the 2 baselines, std of the last 4 val evals)).
- 6 runs x 1 h = 3 kernels (2 GPUs each) on 3 accounts in parallel = ~1 h wall.

## 9-role gate (pilot launch)
- mathematician: PASS labels are FAZE (pitch,yaw) of -(Rn g); camera-look gives exactly (0,0) in a 3-image Columbia smoke test
- architect: PASS 4 CPU kernels on acc2 (0 GPU h), outputs = report.json + private npz; trainer hooks default OFF, 6 anchors verified
- AI trainer/tuner: PASS ablation is 1 h, same seed 6, share XP_P 0.15 so one new source cannot exceed ~15% of draws
- AI scientist: PASS hypothesis per dataset: +identities cut held-out cam_deg by >= 0.2 deg; falsified if not
- data scientist: PASS gates corr >= 0.8, abs(bias) <= 10 deg; TabletGaze already fails (raw corr 0.49, 0/51 people) -> LOOKS-only
- AI engineer: PASS KUSER2 placeholders only, datasets private, face patches never committed (report.json only)
- ML engineer: PASS largest sample 3.8 GB in /kaggle/temp; remotezip for AVA reads ~40 MB per capture, not 7.5 GB
- researcher: PASS licences: DIRL / UTMV / CelebA non-commercial, AVA CC BY-NC 4.0; personal research, nothing published
- scientist: PASS adoption rule fixed before results: >= 0.2 deg or >= 0.02 AUC, no metric worse than seed noise
