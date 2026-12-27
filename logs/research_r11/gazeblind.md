# Round 13 "gaze-blind core": design, code, smoke test, launch config (gaze AI scientist, 19–20 Dec 2026)

Code: `proto/r13_gazeblind/`
- `inner_gazeblind.py`: copy of `train/kaggle_twoeye/inner_twoeye.py` with the changes listed in section 6. The original is untouched (md5 b5930cb5… before and after).
- `make_gb_driver.py`: copy of `train/make_multiface_driver.py` that bakes the variant into the driver.
- `kaggle_gb_acc1..4/`: four ready drivers. **Not pushed.**
- `export_gb.py`: ONNX export, parity check, latency and parameter count.
- `smoke_setup.py`: builds a tiny local MPII patch set for the CPU smoke test.

## 0. TL;DR (honest)
- **Why DETACH_EST did not win (7.15° vs 6.98°).** A live estimator only helps if its error is smaller than the leak it removes. It is not.
  - The leak it removes: about 0.33 × input yaw. With an input yaw spread of about 9–10°, that is about 3–3.5° RMS.
  - What a relative rotation adds: R(target)·R(est)^-1 puts the estimator's own error straight into the output. With the r11d estimator, that error is about 5.2–5.8° (mean absolute).
  - So DETACH_EST swapped a ~3.5° error (leak) for a ~5.5° one (estimator) and landed at the same place. Public ST-ED, which has a live estimator, scores **7.15°** too. This matches the r11 scientist's finding: the ST-ED family is capped by estimator error if the estimate is alive, and by leakage if it is dead.
  - Most of a cross-person estimator's error is a **per-person bias**. Public ST-ED's per-person yaw bias has a spread of 6.6°.
  - **Expectation:** option (i), a separate frozen estimator, will also stay at about 7° on the lab test *unless the per-person bias is removed* (personal calibration, which this variant supports), or unless we switch to option (ii), absolute targets with no estimator at inference.
- Built both (i) and (ii) in one script, switched by `GB_MODE=est|abs`, plus an adversarial clean-up option for either mode. Four Kaggle drivers are ready (section 5).
- **Verified on CPU (smoke test, est mode):**
  - data, estimator pre-training, main forward/backward, validation (including the new `leak` metric) and checkpoint save all ran end to end;
  - the estimator is **bit-identical** after the main phase (max |Δ| = 0.0 over 124 tensors), so image losses cannot reach it;
  - the 40-step estimator run moved: train MAE 10.5° → 8.0°, pitch r 0.00 → 0.40. **This is NOT yet proof that the estimator learns well.** The 150- and 200-step runs were killed by the Mac overload (load 32–44, 17 s/step), and the user then banned heavy local compute.
- **Not verified:** the `abs` mode run, ONNX export/parity and latency. The export was killed when the session shut down; heavy local compute is now banned. These checks run on Kaggle or when the Mac is idle (commands in section 5).

## 1. Options compared on paper
| | (i) separate frozen estimator (`GB_MODE=est`) | (ii) absolute target + gradient-reversal adversary (`GB_MODE=abs`) | (iii) ideas from the literature |
|---|---|---|---|
| where the current gaze comes from | a ResNet18 (or MobileNetV3-S) on the 256x64 patch, trained with labels only, then frozen | not needed: the decoder renders R(target)·z and z is pushed to be gaze-free | FAZE: ground-truth rotations in training. ST-ED: pseudo-labels (ours, collapsed). Roll-Your-Eyes (arXiv 2508.06136, 2025): explicit 3D eyeball rotation, the same idea as the architect's GeoEye |
| output error, target = camera | estimator error (≈5–6° cross-person, mostly per-person bias) | leak that survives the adversary/consistency loss, plus a decoder kappa bias | — |
| can it collapse? | no (frozen, never sees image losses) | the adversary can be fooled nonlinearly (known weakness of adversarial invariance) | — |
| personal calibration | **yes, trivial**: est_bias = mean estimate on 2–3 s of the user looking at the lens. Removes the dominant per-person term (FAZE showed few-shot personalisation takes ~5° to ~3°) | only as a target offset (judge-measured) | — |
| inference cost | +ResNet18 ≈ 0.6 GFLOP (or MobileNetV3-S ≈ 0.02 GFLOP) | **+0** (`--no-est`) | — |
| risk | without calibration it lands at ≈7°, like DETACH_EST | the decoder must "imagine" target gaze, so it can be blurrier; the adversary weight needs tuning | — |

Also added: `ROT_SRC=label|mix:p`, which rotates with the true labels during training (FAZE-style teacher forcing). The frozen estimator is always used in validation and inference. `ADV_W` in est mode cleans up the gaze that remains in the canonical embedding, because DETACH_EST shows the embedding is only about 65–70 % invariant.

## 2. What the variant does (inner_gazeblind.py)
1. **Stage 1, estimator only.** Runs `EST_IT` steps (default 3000; about 5 min on a T4, before the training clock starts).
   - Model: EstNet = ImageNet ResNet18 with a 4-output head (gaze p/y, head p/y).
   - Loss: L1 on train people, with looks-only people weighted 0. Small shift/scale jitter.
   - Prints MAE, r and sd for train, VAL and LAB (LAB is diagnostic only).
   - Saves to `/kaggle/temp/est_gb.pt`, which survives chunk restarts. It also reuses an attached `est_gb.pt` if one exists.
   - Then the estimator is frozen (`requires_grad False`, eval mode, not in the optimiser).
2. **Stage 2, redirection.**
   - est mode: `e_gaze = R(t) R(est)^-1 e_gaze`. abs mode: `e_gaze = R(t) e_gaze`.
   - Head in both modes: `R(h_t) R(est_head)^-1`. At inference it is identity, exactly as in the shipped export.
   - Looks-only people use the frozen estimate as their gaze label.
   - Optional adversary: MLP 1344→256→256→2 behind a GRL. It reads all canonical embeddings and predicts the input gaze. Its weight ramps up over `ADV_RAMP` iterations.
   - All other losses (L1/LPIPS/warp/gaze/cam/eye mask) are unchanged.
3. **New validation metrics in the log:**
   - `leak`: slope of output yaw against true input yaw when redirected to (0,0), judged by the independent selection estimator. r11 diagnosis: ours 0.31–0.41, Locked Gaze 0.03.
   - `est_r`, and `adv_deg`.
   - `label` now means the frozen estimator's 4-term L1, so it is comparable with the old flat 0.46. The encoder head's value is logged as `enc_label`.
4. **Checkpoint additions:** `estimator`, `est_arch`, `gb_mode` and `rot_src`.

## 3. CPU smoke test (local MPII, 4 train / 2 val / 2 lab people × 150 frames, 2 threads)
Setup: `EST_IT=40 BS=4 EVAL_EVERY=2 TRAIN_GN=1 CAM_W=1`
```
EST train it 0 : gaze MAE 10.52deg r 0.00/0.00 (est sd 0.0, zero-init head)
EST train it 40: gaze MAE  8.04deg r pitch 0.40 yaw 0.16 | VAL 5.39deg (5.5/8.2 label sd -> near-mean predictor)
main it 2: VAL l1 0.490 lpips 0.348 label 0.452 cam 0.739 leak/est_r computed; checkpoint saved
estimator max |diff| before vs after main phase = 0.0   (frozen: confirmed)
```
- **Caveat 1: the estimator was not shown to learn properly.** 40 steps on 8-image batches only shows that the loss moves. The r11 scientist trained the same kind of head on the same patches to train r 0.85/0.92 and test 0.62/0.70 in 300 CPU steps, so learning itself is not in doubt. What is in doubt is **cross-person accuracy**: r11d's estimate reached ~5.5°, and that is the number that matters (section 0).
- **Caveat 2:** at the start, `cons` was 137, against the usual 4–14. The INIT model's embedding was built for a different estimator frame, so the 0.5×cons term dominates the first few hundred iterations. Watch the first log lines on Kaggle. If image quality is lost early, add a short cons warm-up or start from plain ST-ED (`INIT=0`).

## 4. Parameter count and expected latency (estimates; the measured export was not completed)
- ST-ED encoder + decoder: ≈38.5 M (154 MB fp32 ONNX). WarpHead: ≈0.05 M. These are unchanged.
- EstNet ResNet18: **11.18 M** (printed by the run). MobileNetV3-S option (`EST_ARCH=mnv3s`): ≈1.5 M.
- Adversary: 0.41 M, training only, not exported.
- Added compute per frame:
  - ResNet18 at 64x256 ≈ 0.6 GFLOP: about +3–8 ms on an idle M1 CPU, under 1 ms on the Neural Engine. That is small next to today's 60–100 ms CPU ST-ED.
  - MobileNetV3-S: under 1 ms.
  - abs mode with `--no-est`: 0 ms.

## 5. How to launch on Kaggle (drivers already generated, NOT pushed)
Generated with:
```
BASE='"EYE_W":"1","CAM_W":"2","CAM_P":"0.3","SEL":"gaze","USE_TG":"0","TRAIN_GN":"1","GS_ET":"1","USE_SX":"1","INIT":"1","LOOKS_ONLY":"sj,sx,gi","LR":"1e-4","ME_P":"0.1","TP_P":"0","VAL_SET":"p11,p12","EST_IT":"3000","EST_ARCH":"r18"'
INNER_ENV="{$BASE,<variant>}" WARP=1 EXTRA_DS=eyelock-columbia,eyelock-eott,eyelock-gi4e,eyelock-saccadejs,eyelock-init \
  python3 proto/r13_gazeblind/make_gb_driver.py <acc> <seed> 2.5 me
```
| acc | seed | variant | tests |
|---|---|---|---|
| 1 | 131 | `"GB_MODE":"est","ROT_SRC":"est","ADV_W":"0"` | pure option (i) |
| 2 | 132 | `"GB_MODE":"abs","ADV_W":"0.1"` | pure option (ii) |
| 3 | 133 | `"GB_MODE":"est","ROT_SRC":"mix:0.5","ADV_W":"0.05"` | (i) + teacher forcing + leak clean-up |
| 4 | 134 | `"GB_MODE":"abs","ADV_W":"0.3","ADV_RAMP":"2000"` | (ii) with a strong adversary |

- Push with: `kaggle kernels push -p proto/r13_gazeblind/kaggle_gb_acc<N>` (slug `eyelock-r13-gazeblind`). It uses the same datasets, chunking, `/kaggle/temp/DONE` and state resume as r12.
- After the run, export with `python proto/r13_gazeblind/export_gb.py <ckpt> <out.onnx>`. The default graph has 2 inputs, so it is a drop-in for `bench/ours_bench.py`. Use `--bias=P,Y` to bake a calibration and `--bias-input` for the live app. Run this on Kaggle or when the Mac is idle.
- **Required bench addition for est mode:** a *calibrated* lab score.
  - For each lab person, take k=9 frames whose label is below 5° (camera-look). Set est_bias = mean(est) − mean(label) on those frames, exclude them from the test, then score the rest.
  - Report both uncalibrated and calibrated scores.
  - If calibrated est mode is not clearly below 6.98, option (i) is dead and only abs mode (or GeoEye) remains.
- **Watch in the logs:**
  - `leak`: target below 0.1. r11 was 0.31–0.41.
  - `est` VAL MAE and `est_r` after stage 1. If VAL MAE is above about 5°, that is the uncalibrated ceiling.
  - `adv_deg`: it should climb toward the label sd (about 8–9°). That would mean the embedding no longer predicts gaze.

## 6. Every change vs inner_twoeye.py (diff: 211 changed lines)
1. Docstring explains round 13.
2. `W`/`T` can be overridden with `GB_W`/`GB_T`. `STATE` and `DONE` use `T`. On Kaggle the paths are unchanged.
3. `pip install` is skipped when `GB_LOCAL=1`.
4. `.cuda()` → `.to(DEV)`. Autocast goes through `amp()`, and GradScaler is `enabled=CUDA`. Behaviour on Kaggle GPUs is identical.
5. New: settings `GB_MODE`, `ROT_SRC`, `ADV_W`, `ADV_RAMP`, `ENC_LBL_W`, `EST_ARCH`, `EST_IT`, `EST_LR`, `EVAL_EVERY`, `VAL_B`.
6. New: `EstNet`, `est_aug`, `est_eval`, the stage-1 estimator training and save/load, and the freeze.
7. New: `_GRL` and the `ADV` adversary.
8. `redirect(src, embs, gaze, head)` uses estimator angles, or an absolute gaze in abs mode. `DETACH_EST` is ignored, with a printed note.
9. `step()`:
   - rotations come from the frozen estimator (`src_of`);
   - looks-only labels come from the estimator, not from `pa`;
   - abs-mode reconstruction is decoded at the label angle;
   - the camera redirect keeps the current head (exactly the inference graph);
   - adversary loss added;
   - encoder label loss is optional (`ENC_LBL_W`, default 0);
   - the `EST_PRE` warm-up branch is removed (`EST_PRE` only gates selection);
   - new logs: `leak`, `est_r`, `adv_deg`, `enc_label`;
   - `label` now means the estimator's error.
10. Optimiser parameters add the adversary; the estimator is excluded.
11. `save_state`, resume and `save` carry the adversary/estimator. Validation frequency and size come from `EVAL_EVERY`/`VAL_B` (defaults 500/8, as before). The print line is extended.

Unchanged: data loading, `batch()`, losses other than the above, WarpHead, GN/GS, LR schedule, chunking.
