# Round 11 diagnosis: why we stay near 7 degrees while Locked Gaze gets 3.45 (diagnostic scientist, 19 Dec)

All numbers below come from read-only runs on the existing models and data. The scripts and per-frame rows are in
`logs/research_r11/scientist_files/` (diag.py, an.py, enc.py, oracle.py, rows_*.json). Each run took about 75 s on CPU.

## TL;DR
The gap is real: it is not caused by the judge. The main cause is that **our encoder's gaze and head "pseudo-label" outputs
have collapsed to a near-constant value in every run from round 1 to round 10**. ST-ED redirects by rotating the gaze
embedding by R(target)·R(estimated current gaze)^-1. With a dead estimate, the model cannot subtract where the eye is
looking now, so about **31–41 % of the input yaw leaks into the output**. The model under-corrects in yaw (Locked Gaze leaks 3–6 %).
On top of that there is a fixed **pitch bias of about -3.6 to -4.3 degrees** and more output noise than Locked Gaze.
Nothing in rounds 4–10 (more data, teacher pairs, personal data, LR, init) addressed this, so every round landed at 7–8 degrees,
inside seed noise.

## 1. The eval (bench/ours_bench.py)
- **What it measures.** The test uses MPIIFaceGaze people p13 and p14, 60 frames each, which gives 120 camera targets. Both models get the
  same FAZE eye normalisation (256x64, f 1300, 600 mm), the same ellipse mask and the same paste-back. Judge 1 (ST-ED's EvalNet
  ResNet-50) then reads the re-normalised face, and the error is the angle between judge(output) and (0,0). On fairness, the
  only asymmetry is that our input is histogram-equalised and our output colour-matched, which is negligible. This is a fair A/B.
- **The absolute number is "agreement with judge 1", not truth.** Judge 1 has a 7.91 degree floor on unedited p13/p14 photos, and
  Locked Gaze scores 3.45, which is below that floor. Judge 1 reads "clean synthetic camera-look eyes" more consistently than real photos.
  Locked Gaze may share training lineage with this judge (both GazeCapture-style ST-ED setups). **But the gap survives every check:**
  - the independent ETH-XGaze judge: Locked Gaze 6.91 vs ours 10.57–11.3
  - 40 unseen webcam people: Locked Gaze 3.74/6.84 vs ours 7.6–9.2 / 11.4–13.4
  - the bias-cancelling "change" metric: Locked Gaze 7.37 vs ours 11.23

  So the eval is not what is hiding a good model.
- **Statistical weaknesses that matter for decisions:**
  1. There are only 2 test people, and the error is dominated by per-person effects. Seed-to-seed spread within one round is 0.5–1.3 degrees
     (round 10: 7.57–8.27; round 5: 6.83–7.96). **Every round-to-round difference since round 3 is within noise.** The 6.98 that
     got promoted is a lucky seed, not a better recipe.
  2. **Test leakage:** `VAL = ["p13","p14"]` in inner_twoeye.py, so checkpoint selection uses the test people. This makes our
     number slightly optimistic. Locked Gaze is unaffected.
  3. Only frames whose gaze is already sampled by MPII get tested. Head pose stays in MPII's laptop range.

## 2. The model: what the error actually is (mf5_acc1 = shipped, judge 1, camera target)
The squared error splits into these parts:

| part of squared error | ours RMS (share) | Locked Gaze RMS (share) |
|---|---|---|
| global bias | 3.64 (21 %) — pitch -3.6 degrees | 1.50 (13 %) |
| per-person bias | 2.71 (12 %) | 2.51 (36 %) |
| **leakage of the input gaze (under-correction)** | **4.55 (33 %)** | 1.00 (6 %) |
| residual noise | 4.57 (34 %) | 2.84 (46 %) |
| total RMS | 7.88 | 4.20 |

- **Under-correction is in yaw, not pitch.** Output yaw = 0.31 × true input yaw (r = 0.63). For mf8_acc1 it is 0.41 and for mf10_acc4 it is 0.33.
  Locked Gaze's slope is 0.03. Pitch slope is about 0.1 for every model.
- **Cause: the pseudo-label heads are dead.** The encoder gaze estimate has a standard deviation of **0.6–1.5 degrees, against 6–10 degrees of true gaze**.
  Its correlation with the truth is r ≈ 0.1 on the test people, and it is still weak (r -0.17 to 0.68) on *training* people p00 and p05. The same holds for
  mf5_acc1, mf10_acc3 and mf6_acc3. The head-pose estimate is dead too. The training logs confirm it: in every run of rounds 4–10, the
  validation `label` loss is 0.46–0.48 from iteration 500 to the end. That is exactly what predicting a constant gives (sum of 4 L1 terms
  at about 0.12 rad each). Training label loss also never falls (0.36–0.52).
  Locked Gaze's own estimate is alive: estimate = 0.77 × gaze (r = 0.94). Its output is approximately 0.39 × gaze − 0.46 × estimate, which is about 0.04 × gaze,
  so it cancels the input gaze. Ours cannot. It relies only on the consistency loss making the embedding gaze-invariant,
  and that removes only about 65–70 % of the gaze.
  Likely mechanism: the label loss has weight 0.5 L1. The estimate also receives much larger gradients from 2·L1, LPIPS, the gaze loss and the
  consistency loss through `rot2d(pls[-1])`. "Constant estimate + mostly invariant embedding" satisfies all of those, so the
  head never escapes after the 128x128-face to 1x4-bottleneck transfer.
- **Oracle test (causal check).** Giving the shipped model target = camera − c × (true input gaze) lowers the error from 6.98 to
  **6.07 (c=0.3) and 5.86 (c=0.5)**. A working estimator would therefore be worth about 1.1 degrees by itself. The remaining error is the pitch
  bias (-2.6 degrees after compensation) plus noise.
- **Not timid in pixels.** Mean pixel change inside the eye mask is 20.0 for ours and 20.4 for Locked Gaze. The warp head's max_shift of 0.35 allows about
  45 px. The model moves as much as Locked Gaze; it moves the **wrong amount for each frame**. Output resolution and warp-vs-paint are
  not the bottleneck: mask 0.3–0.6, and the PAINT-0/0.5 variants of round 7/8 did not change the number.
- **Public ST-ED baseline.** The 128-face ST-ED with its own working estimator scores 7.15 (bench/gaze_results.json). There the error
  is a per-person yaw bias with standard deviation 6.6 degrees, which is the estimator's own per-person error (about 6 degrees). So the whole ST-ED family is capped by
  "current-gaze estimate error" if the estimate is alive, or by "leakage" if it is dead. Our fine-tune swapped one 7-degree ceiling for the other.

## 3. Data
- Labels: the clean labels are MPII only (13 training people). Everything else has estimated or fitted labels: TabletGaze, Columbia, EOTT,
  GI4E, SaccadeJS, personal data, and the LivePortrait pairs. Round 8 already made sj/sx/gi "looks only". The global pitch bias (-3.6 to -4.3 degrees,
  stable from mf5 to mf10) suggests the "camera" direction learned in eye-normalised space is offset. Candidate sources: the mixed-label datasets, or
  CAM_P near-camera pairs (labels below 5 degrees, so up to 5 degrees off). This is unproven; see experiment 2.
- More people did not help: rounds 5–8 added EOTT, GI4E and 1,700 SaccadeJS people, and the error stayed flat or got worse. This fits the diagnosis:
  data cannot fix a dead estimator or leakage, which come from the structure of the model.
- Teacher pairs (round 10): the LivePortrait edit reaches 2.1–2.8 degrees on Shyam's frames (lp_truth, lp_solve_a). But that is one person. The lab test is p13/p14,
  and the student architecture still leaks, so 7.56–8.27 was the expected result.

## 4. Training
- Rounds 8–10 used 1.5–2 h runs (4,000–5,500 iterations) and rounds 3–7 used 4 h. The best checkpoint often came at iterations 500–3,000. Validation l1_redirect moves only
  0.394 → 0.38, while training drops to 0.21, so the model overfits appearance and selection is mostly noise. Longer training does not help.
- Losses: on validation, consistency starts at 4–14 and falls to 1–4 and dominates early. Label sits flat at 0.47. The gaze-loss estimator is about 1.5 degrees on training and 3.5–4 degrees
  on validation (it overfits). The camera loss (`cam`) on validation stays around 0.075–0.10 rad, which is 4–6 degrees, in every run. That is the same plateau, seen by our own estimator.
- LR 1e-4 / 3e-5 and INIT from our best model: neither changes the collapsed head (fc_pl2 |W| is about 1.87 in all checkpoints).

## 5. Rounds 1 → 10
- Round 1 (plain multi-face fine-tune): 8.7–9.2. Round 2 (+cleaned TabletGaze, 50 % MPII): 7.8–8.6.
- **Round 3 (warp output + estimator gaze loss): 7.0–8.0. This is the last real improvement, about 1 degree.**
- Rounds 4–10 (eye-region loss, camera pairs, gaze selection, EOTT, GI4E, SaccadeJS, looks-only, degradations, personal data, teacher pairs, INIT, low LR):
  all single models are 6.7–8.3 and no trend is visible. Soups are worse (9.9–10.8) up to round 8, because weight averaging of runs that started differently breaks.
- Never changed: ST-ED rotation design, dead pseudo-labels, test set = validation set, 2-person eval.

## Top 3 root causes (ranked by evidence) and the experiment that would confirm each
1. **Dead gaze/head pseudo-labels, which make yaw under-correct by 31–41 % (about 33 % of squared error, about 1.1+ degrees).** The evidence is direct:
   estimate standard deviation of about 1 degree, r ≈ 0.1, flat label loss in all 36 runs, and the oracle compensation result.
   *Confirm/fix:* (a) Retrain for 1.5 h with label weight 10–20 (or pretrain the pseudo-label head alone with the encoder frozen first, then
   unfreeze). Alternatively, use teacher forcing: rotate by the true label la instead of pa during training (use pa only at inference), with
   pa supervised separately. Success criteria: estimate r > 0.9 on p13/p14 and leakage slope < 0.1 in `an.py`.
   (b) Architecture alternative: drop the relative rotation entirely. Condition the decoder on the absolute target only, so the output is
   "this person's eyes looking at (0,0)". Force the embedding to be gaze-free with an adversarial gaze classifier or a gradient-reversal layer.
   Leakage then cannot come from estimator error.
2. **Global pitch bias of -3.6 to -4.3 degrees (judge 1) / -7.3 degrees (ETH judge), stable across rounds (about 21–39 % of squared error).**
   *Confirm:* run one MPII-only training (USE_CG/ET/GI/SJ=0, ME_P=0, TP_P=0, CAM_P with a <2 degree threshold) and compare mean output pitch
   in `an.py`. If the bias disappears, the noisy-label datasets or near-camera pairs set the wrong "camera" direction. A cheap check now
   is to add a constant pitch offset to the target at inference and see whether the error drops by about 1 degree (diagnostic only, not a fix).
3. **Too much output noise per frame, independent of input gaze (4.6 vs 2.8 degrees RMS), plus an eval too small to see a 0.5 degree change.**
   Validation overfitting (train L1 0.21 vs validation 0.38) and 2 test people mean that selection and promotion are dominated by luck.
   *Confirm:* move validation off p13/p14 (use 2 other MPII people or EOTT held-out people). Expand the lab test to more held-out people, or to
   all 15 MPII people in leave-out folds, and report 95 % confidence intervals. Then re-score mf3–mf10. Expected result: the round ranking collapses to "all equal", which
   confirms that recipe tweaks were never measurable and that root cause 1 is the lever.
