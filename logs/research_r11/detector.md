# R11 detectability benchmark: can a detector tell our eyes from real camera-look eyes? (24 Dec 2026)

**Short answer: yes, for every learned model.**
- The ST-ED models (mf5_acc1, the live model, and mf11d_acc4m) are caught 100 % of the time, even after meeting-style compression.
- The flow pixel-movers are caught 99 % of the time at full resolution and 79 % after meeting-style compression.
- GeoWarp scores 0.60, but its number is not comparable to the others (see the GeoWarp row).
- The detector tells REAL from OURS more easily than it tells REAL from frames where nobody edited the eyes and the person is simply looking away (identity = 0.81). In other words, the edit itself is a bigger giveaway than the wrong gaze direction.

## Setup
- **Code:** `bench/unified/detect.py`
- **Kaggle kernel:** `proto/kaggle_eval/kernel_detect`, slug `KUSER2/eyelock-detect` (account acc2, private, T4). v1 was the smoke run, v2 the full run.
- **Outputs:** `logs/detect/full/detect/`, which holds `detect.json`, `detect.log`, the out-of-fold predictions (`oof_*.npz`), the mean Grad-CAM maps (`cam_*.npy`) and the REAL|OURS image sheets (`sheet_*.jpg`). The smoke-run outputs are in `logs/detect/smoke/`.

**REAL (genuine camera-look frames) and OURS (model outputs), by source.** Every REAL frame is paired with one OURS frame of the same person, chosen with the nearest head pose. Pairs per source:

| Source | Pairs | REAL frames | OURS input frames |
|---|---|---|---|
| Columbia, 56 people | 840 | gaze (0,0) and (0,±5) | gaze ≥ 10° |
| EOTT webcam, 20 people with camera-look frames | 318 | gaze < 4° | gaze 8–25° |
| MPII p11–p14, never trained on | 69 | camera-look frames | test frames with gaze > 8° |
| Shyam (lp_truth + stress test, counted as one person) | 54 | camera-look frames | off-camera frames |

**How the frames are processed**
- In every case the model's target is the camera.
- **Columbia and EOTT:** the edit is blended into the eye patch with the mean eye mask.
- **MPII and Shyam:** the full live path is used: warp, edit, `paste_back`, re-warp.
- Every final patch is re-encoded as JPEG q90.

**Detector and statistics**
- The detector is an ImageNet ResNet18. Test sets are person-disjoint: 5-fold cross-validation by person, with folds stratified by source.
- Training runs a fixed 6 epochs, with no early stopping on the test folds.
- The **meet** variant repeats everything at 0.5× scale with JPEG q60, approximating a gallery-view meeting codec. It trains for 4 epochs.
- 95 % CIs come from a bootstrap over people (1000 resamples).
- judge2 (l2cs) is not used anywhere.

## Results (AUC; 0.5 = undetectable)
| Candidate | AUC [95% CI] | Meeting-codec AUC | Columbia / EOTT / MPII (held-out) / Shyam |
|---|---|---|---|
| **C0** control: real vs real (split halves) | **0.487 [0.467, 0.507]** | 0.506 | 0.48 / 0.50 / 0.57 / 0.41 |
| **C1** control: real vs identity edit through the pipeline | 0.502 [0.478, 0.526] | 0.496 | 0.48 / 0.50 / 0.63 / 0.63 |
| **C2** positive control: Columbia real vs EOTT real | 1.000 | 1.000 | (shows the detector can learn which dataset a frame came from) |
| identity: unedited off-camera frames | 0.810 [0.771, 0.845] | 0.717 | 0.82 / 0.85 / 0.78 / 0.69 |
| mf5_acc1 (LIVE) | **1.000 [0.999, 1.000]** | 0.999 | 1.0 / 1.0 / 1.0 / 1.0 |
| mf11d_acc4m | 1.000 [0.999, 1.000] | 0.997 | 1.0 / 1.0 / 1.0 / 1.0 |
| flow4gn | 0.996 [0.991, 0.999] | **0.791 [0.759, 0.824]** | 1.0 / 0.98 / 0.93 / 1.0 |
| flow3gn | 0.992 [0.980, 0.999] | 0.792 [0.762, 0.825] | 1.0 / 0.97 / 0.95 / 0.97 |
| geowarp (MPII + Shyam only, 5 people) | 0.604 [0.570, 0.677] | 0.562 | – / – / 0.58 / 0.68 |

No new flow checkpoint was in `train/outputs/`: the only flow checkpoints are `flow_seed1` (flow4gn) and `flow_seed2` (flow3gn).

## What gives the edit away
**Grad-CAM enrichment** (how much of the detector's attention falls on a region, relative to the region's area; 1 = attention in proportion to area).

| Candidate | Iris | Lid / skin | Sclera | Seam | Outside the eye |
|---|---|---|---|---|---|
| mf5 | 4.1 | 2.4 | 1.4 | 0.4 | 0.07 |
| flow4gn | 2.0 | 2.3 | 2.1 | 0.8 | 0.3 |

- The detector looks inside the eye, not at the paste seam or the skin around it.
- Occluding one region at test time barely lowers the AUC (for example, the flow AUC stays at 0.93–0.99). The cue is spread across the whole eye.

**Single-feature AUCs, OURS vs REAL.** Below 0.5 means OURS has less of the feature than REAL.

| Feature | ST-ED (mf5 / mf11d) | Flow (flow4gn / flow3gn) |
|---|---|---|
| Sharpness of the eye vs the surrounding skin | 0.33–0.37 | 0.29–0.30 |
| Fine noise of the eye vs the surrounding skin | 0.36–0.40 | about 0.38 |
| Brightness of the eye vs the surrounding skin | 0.39–0.44 (eye darker) | about 0.5 |
| Seam gradient | 0.57 | 0.5 |

- **Both families:** the eye comes out blurrier and less noisy than the skin around it.
- **ST-ED only:** the eye is also darker, and there is a slight seam edge.
- Colour does not give either family away.

**Temporal behaviour.** The real reference is a 45-frame camera-look clip from the stress test.
- **ST-ED:**
  - Blinks are erased: 0 blinks in the output where the input had 1, and the eye-openness correlation with the input is −0.3 to 0.5.
  - Frame-to-frame flicker drops to 0.87–0.93 of the input, so the eyes are smoothed over time (a "dead stare").
  - Gaze jitter is sometimes higher than real (mf11d median 2.6–3.3° per frame vs 1.5–2.5°).
- **Flow:**
  - Blinks are kept (correlation 0.88–0.98) and flicker matches the input (1.00–1.03).
  - **The eyes are opened 7–13 % wider than the input** in every clip (eye-openness ratio 1.07–1.13), which is a visible "wide-eyed" look.
  - The 95th-percentile gaze jitter is sometimes higher (up to 10.5° per frame on the still clip, vs 5.4 on the real clip).
- **GeoWarp:** blinks kept, flicker 1.01, eye openness 0.99. Its temporal behaviour is the most natural of all the candidates.

## Checks by role
- **Data scientist:**
  - Each person contributes the same number of REAL and OURS frames, and no frame appears in both classes; the code asserts both.
  - Pairs match on head pose; the median head-pose gap was 0.2° in the local check.
  - C0 = 0.49 [0.47, 0.51], so the splits do not leak.
  - C1 = 0.50, so the pipeline itself (paste, JPEG) leaves no trace. One thing to watch: C1 per source is 0.63 on MPII and on Shyam, with only 4 people and 1 person behind those numbers.
  - The identity colour and sharpness cue AUCs are about 0.50, so lighting is matched between REAL and the OURS inputs.
  - C2 = 1.0 shows why this matching matters: unmatched sources would be detected trivially.
  - Caveat: the Columbia, EOTT and Shyam people were in the models' training data. MPII is the honest held-out source, and the result holds there (flow 0.93–0.95).
- **Mathematician:** CIs come from a bootstrap over people. MPII has only 4 people and Shyam 1, so their per-source numbers are indicative only. The GeoWarp CI comes from just 5 people.
- **ML engineer:**
  - Before the full run, a local check (<10 s) verified the data pools and that the eye mask lines up on the patches (sheet viewed).
  - A Kaggle smoke run then finished in 382 s; the full run took 2064 s.
  - One bug was found and fixed: re-reading the npz file inside the loop.
- **AI scientist:**
  - The detector is a strong trained adversary, and patch-level, so it is stricter than a human viewer. The meeting-codec AUC is closer to what a viewer can see.
  - Even at meeting quality, ST-ED is detected about 100 % of the time and flow 79 %.
  - The temporal cues are ones a human does notice: missing blinks, a frozen stare, wide eyes.
  - **GeoWarp's 0.60 is not comparable:** it was trained on only 246 images from 5 people, so its detector is much weaker. It needs a many-person run before it can be ranked against the others.

## What to fix first
1. **Drop ST-ED-style re-synthesis as the shipping path.** It is detected about 100 % of the time even at meeting codec, it erases blinks, and it changes iris and lid texture.
2. **Flow pixel-mover:**
   - Keep eye openness at the input's (penalise eye-openness ratio ≠ 1; the lid flow currently opens the eye).
   - Keep high-frequency detail: warp with bicubic or Lanczos sampling instead of bilinear, and/or re-inject the input's noise residual in the warped region. This targets the sharpness and noise AUCs of 0.29–0.38.
   - Add this detector as an adversarial or validation loss, since it is a ready-made selection metric.
3. **GeoWarp** has the most natural temporal behaviour. Run it on many people (it needs per-person calibration frames: Columbia or EOTT camera-look frames could serve) so it can be compared with the others.
4. **Benchmark gap:** the temporal detector is only stats, because the bundle has camera-look video of just one real person. A multi-person camera-look video set is needed to train a person-disjoint clip detector.
