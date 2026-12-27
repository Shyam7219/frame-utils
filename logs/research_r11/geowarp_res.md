# R11: GeoWarp + residual network (computer-vision engineer, 19-20 Dec 2026)

**Scope:** a small bounded residual net on top of GeoWarp (`proto/geowarp/`). This note covers the data builder, model and training script (Kaggle-ready), a tiny local sanity run, and the recording plan.

**Rules followed:**
- No camera, no Kaggle push, no `.env` or token reads.
- No shipped files touched, and nothing under `train/kaggle_twoeye/` or `train/orchestrator.py`.
- Code is in `proto/geowarp_res/`; outputs are in `logs/geowarp_res/`.
- Partway through, the Mac began swapping (8 GB RAM, load 30-44). I stopped all local training. Under the new rule, only tiny smoke tests ran locally (2 threads, under 1 min). Real training is meant for Kaggle (launch steps at the end).

## TL;DR
- **Built and verified:**
  - **Data builder:** 294 LivePortrait (LP) teacher pairs plus 675 self-supervised round-trip pairs, plus the 12 GeoWarp benchmark frames as a judge-only test set.
  - **Model:** 0.39M params by default, or 0.10M in the lite width (now the default).
  - **Training script:** runs locally and on Kaggle, and ends with ONNX export.
- **Identity at start is exact:**
  - The untrained net's output equals GeoWarp to 0.000000 grey levels.
  - On the 12 dots1 frames it scores **6.73° / 6.07°** (judge1 / judge2), the same as GeoWarp `full_ref`.
- **Loss goes down, but only a little has been shown so far:**
  - Local sanity run: 20 steps, batch 4, CPU, 160-sample subset (that is all the swapping Mac allowed).
  - Train loss vs GeoWarp ratio: **0.943**.
  - Held-out val ratio: **0.987**. Self-supervised val 0.00561 → 0.00521 (-7%); LP val 0.03521 → 0.03511 (-0.3%).
  - Judges on the 12 frames: 6.69° / 6.08°, i.e. **no change yet.** This is expected after 20 steps and proves nothing either way.
- **Not achieved locally: latency.**
  - The 0.39M-param config is 1.32 GMAC on the 128x256 window. On this loaded Mac CPU with 2 threads it ran 56-76 ms (onnxruntime / torch). That is far over the 3 ms budget.
  - Lite width (8,16,32,64): **0.37 GMAC**, now the default. Lite at half resolution (64x128): 0.09 GMAC.
  - 3 ms is realistic only on the ANE (Core ML) or GPU, and with the lite or half-resolution config. Latency was not measured on the ANE.
- **Honesty flags:**
  1. **The LP pairs were already filtered with judge2 upstream** (`lp_pairs.py`: keep only if judge2 is within 4°). Training on them makes judge2 a weaker held-out judge, even though judge2 is never called in my builder or trainer and never used for checkpoint selection.
  2. **LP targets differ from the real eye in texture, not only in shape.** In the eye region, mean L1 from the real input to the LP target is 8.9 grey levels; from the GeoWarp output to the LP target it is 8.7. So GeoWarp is only slightly closer to LP than the raw input is. That is why the LP loss is computed mainly on blurred images (shape level), and the residual is capped at ±0.12 (about ±30 grey levels).
  3. **The self-supervised pairs teach GeoWarp round-trip clean-up, not the real lid and eye-shape cue.** The "away" image is also made by GeoWarp. The real lid cue can come only from the LP pairs and from a new real recording (plan below).

## What was built
| file | what it does |
|---|---|
| `proto/geowarp_res/build_data.py` | Builds `logs/geowarp_res/data.npz` (210 MB). Works in GeoWarp's native 512 GazeNeRF crop, on a fixed two-eye window: rows 144-272, cols 128-384 (128x256). It replaces `common.judge1` and `common.judge2` with functions that raise, so no judge can be called. |
| `proto/geowarp_res/model.py` | `GeoRes`: a 4-level U-Net. Formula and inputs below. |
| `proto/geowarp_res/train.py` | Trains on a CUDA, MPS or CPU device. Checkpoint = lowest masked validation loss; no judge involved. Every log line also prints the identity (GeoWarp) loss, so a ratio below 1 means better than GeoWarp. Ends with ONNX export and a batch-1 latency measurement. Thread count is capped (`THREADS`, default 2); `--subset` is for small local sanity runs. |
| `proto/geowarp_res/eval_judges.py` | **Final evaluation only.** Pastes the window back into GeoWarp's 512 output and scores both judges on the 12 dots1 frames, using the same protocol as `step2_eval.py`. Also runs an identity check (untrained net = GeoWarp), ONNX export and latency. Writes `logs/geowarp_res/eval_judges.json` and `eval_grid.jpg`. |
| `proto/geowarp_res/kaggle/` | `geowarp_res_train.py` (a copy of `train.py`) plus a `kernel-metadata.json` template (private, GPU, no internet). |
| `logs/geowarp_res/kaggle_dataset/` | `data.npz` (hard link, 209.5 MB, no extra disk use), `model.py` (3 KB), `dataset-metadata.json`. **Total upload about 210 MB.** |

**Model output formula** (`GeoRes`):
```
out   = geo + [S(geo, id + dflow) - S(geo, id)] + res
dflow = 2 px  * tanh(.) * gate
res   = 0.12  * tanh(.) * gate
```
- The two S() terms are the same bilinear operation, so with a zero-initialised head the output equals GeoWarp bit-exactly.
- `gate` is GeoWarp's moved region, dilated by 7 px and blurred. Outside it the field is exactly the identity, so there is no seam.
- Inputs: real window, GeoWarp window, (geo − src), GeoWarp's feathered backward flow, and the gate (12 channels).

### Data (`logs/geowarp_res/data_build.json`)
**LP teacher pairs:** 294, of which 45 are validation.
- Inputs are the 512 crops from `logs/lp_src_upload/lp_src.npz` (sessions `mydots_mac`, `mydots_mac_2`).
- LP's 256x64 FAZE target is mapped back into the 512 crop through the stored homography M; the loss mask is the patch footprint.
- **Alignment check:** my FAZE patch of the real crop vs LP's stored input patch differs by a median of 0.89 grey levels (JPEG noise only). 0 pairs dropped.

**Self-supervised pairs:** 675 (227 real camera-look frames × 3), of which 105 are validation. Per pair:
- GeoWarp moves the real camera-look iris away by d ~ U(±3.5, −1..+3.5) px.
- MediaPipe and the limbus fit are re-run on that synthetic image.
- GeoWarp brings the iris back to the frame's own eye-local iris position. The target is the real frame.
- **Round-trip check** (first 120 pairs, gate region): GeoWarp output vs target is 1.95 grey levels, against 2.46 for the "away" input. GeoWarp is closer on 86% of pairs. So there is a real, learnable residual.
- Caveat: the builder's all-pairs summary (1.61 vs 1.62) uses a larger mask and differs; I did not reconcile it.

**Per-session calibration:** exactly GeoWarp's protocol (median eye-local iris on that session's camera-look frames). rho is 11.4-11.6 px vs 12.7-12.8 px on reading_dots. The lid model is reused from `logs/geowarp/user.json` (same person, other session).

**Split:** the last 15% of each session in time order is validation, so it is not a random split.

**Test set:** the 12 dots1 frames of `logs/lp_truth/crops.npz`, from a different recording than all training data. All 12 lie inside the window.

**Columbia Gaze (option 3): not used.** `data_raw/columbia/*.npz` holds only 256x64 FAZE patches. GeoWarp needs the 512 face crop plus MediaPipe landmarks, so using Columbia means re-cropping from `data_raw/columbia_src`. That is about 5,880 images through MediaPipe, a Kaggle job, not a Mac job. Its exact same-head-pose pairs would be the cleanest "real shape cue" supervision for the general model.

## Sanity run (`logs/geowarp_res/sanity/train_log.txt`, `logs/geowarp_res/eval_judges.json`)
| | GeoWarp (identity) | after 20 steps |
|---|---|---|
| init: max \|out − GeoWarp\| | 0.000000 grey levels | - |
| train loss ratio vs GeoWarp | 1.000 | **0.943** |
| val LP / self-sup loss | 0.03521 / 0.00561 | 0.03511 / 0.00521 |
| dflow max on val | 0 | 1.87 px (inside the ±2 bound) |
| judge1 / judge2 on the 12 dots1 frames (median) | 6.73 / 6.07 | 6.69 / 6.08 |

A full-data CPU run was attempted earlier and was far too slow (no 50 steps in 7 min while swapping). An MPS run crashed inside Metal (`NSException` in the abs backward) under the same memory pressure. Both were stopped.

## Risks for the Kaggle run and how to read its results
- **Over-fitting LP texture:** 294 pairs only.
  - The blur-level loss and the ±0.12 residual cap limit it. Still, inspect `eval_grid.jpg` (columns: reading | GeoWarp | GeoWarp+res) for an LP-style "painted" eye.
- **Judge gaming:** GeoWarp's gain-2 test showed both judges can be fooled by overshoot.
  - The ±2 px bound limits this, but a judge drop must be confirmed by eye on the grid.
  - Judge2 is weaker evidence here (see the LP filter leak). Any judge2 gain below about 3.2° (the camera-look leave-one-out floor) is suspect.
- **Recommended clean held-out check:** score with a third gaze model never involved in LP filtering (for example our own `models_ours` estimator), in addition to judge1 and judge2.

## New recording needed (whole-screen dots), plan
**Why:** today's data only covers the top band of the screen, near the camera. rho_rot is not identifiable (7, 12 or 22 px depending on the method), and upward moves of 8 px or more break the warp (`geowarp_C.md`). Recording one minute of real camera-look vs real dot frames also gives *real* pairs for the residual, not just synthetic or LP ones.

1. **Setup:** same chair, distance and light as a normal call. Laptop at the usual height. No glasses change between segments.
2. **Camera-look anchors:** 3 s looking straight into the lens, done 5 times spread through the session (start, after each block, end). Also once with the head turned about 10° left, about 10° right and about 10° down. This gives a per-session target and the head-pose term.
3. **Dot grid:** 7 columns × 5 rows covering the **whole** screen, edge to edge and including the bottom rows (vertical gaze down to about −20° to −25°).
   - Each dot is held 1.2 s, with frames used only from the last 0.6 s.
   - Show the grid twice, in a different random order each time.
   - About 90 s in total.
4. **Smooth pursuit:** one slow Lissajous sweep over the full screen, about 20 s. It gives dense sweep data for fitting the lid coupling and a temporal-consistency test clip.
5. **Blinks:** 5 deliberate blinks at the end, to train or verify blink gating.
6. **Log per frame:** dot pixel position, screen size in cm, camera offset in cm (as in `data_raw/mydots_mac*/labels.json`), plus the raw 720p video, so `truth_crops.py`-style crops can be rebuilt.
   - Note: `face_model.txt` is currently missing from disk and must be restored for the GazeNeRF crop.
7. **Use of the recording:**
   - (a) Refit rho_rot, the lid model B and the vertical limit.
   - (b) Make **real residual pairs**: each dot frame paired with the camera-look anchor nearest in time and head pose. Use a loss tolerant to misalignment (blurred L1), at a low weight.
   - (c) Re-run LP pairs on it with a **judge1-only** keep rule. That keeps judge2 truly held out.
   - (d) Hold out one grid repetition as the test set.

## Kaggle launch steps (not pushed; run from the repo root)
1. **Optional data rebuild**, only if GeoWarp or the data change. Do not run it on the Mac under the current rule: it takes about 3.5 min CPU plus MediaPipe. `data.npz` is already built.
   ```
   .venv/bin/python proto/geowarp_res/build_data.py --k 3
   ln -f logs/geowarp_res/data.npz logs/geowarp_res/kaggle_dataset/data.npz && cp proto/geowarp_res/model.py logs/geowarp_res/kaggle_dataset/
   ```
2. **Set the account:** pick which own account to use and edit the `id` in **both** of these files (template uses `KUSER1`):
   - `logs/geowarp_res/kaggle_dataset/dataset-metadata.json`
   - `proto/geowarp_res/kaggle/kernel-metadata.json` (its `dataset_sources` entry too)
3. **Upload the private dataset (about 210 MB):**
   ```
   kaggle datasets create -p logs/geowarp_res/kaggle_dataset --dir-mode zip
   ```
   To update it later, use `kaggle datasets version -p logs/geowarp_res/kaggle_dataset -m "rebuild" --dir-mode zip`.
4. **Push the kernel** (private, GPU). Defaults on Kaggle: 6,000 steps, batch 16, lite width 8,16,32,64.
   - For the wider net, set `GR_WIDTH=16,32,64,96` at the top of the script, or change the default.
   - First refresh the copy: `cp proto/geowarp_res/train.py proto/geowarp_res/kaggle/geowarp_res_train.py`
   ```
   kaggle kernels push -p proto/geowarp_res/kaggle
   kaggle kernels status <account>/eyelock-geowarp-res
   kaggle kernels output <account>/eyelock-geowarp-res -p logs/geowarp_res/kaggle_out
   ```
   Outputs are in `out/`: `best.pt`, `last.pt`, `train_log.txt`, `train_summary.json`, `georesidual.onnx`.
5. **Final judge evaluation**, about 30 s locally at 2 threads, or on Kaggle if the Mac must stay idle:
   ```
   OMP_NUM_THREADS=2 .venv/bin/python proto/geowarp_res/eval_judges.py logs/geowarp_res/kaggle_out/out/best.pt
   ```
   Read `eval_judges.json` and look at `eval_grid.jpg` before believing any judge number.

## Files
- **Code:** `proto/geowarp_res/{build_data.py, model.py, train.py, eval_judges.py}`, `proto/geowarp_res/kaggle/{geowarp_res_train.py, kernel-metadata.json}`
- **Data:**
  - `logs/geowarp_res/data.npz` (full)
  - `logs/geowarp_res/data_sanity.npz` (208-sample subset, 105 MB; can be deleted)
  - `logs/geowarp_res/kaggle_dataset/`
- **Results:** `logs/geowarp_res/data_build.json`, `build_data.log`, `sanity/train_log.txt`, `sanity/best.pt`, `eval_judges.json`, `eval_grid.jpg`, `georesidual.onnx` (sanity checkpoint)
