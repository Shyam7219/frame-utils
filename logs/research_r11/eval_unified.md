# Unified scorecard for every EyeLock design (evaluation scientist, 19–20 Dec 2026)

Status: **the code is finished and validated against the old lab test. The full runs have not been done yet.**
- The Mac was swapping, so the user ruled out heavy compute on it.
- The full run is packaged as a private Kaggle T4 kernel in `proto/kaggle_eval/`. Nothing was created or pushed.
- Everything below marked "validated" was checked on the Mac with tiny jobs (under 1 minute, 2 threads) or by replaying existing per-frame rows.

## 1. What it is
- `bench/unified/` is one harness. Every candidate plugs in through a small adapter (`adapters.py`):
  - an adapter has `space`, `edit(img, meta) -> img`, and optional `calibrate(...)` and `reset()`.
  - `space` is `eye256`, the FAZE two-eye patch (256x64, f 1300, d 600), or `crop512`, the GazeNeRF-style crop (f 1400, d 680) that LP and GeoWarp use.
- The harness owns everything else: normalisation, paste-back, judges, metrics and statistics. So every design is scored the same way.
- Adapters available now:

| spec | what |
|---|---|
| `ident=identity` | unedited input (the "before" row) |
| `NAME=onnx:models_ours/X.onnx` | ST-ED family ONNX (`image, target -> redirected, gaze`), using the ours_bench protocol (equalised input, colour-matched output) |
| `NAME=pt:path.pt` | ST-ED checkpoint via `train/export_onnx.Redirector` (read-only import) |
| `geowarp=geowarp` | `proto/geowarp` pure warp. Use `geowarp=geowarp:raw` to switch off the One-Euro filter in clips. |
| `lp=pre:crop512:outputs.npz` | precomputed outputs from LivePortrait or any GPU method. The npz key is the sample id, the value is jpg/png bytes. |

- A future flow model needs one class with `space` and `edit`.
- Per-user methods may calibrate **only on that person's real camera-look "calib" frames, never on test frames**:
  - GeoWarp uses Shyam's stored `user.json` on his sets.
  - For MPII people it fits iris radius and camera-look iris position on their calib frames, with the scalar lid model.
- Locked Gaze is **not** wired in, per the rules. Its numbers are quoted from `bench/ours_results.json`.

## 2. Sets (`datasets.py`)

| set | people | test frames | camera-look reference | judges |
|---|---|---|---|---|
| `mpii` | p11, p12, p13, p14 (default 100/person) | 400 | real frames with true gaze < 3° from the camera, not in test, ≤ 40/person. Even ones go to calib, odd ones to ref. | ST-ED EvalNet R50 (`sted`), ETH-XGaze R18 (`eth`), L2CS R18 (`l2cs`, affine-calibrated on unedited frames) |
| `shyam` | Shyam, `logs/lp_truth/crops.npz` | 40 dots1 (`ks12` flags the 12 LP/GeoWarp frames) | 68 camera-look crops (calib = ref = all of them, the LP/GeoWarp protocol) | `eth`, `l2cs` on the 512 crop (the same code as `proto/geowarp/common.judge1/2`) |
| `video` | Shyam, `video.npz` | 60 consecutive reading frames | shyam ref | `eth`, `l2cs` |
| `stress` | Shyam, `logs/stress_test/raw.mp4` (head motion) | 4 clips x 45 consecutive frames: read_still, read_turns, read_nods, fast_shake | `camera` segment (even = calib, odd = ref) | `eth`, `l2cs` |
| `sj40` | 40 unseen SaccadeJS webcam people x 4 frames | 160 | none (no labels) | `sted`, `eth`, `l2cs` (absolute only) |

**Which people are really held out:**
- r11, r12 and mf11d never train on MPII p11–p14: p11/p12 are VAL, p13/p14 are LAB.
- **mf5_acc1 trained on p11/p12**: in round 5, VAL was p13/p14. So for mf5 use only the p13/p14 per-person numbers. Its checkpoint was also *selected* on p13/p14, which makes it slightly optimistic.
- EOTT (30 people) and Columbia (56 people) are **not usable as held-out sets**:
  - every round since r5 trains on all of them;
  - Columbia on disk is eye strips only, and the face-level judges cannot read those.
- sj40 is the only large unseen-people set. Shyam's own frames are "personal", not held-out: rounds 9 and later train on his other recordings.

## 3. Metrics (per set, per judge; `scorecard.py card`)
1. **Eye-contact error with 95% bootstrap CIs.** Two CIs are given:
   - `ci_frames`: frames resampled, people fixed;
   - `ci_people`: two-stage cluster bootstrap, people then frames. This is the one that generalises.
   The error itself is reported two ways:
   - `abs`: distance to (0,0) (MPII, sj40);
   - `rel`: distance to *the same person's median judge reading on real camera-look frames*. This cancels the judge's per-person bias and is the LP/GeoWarp protocol, now applied to MPII as well.
2. **Error decomposition (`decomp_abs`, `decomp_rel`):** global bias, per-person bias, leakage, residual noise, as RMS and share. Leakage is the common within-person slope of output on the true input gaze. Also reported: `leak_vs_truth` and `leak_vs_judge_in` slopes and r per axis, plus the mean output (bias).
3. **Floors:**
   - `floor_loo`: each real camera-look frame scored against the median of the others;
   - `floor_camlook_vs_truth`;
   - `floor_all_frames_vs_truth`.
   From these: `ratio_to_floor`, `remaining` = (err − floor)/(before − floor), and `below_floor_flag`. A flagged score is suspect (possible judge gaming).
4. **Temporal (video, stress per clip):** `eye_change_per_frame_in/out` (the GeoWarp/LP flicker number) and `jitter_in/out` (median frame-to-frame change of each judge's reading).
5. **Realism proxies** inside the eye mask of the 256x64 patch: Laplacian variance (sharp), grey std (contrast), 20th-percentile grey (iris darkness) and 95th percentile (sclera). Each is reported as output/input and as output/real-camera-look median (and input/real for scale).
6. **Speed and encoder estimate:** `ms_edit_median`, and for the ST-ED family the spread of the encoder's own gaze estimate (the "dead estimator" check).
7. **`compare A B`:** paired per-frame differences on identical frames, frame and people CIs, and the minimum detectable effect at 80% power (`mde_*`).

## 4. Validation (done on the Mac)
- **Inputs, from the cache built for MPII p13/p14, 60/person (the exact ours_bench frames):**
  - judge floor on unedited frames vs truth: `sted` **7.91**, `eth` **9.40**;
  - `bench/ours_results.json` has floor_j1 7.91 and floor_j3 9.40, so these match exactly.
- **Per frame, smoke test of mf5_acc1 on 6 frames:**
  - the output readings of both judges equal `scientist_files/rows_mf5.json` to 0.01°;
  - so the adapter, paste-back and judges reproduce the old bench bit-for-bit.
- **Summary maths, replaying the scientist's per-frame rows through `summarise` (`logs/unified/legacy_*.card.json`):**

| p13+p14, 120 frames | sted abs (CI frames / CI people) | eth abs | sted rel to own camera-look | decomposition sted: bias / person / leak / noise (total) | yaw slope vs truth |
|---|---|---|---|---|---|
| mf5_acc1 (shipped) | **6.98** (6.34–7.66 / 6.17–7.68) | **10.57** | 7.78 | 3.64 / 2.71 / 3.86 / 5.16 (7.88) | 0.314 |
| mf8_acc1 | 7.37 (6.69–8.07 / 6.61–8.10) | 10.93 | 7.93 | 3.66 / 2.76 / 4.95 / 4.92 (8.35) | 0.408 |
| mf10_acc4 | 7.58 (6.94–8.21 / 6.33–8.75) | 11.07 | 8.41 | 4.62 / 3.09 / 4.09 / 4.79 (8.40) | 0.327 |

  - These equal the earlier reports: 6.98 / 10.57, bias 3.64, person bias 2.71, total 7.88, yaw slope 0.31 / 0.41 / 0.33.
  - Leakage and noise split slightly differently from scientist.md (4.55 / 4.57). This decomposition uses the *within-person* slope; scientist.md used a pooled slope. The totals are the same.
- **New on MPII: the real camera-look floor.**
  - Leave-one-out on real camera-look frames (p13/p14) is **3.0° (sted) and 3.5° (eth)**. Scored against their own truth, those frames read 7.2° and 10.7°.
  - Before any edit, the relative error is 12.6° / 12.5°.
  - So mf5 removes about (12.6 − 7.8)/(12.6 − 3.0) = **50% of the correctable error** (`remaining` ≈ 0.5).
  - Locked Gaze's 3.45 absolute is well below the 7.2° that the same judge gives *real* camera-look frames, which confirms "cleaner than real".
- **Not yet validated (needs the Kaggle run):**
  - the GeoWarp numbers on `shyam`: they should reproduce about 6.7 / 6.1 median on ks12;
  - clip flicker of about 1.37 vs 1.35 input;
  - the stress, sj40 and mf11d rows.
  The adapter imports and the set construction were checked: shyam has 40 test frames with 12 ks12, stress 221 entries, sj40 160.

## 5. What difference is detectable
From the paired mf5_acc1 vs mf10_acc4 comparison (`cmp_legacy_mf5_acc1__legacy_mf10_acc4.json`):
- **Frame level (same 120 frames, 2 people):**
  - the difference is +0.61° (CI 0.31–0.91);
  - MDE is about **0.43°**;
  - but this only says "these two weights differ on these frames".
- **People level, 2 people:**
  - the CI is −0.17 to +1.27, so not significant;
  - the per-person differences are 0.06 and 1.15.
  - With per-person difference SD ≈ 0.8°, the MDE is about 2.8·0.8/√n: **≈1.6° with 2 people, ≈1.1° with 4 (p11–p14), ≈0.35° with sj40's 40 people** (absolute only).
- **Seed noise of 0.5–1.3° adds on top of this.** No test set removes it.
  - **Rule:** call a recipe better only if (a) its people-level CI on mpii p11–p14 excludes 0 and (b) it holds for ≥ 3 seeds.
  - The optional mf5_acc2–4 in the manifest let the Kaggle run measure the seed SD on the bigger set.
- **Rule:** always check two judges and never tune on `l2cs`, the held-out judge.

## 6. How to run
- **Kaggle (heavy runs go here):**
  1. Stage the folder with `sh proto/kaggle_eval/stage_dataset.sh <dir>`. It only copies the files listed in `proto/kaggle_eval/upload_manifest.txt`, about 1.0 GB (+0.44 GB with the optional seeds).
  2. Create the private dataset `eyelock-eval-bundle` from that folder.
  3. Fill the username into `proto/kaggle_eval/kernel-metadata.json` (private, T4, internet on for pip).
  4. Push `run_eval.py`.
  It runs:
  - the legacy p13/p14 check;
  - then ident, mf5_acc1, mf11d_acc4m, mf11d_acc4 and geowarp on all sets;
  - then `compare mf5_acc1 X`.
  Download `/kaggle/working/unified/*` into `logs/unified/`.
- **Locally (light only):**
  - `UNI_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python bench/unified/scorecard.py run --cand NAME=KIND:ARG --sets mpii --limit 6` (smoke)
  - `scorecard.py card NAME` and `scorecard.py compare A B` only re-read JSON, so they are cheap.
- **Files to upload (sizes):**

| group | files | size |
|---|---|---|
| code | `bench/unified/` | 152K |
| | `proto/geowarp/` | 96K |
| | `train/export_onnx.py` | 4K |
| | `benchdata/STED-gaze/` (pt adapters only) | 484K |
| judges | `eth_xgaze_resnet18.onnx` | 43M |
| | `resnet18_gaze.onnx` | 43M |
| | `sted_weights/at_step_0140000.pth.tar` | 90M |
| | `face_landmarker.task` | 3.6M |
| | `sfm_face_coordinates.npy` | 4K |
| data | `MPIIFaceGaze_supplementary.h5` | 12M |
| | `MPIIFaceGaze/p11` | 61M |
| | `MPIIFaceGaze/p12` | 49M |
| | `MPIIFaceGaze/p13` | 47M |
| | `MPIIFaceGaze/p14` | 59M |
| | `logs/lp_truth/crops.npz` | 8.3M |
| | `logs/lp_truth/video.npz` | 89M |
| | `logs/geowarp/user.json` | 8K |
| | `logs/geowarp/obs_cache.npz` | 1.1M |
| | `logs/stress_test/raw.mp4` | 27M |
| | `logs/stress_test/segments.json` | 4K |
| | `data_raw/sjtest/` | 11M |
| models | `mf5_acc1.onnx` | 147M |
| | `mf11d_acc4m.onnx` | 147M |
| | `mf11d_acc4.onnx` | 147M |

## 7. Caveats
- MPII absolute numbers are "agreement with a judge". Prefer `rel` and `remaining`, which are tied to each person's real camera-look frames.
- The `l2cs` calibration on MPII is fitted on the unedited test and reference frames (input side only).
- On MPII, GeoWarp runs without a per-person lid model (no dot sweep). It is a weaker variant than on Shyam.
- The temporal metrics measure the raw model, without the live app's EMA and gating. `bench/finish_eval.py` remains the app-level test.

## 8. Update 23 Dec: `cal:` wrapper, and a bug fix in the video set
- **The `cal:` wrapper.** New spec form `NAME=cal:<inner eye256 spec>`, for example `m5c=cal:onnx:models_ours/mf5_acc1.onnx` or `f4c=cal:flow:/path/flow_seed1_best.pt:gn`.
  - **What it fixes:** on the stress video the ST-ED models overshoot pitch upward (l2cs about 11 → 20–23°).
  - **How it works:**
    - Per person, it uses only that person's camera-look calib frames, the same frames GeoWarp gets.
    - It finds a target offset so that editing a camera-look frame leaves its gaze unchanged.
    - Gaze is measured with the training estimator `train/outputs/gaze/gaze_best.pt` (`$UNI_FLOW_GN`), never with a judge.
    - The update is a fixed point: `off += median g(edit(calib, tgt − off)) − median g(calib)`, with 4 passes (`$UNI_CAL_ITERS`) and the offset capped at ±15°.
    - The secant variant overshot on 20 noisy frames, so it is opt-in only (`UNI_CAL_MODE=secant`).
  - **Self-check** (mf5_acc1 on MPII p13/p14 calib frames, 10 and 20 frames, CPU, under 1 minute):
    - offsets came out about (+6.2, −1.9)° and (+8.1, +3.1)° (pitch, yaw);
    - the residual fell from 4.3–5.0° to under 0.5° by pass 3–4.
    - So mf5 does push camera-look eyes upward by about 5–8° as measured by the training estimator.
  - **Where it runs:** `mpii`, `shyam`, `stress` and `video` provide calib frames. `sj40` has none, so `cal` (and GeoWarp) are skipped there.
- **Bug fixed.** The `video` set had no calib frames, so in kaggle2 **GeoWarp's video rows are the unedited input**: out == in, `remaining` 1.0. Its kaggle2 video numbers are invalid.
  - `run_set` now calibrates `video` on the shyam camera-look frames, which come from the same session.
