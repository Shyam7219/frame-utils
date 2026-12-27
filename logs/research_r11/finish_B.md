# finish_B: Locked-Gaze-style "finishing" for our own pipeline (eyelock_ours.py), opt-in

Date: 19 Dec 2026. Offline only: no camera was opened, nothing was pushed or committed, no Locked Gaze (LG) code or weights were used.
LG ideas were re-implemented from the public description in researcher.md and analyst.md. No AGPL code was copied, and `live/` is untouched.

## TL;DR
- **New path:** `EYELOCK_FINISH=1` (or `Pipeline(finish=True)`). It is **off by default**.
- **Flag off is byte-identical to the shipped code.** I checked 400 frames: 200 from reading_dots and 200 from stress_test (head turns). All 400 have the same MD5 as `git HEAD`, so 0 frames differ. I checked twice, the second time after the final edit.
- **What got better:**
  - **"Too sharp" is fixed.** Inside-eye sharpness vs the real eye: stress test **228 % → 99 %**, reading 101 % → 100 %, meet_rec3 129 % → 100 %.
  - **Shake with head motion is about 10–20 % lower** on the MediaPipe iris measure. Stress test overall step 0.51 → 0.46 px. Read-turns 0.71 → 0.55, nods 0.63 → 0.50, fast shake unchanged (0.56 → 0.59).
  - **Blinks pass through.** Eye-strip difference from the real blink: 0.42 → 0.12 grey (reading), 0.46 → 0.19 (stress).
  - **Brightness and iris darkness are closer to real.** Eye mean 98.4 → 100.6 %; dark-iris level 96 → 98 % on reading. The old pipeline made the eye area slightly too dark.
  - **About 10 ms per frame faster.**
- **What got worse:**
  - **Gaze correction on the clean reading recording.**
    - ETH judge: 3.28° → 4.11°. Input is 6.88°, so new still removes about 2/3 of the error; old removed about 4/5.
    - Judge2: 3.65° → 4.21°. Input is 4.34°.
    - On the stress recording, new is slightly better than old (j1 7.42 → 7.06, j2 8.40 → 8.15). There both old and new are no better than the input (7.71 / 6.87).
  - **Steadiness on the tracker-free measure.** The dark-pixel centroid is steadier with old: reading 0.25 vs 0.32 px, stress 0.33 vs 0.40 px.
  - **Colour.**
    - The redrawn iris is now often slightly too light and grey: stress dark-iris level 105 %, contrast 92 %.
    - Some frames show an olive or bluish iris tint (see the stills).
    - The old pipeline instead had crunchy halos (the "sticker" look).
- **Verdict:** this is not ready to replace the shipped behaviour. The finishing fixes the over-sharpening, the blink and the lid halo. The remaining problems trace back to the model itself:
  - On this user's dim webcam footage it renders a dark, blurry, teal-tinted eye (the raw output was inspected).
  - Its own gaze estimate is almost constant, about −7° pitch whether the user looks at the camera or reads. That killed the purest LG-style "difference" composite (see "Recon variant" below).

## How to enable
```
EYELOCK_FINISH=1 .venv/bin/python eyelock_ours.py            # live (only after the user says "ready")
```
- **In code:** `O.Pipeline(finish=True)`.
- **Knobs:** they are all in the `FIN` dict in `eyelock_ours.py` (lines 28–35).
- **Offline test kit (new file, bench/finish_eval.py):**
```
FIN_THREADS=2 .venv/bin/python bench/finish_eval.py run    logs/reading_dots new     # also: input | old | new_recon | new_euro ...
FIN_THREADS=2 .venv/bin/python bench/finish_eval.py report logs/reading_dots old,new  # report.json + side_by_side.mp4
.venv/bin/python bench/finish_eval.py speed logs/reading_dots new 200                  # latency, run alone
.venv/bin/python bench/finish_eval.py ident logs/reading_dots <HEAD copy of eyelock_ours.py> 200   # flag-off byte check
```
`finish_eval.py` deliberately does NOT import `gaze_bench` / `webcam_bench`, because those load the Locked Gaze Core ML models. The two judges are re-implemented in it.

## 1. Our pipeline vs the LG pipeline steps
Line numbers below refer to HEAD `eyelock_ours.py`, which equals the flag-off code today shifted by +57 lines.

| LG step | Ours (shipped) | Status |
|---|---|---|
| Normalisation: SQPnP on 13 points, f=(W/2)/tan40°, origin = mid-eye, K'=1300, d=600, 256×64 | L61–L68, L73: same. Training uses the same construction, `train/kaggle_twoeye/inner_twoeye.py` L36–L41 (MPII intrinsics + MPII head pose instead of MediaPipe), and the same luma equalisation (L74 vs training L127) | **Same.** Missing: the LM refinement after SQPnP (added in finish). The LG −0.5 mm origin offset is not added (negligible). |
| One-Euro filter on landmarks | Raw MediaPipe points every frame (L60) | **Missing** (added; see results) |
| Kalman face box + reset on jumps | MediaPipe VIDEO-mode tracking, no own box filter | **Different by design.** The reset-on-jump idea was added inside the One-Euro filter. |
| Smooth gating: gaze 20–30°, head yaw 25–30°, pitch 15–25°, quintic smoothstep | Hard boolean: \|pitch\|, \|yaw\| < 28° and eye-open > 0.14 (L69–L70). No gaze-angle gate. | **Different** (added) |
| Rate limit 0.1–0.2 per frame | Linear ±0.15/frame (L71) | Similar (finish: +0.1 / −0.2) |
| Blink pass-through, EAR < 0.65 × running mean | Only absolute openness < 0.14 (L69). Fades the whole correction at 0.15/frame, about 7 frames, so a 3–5 frame blink is mostly painted over. The EMA (L93) also drags the drawn open eye into the blink. | **Missing** (added) |
| Composite only (decoded − patch) inside a feathered UNION of old+new eyelid masks; mild 3×3 sharpen; no colour correction; ROI inverse warp | Full paste of: decoded, per-eye per-channel mean/std colour match (L86–L91), strong unsharp **1.5** (L92), EMA **0.85** of the whole drawn eye (L93–L94). Inside dilate-7 + σ2 of the **original** lid polygon only (L80–L82, L95–L96). Two full-frame 1280×720 warps (L97–L100). | **Different.** Note that residual-add with alpha is mathematically equal to alpha-paste. The real differences are the sharpening, colour handling, mask and EMA. Our model has **no eyelid-landmark output**, so the "new eyelids" mask has to be approximated. |

## 2. What the finish path does (`Pipeline._finish`, eyelock_ours.py L160–L281, own code)
1. **Landmark One-Euro filter (`FaceEuro`).** Every point shares one cutoff, driven by head speed in inter-ocular distances per second, so the face shape stays rigid. The filter resets on a jump of more than 0.5 IOD or a size change of 20 % or more. **Default OFF** (`euro_min=None`): it did not help in testing (see results). Turn it on with `FIN["euro_min"]=1.0`.
2. **Normalisation:** same as training, plus `solvePnPRefineLM`.
3. **Blink:** EAR on the raw points below 0.65 × running mean (the mean is frozen during blinks), or below 0.15. The correction drops to 0 instantly and returns at +0.25 per frame. The temporal memory is cleared, so no closed-eye drawing is carried past a blink.
4. **Gating:** quintic smoothstep on head pitch 25→30°, yaw 25→30°, and the model's observed gaze 25→35°. Rate-limited at +0.1 / −0.2 per frame.
   - I did not use LG's 15–25° pitch range: our measured head pitch at rest is 10–13° (reading_dots camera segment, median 10.3°).
   - A 25–30° gate gave better gaze than LG's range in tuning (dots1 j1 3.51 vs 3.71).
5. **Colour without the stats paste:**
   - The model output is mapped back from equalised luma to camera luma with the exact inverse of this patch's `equalizeHist` LUT.
   - Inside the eye opening only (soft mask), luma mean and contrast are matched to the real eye.
   - Chroma is taken from the real eye's own palette as a function of brightness: its dark pixels give the iris colour, its bright pixels the sclera colour. Saturation is damped, plus 20 % of the model's own colour detail.
   - Skin keeps camera colours. A per-eye skin-ring tint offset is removed from the change.
6. **Sharpness, closed loop on the final frame.** The inside-eye Laplacian variance of the output is compared with the real eye, and the unsharp amount is adjusted between −1 (soften) and 2.5, at most 0.05 per frame.
7. **Composite the change only.** `delta = decoded − camera patch` is applied inside:
   - the real lid polygon, UNION
   - the pixels near the lids where the model changed more than 6 grey levels (this approximates the "new eyelids").
   - The mask is dilated with a 5×5 cross ×2 and feathered with a 15×15, σ3.4 Gaussian.
   - The delta has an EMA of 0.85 in face-locked patch space, which is off during blinks.
   - The delta alone is inverse-warped into the eye ROI and added to the camera frame.
8. **Debug hook:** `FIN["debug"]=True` stores the patch, decoded patch, delta and alpha.

### Variants tried and rejected (be careful with these)
- **"recon" variant: decoded(target) − decoded(own gaze).**
  - This is the "change only" composite in its purest form. On reading_dots it corrected far less: dots1 j1 6.53° vs old 2.84° vs input 8.02°.
  - Reason: the model's gaze estimate barely moves, staying around −7.5° pitch at camera-look AND while reading. So the "change" is a constant small upward shift.
  - It also doubles model time (+63 ms).
  - It is kept as `FIN["delta"]="recon"`, but it is useless with the current model.
- **Per-channel mean/std colour match over a wide mask** (round 2): it produced teal irises and orange lid rings.
- **Mean-chroma shift:** it gave yellow sclera.
- **Motion-adaptive EMA 0.5:** it gave more shake than a constant 0.85 (stress read_turns mp step 0.63 vs 0.58).
- **One-Euro (1 Hz + 6/IOD·s, and 0.5 Hz + 3):** it gave slightly MORE iris jitter than no filter on all head-motion segments. Example: read_turns 0.58 / 0.61 vs 0.53 px. MediaPipe VIDEO mode is already temporally smoothed; extra lag mis-registers the patch.
- Tuning data: `logs/reading_dots/finish/round2`, `round3`, `round4_perchannel_colour`, `report_round1.json`, and `logs/stress_test/finish/round3`.

## 3. Offline test
**Recordings:**
- `logs/reading_dots/raw.mp4`: 873 frames, 19.4 fps. Camera-look segments plus 2×40 reading dots.
- `logs/stress_test/raw.mp4`: 1401 frames, 22 fps. Camera, reading still, head turns, nods, fast shake, lean, blinks, look-away.
- `logs/meet_rec3/real.mp4`: 300 frames, 30 fps, no camera-look reference, so no gaze numbers. Its run directory is `logs/research_r11/finish_meet_rec3/`.

**Metrics** (blink frames excluded, except for the blink check):
- **(a) Shake:** frame-to-frame step of the iris centre relative to the two eye corners of the INPUT frame, in px. "HP" is the std after removing a 0.5 s moving average. Two iris finders:
  - MediaPipe IMAGE mode run fresh on the OUTPUT frame;
  - the dark-pixel centroid inside the lids (tracker-free).
- **(b) Gaze:**
  - j1 = `eth_xgaze_resnet18.onnx` (ETH face normalisation, focal 960).
  - j2 = `resnet18_gaze.onnx` (L2CS-style face crop, same as `gaze_bench.judge2_raw`).
  - Error = median angle from the judge's own median reading on the REAL camera-look frames of the same recording. Lower is better; the input value is the uncorrected error.
- **(c) Look:** output/input of the same frame inside the eye polygon (100 % = like the real eye):
  - Laplacian variance (sharpness),
  - grey std (contrast),
  - 20th-percentile grey (iris darkness; < 100 % means darker),
  - mean grey.
- **(d) Latency:** a separate sequential run with default threads and nothing else running, 200 frames, twice.

### Results — reading_dots (ALL non-blink frames)
| | shake MP step / HP px | shake dark step / HP px | gaze j1 ° | gaze j2 ° | sharp % | contrast % | iris p20 % | mean % |
|---|---|---|---|---|---|---|---|---|
| input (real) | 0.19 / 0.48 | 0.39 / 0.87 | 6.88 | 4.34 | 100 | 100 | 100 | 100 |
| old (shipped) | 0.26 / 0.46 | **0.25 / 0.48** | **3.28** | **3.65** | 101 | 100 | 96.3 | 98.4 |
| new (finish) | **0.25 / 0.45** | 0.32 / 0.73 | 4.11 | 4.21 | **100** | 100.5 | **97.9** | **100.6** |

- **Camera-look segments:** old over-sharpens the still eye (camera 153 %, camera2 131 %); new gives 115 % and 107 %.
- **camera2 (real eyes already on camera):** j1 is 4.00 input, 4.14 old, 5.13 new. New moves a correct gaze slightly off; old barely does.

### Results — stress_test (ALL, plus head-motion segments)
| | MP step / HP | dark step / HP | j1 ° | j2 ° | sharp % | contrast % | iris p20 % | mean % |
|---|---|---|---|---|---|---|---|---|
| input | 0.30 / 0.52 | 0.52 / 0.87 | 7.71 | 6.87 | 100 | 100 | 100 | 100 |
| old | 0.51 / 0.82 | **0.33 / 0.62** | 7.42 | 8.40 | 228 | 92.9 | 99.9 | 96.8 |
| new | **0.46 / 0.71** | 0.40 / 0.85 | **7.06** | **8.15** | **99** | 91.7 | 104.8 | **99.7** |

MediaPipe iris step / HP in px, per head-motion segment:

| segment | old | new |
|---|---|---|
| read_turns | 0.71 / 0.96 | **0.55 / 0.81** |
| read_nods | 0.63 / 0.91 | **0.50 / 0.72** |
| fast_shake | 0.56 / 0.80 | 0.59 / 0.79 (no gain) |
| lean | 0.50 / 0.69 | 0.48 / 0.69 |

Gaze in head-motion segments:
- read_turns j1: 6.71 old, **5.57** new.
- read_nods j1: 5.60 old, 5.82 new.
- fast_shake: same for both.

Both old and new are still about 1.5× shakier than the real eyes on the MediaPipe measure (input 0.30).

### Results — meet_rec3 (no gaze reference)
| | MP step / HP | dark step / HP | sharp % | iris p20 % | mean % | frames corrected |
|---|---|---|---|---|---|---|
| input | 0.40 / 0.74 | 0.75 / 1.49 | 100 | 100 | 100 | – |
| old | 0.55 / 0.90 | 0.57 / 1.21 | 129 | 100 | 100 | 61 % |
| new | 0.55 / 0.91 | 0.69 / 1.50 | 100 | 97.5 | 98.3 | 67 % |

### Blink pass-through
Mean grey difference of the eye strip vs the real frame, on real blink frames:

| | old | new |
|---|---|---|
| reading | 0.42 | **0.12** |
| stress | 0.46 | **0.19** |
| meet_rec3 | 0.04 | 0.01 |

### Latency
Sequential, default ORT threads, this Mac, 2 runs × 200 frames:

| | mean ms | median ms | p95 ms |
|---|---|---|---|
| old | 105 / 117 | 115 / 127 | 122 / 135 |
| new | **98 / 106** | **105 / 113** | **113 / 121** |

- The model alone takes about 63 ms per frame (CPU ORT).
- New is faster because it warps only the eye ROI instead of two full-frame 1280×720 warps. Its extra colour and sharpness steps cost less than that saves.
- **Either pipeline runs at only about 8–10 fps** on CPU here. That is a separate, real problem.
- The "recon" variant would add about 63 ms.

## 4. Re-verification done
- **Flag-off byte identity.** `bench/finish_eval.py ident` compares HEAD `eyelock_ours.py` (copied out of git) with today's file, under the same frame clock:
  - with the env var unset, and
  - with `finish=False`.
  - reading_dots, 300 frames, before the final edits: 0 of 300 frames differ. Final pass: 0 of 200 differ.
  - stress_test, 200 frames, run twice (the second after the final edit): 0 of 200 differ both times.
- **Env flag:** `EYELOCK_FINISH=1` sets `FINISH=True`; with the variable unset it is `False`.
- **Final measurements:** the reading, stress and meet_rec3 numbers above come from a fresh full run of the final code. Tuning rounds are archived separately. The old/input results are reused: old code is byte-identical and the input is the same video.
- **Judges and reference:**
  - The camera-look reference is the median over the real camera segments (reading j1 (−7.0, 0.2), j2 (4.7, 0.3); stress j1 (−5.7, 2.8), j2 (10.3, −0.7)).
  - The judges were never used for tuning targets beyond choosing between a handful of variants.
- **Caveats:**
  - The MediaPipe iris measure on a redrawn eye partly measures the landmarker's uncertainty on synthetic pixels.
  - The dark-centroid measure favours high-contrast (over-sharpened) eyes. That is why the two shake measures disagree.
  - Gaze numbers have no error bars (single recording each). Differences under about 0.5° should be treated as noise.

## 5. Files
**Code:**
- `eyelock_ours.py`: +181 lines, opt-in. New: `FIN`, `FaceEuro`, `_uneq_lut`, `_s5`, `_ear`, `Pipeline._process_finish/_finish`, a `finish=` kwarg, and one dispatch line in `_process`.
- `bench/finish_eval.py`: new.

**Videos** (eye strip, stacked input / old / new):
- `logs/reading_dots/finish/side_by_side.mp4`
- `logs/stress_test/finish/side_by_side.mp4`
- `logs/research_r11/finish_meet_rec3/finish/side_by_side.mp4`

Earlier-round videos are in `.../finish/round4_perchannel_colour/side_by_side.mp4`.

**Stills:** `logs/research_r11/finish_B_frames.jpg`. Columns are input | old | new; rows are 3 reading frames and 4 stress frames.

**Numbers:** `logs/*/finish/report.json`, plus per-frame data in `{input,old,new}.npz`.

## 6. What I'd do next (to actually reach the goal)
1. **The bottleneck is now the render, not the finishing.**
   - On the dim stress recording the raw model output is a dark, blurry, teal eye.
   - The model's gaze head can't tell reading from camera-look.
   - Train data and loss matter more (researcher.md #2 / #3: more data; a flow+brightness output so real iris pixels are moved, not painted).
2. **Add a 12-point eyelid head to the model**, as LG and Maxine have. Then the "union of old+new lids" mask is exact instead of guessed from pixel change.
3. **Keep from this work:** the flag-off-safe opt-in path, the closed-loop sharpness, the blink pass-through and the ROI warp. They are cheap and measurably fix "too sharp" and the blink.
4. **Speed:** 63 ms for the model on CPU is too slow for 30 fps. Try CoreML EP again on a newer macOS, or a smaller distilled student.
