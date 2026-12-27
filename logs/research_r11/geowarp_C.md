# R11-C: GeoWarp prototype (pure geometry, no network), measured on reading_dots/raw.mp4 (19 Dec 2026)

Role: computer-vision research engineer. Everything below was run on the Mac CPU with `.venv/bin/python`.
- The camera was never opened, no shipped file was touched, and nothing was committed.
- Code is in `proto/geowarp/`; outputs are in `logs/geowarp/`.
- `face_model.txt` (ETH-XGaze), which `truth_crops.py` needs, is no longer on disk. So I reused the existing crops in `logs/lp_truth/crops.npz` (148 crops) and `logs/lp_truth/video.npz` (60-frame clip). These are the same inputs LivePortrait (LP) was scored on, so the numbers compare directly.
- All geometry runs in the 512 GazeNeRF crop. At that scale, 1 px of iris movement is about 2.6° of eye rotation (rho_rot ≈ 22 px).

## TL;DR
- **Judge floor (Step 0):** real camera-look frames spread 4.1° (judge1) and 3.2° (judge2) around their own median. Leave-one-out: 4.35° / 3.23°. A perfect copy of a real camera frame would score about that.
- **Pure GeoWarp (Step 2):** 11.0° / 8.4° before → **6.7° / 6.1°** after (judge1 / judge2, median of the same 12 dots1 frames).
  - LivePortrait scored 2.7° / 2.8°. Judge1 was LP's solver target; GeoWarp uses no judge at all.
  - On the 60-frame clip, judge2 error goes 5.4° → **4.2°** (LP: 1.9°).
  - **Flicker matches LP:** eye change per frame 1.37 vs input 1.35 (LP 1.38); judge2 jitter 1.45° filtered / 1.34° unfiltered vs input 1.64° (LP 1.43°).
- **Cost:** about 9 ms limbus fit plus 10 ms warp per frame in unoptimised numpy (both eyes, minimum of 30 runs on a heavily loaded machine), plus about 28 ms MediaPipe on the crop.
- **Verdict:** geometry puts the iris exactly where the user's real camera-look iris sits (pixel-measured), and it is stable and artifact-free up to about 4 px (~11°). **But the judges still read about 6°.**
  - The leftover is not iris position. It is the appearance of the whole eye (lid and eye-shape configuration), which a pure iris/sphere warp does not reproduce.
  - Pure geometry alone **will not reach the 3.5° goal.** It is a good, stable base for a small bounded residual net (next step).

## Step 0: judge floor (68 real camera-look crops: camera, camera2, camera3)
| | judge1 (ETH-XGaze R18) | judge2 (L2CS-style R18) |
|---|---|---|
| median reading on camera look (pitch, yaw) | (-7.29, 0.06) | (8.02, 4.60) |
| bias vs (0,0) | 7.29° | 9.25° |
| spread: median distance to median | **4.08°** | **3.22°** |
| spread, mean | 5.91° | 5.51° |
| leave-one-out (frame vs median of the others) | 4.35° | 3.23° |
| per-segment median pitch | -9.9 / -5.4 / -3.8 | 5.6 / 8.9 / 8.9 |
| reading (dots) frames vs camera median | 9.1° | 5.6° |

- **Neither judge is absolutely calibrated.** Both are off by 7-9° on real camera looks, so the protocol correctly scores against the user's own camera-look median, not against (0,0).
- **The reference itself drifts.** Judge1's camera-look pitch moves 6° between segments (head pitch changes about 2°).
- **Judges agree only moderately on reading frames:** correlation 0.54 in pitch and 0.73 in yaw.
- **LP's 2.7° / 2.8° is below the leave-one-out floor.** LP outputs are "cleaner camera looks" than real frames. Treat any score under ~3.2-4° with suspicion.

## Step 1: calibration (in `logs/geowarp/step01.json` and `user.json`)
- **Landmarks:** MediaPipe FaceLandmarker (478 points, iris 468-477) from `benchdata/face_landmarker.task`, run on each 512 crop. Eye-local frame = canthi (33/133 and 362/263): origin at the midpoint, x along the canthi, scale = canthus width (about 57 px).
- **Sub-pixel limbus fit (my implementation):**
  - 48 rays over the full circle; rays whose edge falls within 1.5 px of a lid are dropped.
  - Per ray, the strongest dark-to-bright edge, refined with a parabola.
  - Huber Gauss-Newton fit on the centre with the radius fixed per user (2 degrees of freedom), with a divergence guard.
  - About 16-17 edges survive per eye; fit RMS is 0.55-0.66 px.
- **Iris radius:** 12.81 / 12.68 px from the limbus fit, vs 12.06 / 12.03 px from the MediaPipe ring.
- **Target** (camera-look iris centre in eye-local units, median over 68 frames): eye0 (-0.073, -0.128), eye1 (0.046, -0.122).
  - Fitting from the first camera segment only moves it 0.02 / 0.6 px.
  - The target with the refined fit differs from the MediaPipe one by 1.5-1.8 px. This is why the estimator must be the same at calibration and at run time.
- **Landmark jitter on still (camera-look) segments**, in px at crop scale, eye0 / eye1:
  - std within a segment: MediaPipe 0.90/0.74 and 1.25/0.72; refined 1.19/1.08 and 1.13/0.96. This includes real microsaccades.
  - frame-to-frame change at 3-frame spacing: **MediaPipe 0.41 / 0.55; refined 0.83 / 0.78**; mean of the two 0.57 / 0.54.
  - So on this soft, upsampled 720p video, **my sub-pixel fit is noisier than MediaPipe**. The mathematician's 0.15-0.25 px target was not reached: the limbus is too blurred and the upper lid covers the top of the iris.
- **Lid coupling** (per-contour-point regression on dots2 plus camera frames; the dots1 test frames are held out):
  - Upper-lid apex moves 0.6-0.9 px per px of vertical iris movement with ridge, and 1.2-1.4 with plain least squares on the averaged estimator. Theory says ~1.0.
  - Lower lid: about 0 (-0.05).
  - Horizontal gaze moves the upper-lid apex x by about 0.15 px/px, and its y by ±0.15 px/px (sign differs per eye).
- **rho_rot (warp size) is not identifiable from this recording.**
  - The iris moves only about 4.2 px across the full 1660-px dot span. With an assumed 0.15 mm/px screen and 382 mm distance that gives rho_rot ≈ 7 px; the judge regression gives about 11-14 px; anatomy gives about 22 px.
  - The canthi do not move with gaze (under 0.4 px), so the anchor is fine. Most likely the screen geometry is unknown and the user partly turns the head.
  - I used the anatomical prior 1.76·rho. It only shapes the sclera field, not the target.
- **Kappa:** set to 0. With the camera-look target measured directly, p_E ≈ c* (error ~1 px), and that only affects the sclera field shape.
- **Head-pose term** (personal target map, fitted on camera frames): -0.22 / -0.10 px per degree of yaw and 0.38 / 0.49 px per degree of pitch. It changed nothing on this data (6.68 / 6.02 vs 6.73 / 6.07), because head pose in the test frames is close to calibration.

## Step 2: pure geometric warp
Pipeline per eye (`common.py: warp_eye/apply`), all backward-mapped and remapped with cubic interpolation:
- iris disc translated to the target;
- sclera as a 2.03·rho sphere rotated about p_E (back-facing points clamped to the rim);
- upper and lower lid skin compressed or stretched to new margins from the fitted per-point lid model;
- fissure displacement tapered to 0 over 1.5 px at the margins;
- disocclusions filled: iris by vertical mirror, sclera by 0.3 × median sclera colour + 0.7 × TELEA inpaint;
- catchlight re-stamped at 0.5 × the iris shift;
- feathered composite.

For the clip there is also a One-Euro filter (with saccade bypass) on the requested shift in eye-local coordinates, and the result is warped back into the 1280x720 frame.

**12 dots1 frames** (same frames and protocol as `lp_truth.py`; error vs the real camera-look median). Median iris shift was 2.6 px.
| variant | judge1 median / mean | judge2 median / mean |
|---|---|---|
| before (reading frame) | 11.0 | 8.4 |
| **full_ref** (pixel limbus fit + lid model + glint 0.5) | **6.73 / 6.36** | **6.07 / 5.07** |
| + head-pose target term | 6.68 / 6.42 | 6.02 / 5.82 |
| mean of MediaPipe and limbus fit | 6.83 / 6.40 | 6.17 / 5.13 |
| MediaPipe iris only | 7.10 / 6.64 | 6.15 / 5.33 |
| scalar lid model (b_u = 1) | 6.84 / 6.43 | 6.19 / 5.08 |
| no lid model | 6.76 / 6.47 | 5.95 / 4.96 |
| lid gain 1.5 | 6.74 / 6.34 | 6.14 / 5.09 |
| glint rides with the iris (1.0) | 6.92 / 6.47 | 5.82 / 5.01 |
| no disocclusion fill | 6.78 / 6.34 | 5.97 / 4.93 |
| target from the first camera segment only (held out) | 6.65 / 6.29 | 6.33 / 5.46 |
| LivePortrait (from `lp_truth/result.json`; judge1 was its solver target) | 2.7 | 2.8 |

- All variants fall within about ±0.3° of each other (only 12 frames). **None of the geometric knobs moves the judges.**
- An earlier build had a bright 1-px outline along the lid contour. It scored 6.44 / 5.52, *better* than the clean build: the artifact was nudging judge2. Fixed with the margin taper and clamp.

**60-frame clip (frames 150-210, same metrics as `lp_video.py`)**
| | input | GeoWarp, One-Euro filtered | GeoWarp, unfiltered | LP |
|---|---|---|---|---|
| eye change per frame | 1.35 | 1.37 | 1.40 | 1.38 |
| judge2 jitter (°) | 1.64 | 1.45 | 1.34 | 1.43 |
| judge2 error vs camera (°) | 5.4 | **4.2** | 4.2 | 1.9 |
| judge1 error vs camera (°) | - | 6.6 | 6.7 | - |
| judge1 jitter (°) | - | 0.79 | 0.92 | - |

**CPU time per frame** (both eyes, Mac M1, `logs/geowarp/timing.json`; minimum / median of 30 runs; load average was 24-31 from other jobs):
- MediaPipe landmarks on the 512 crop: 27.6 / 39.0 ms
- limbus fit: 8.7 / 14.0 ms
- warp + fill + composite: 9.6 / 14.8 ms (8.6 ms without the glint step)

This is unvectorised prototype numpy. The design budget of ~1.5 ms needs a fused implementation (Metal or C).

**Images and videos:**
- `logs/geowarp/grid.jpg`: reading | GeoWarp | nearest real camera frame (12 rows, same window as LP's grid)
- `logs/geowarp/grid_eyes_a.jpg`, `grid_eyes_b.jpg`: 3x eye zooms of the same
- `logs/geowarp/video_side.mp4`: input | output in the original frame, 10 fps
- `logs/geowarp/video_eyes_zoom.mp4`: input on top, output below, eye zoom
- `logs/geowarp/video_strip.jpg`
- `logs/geowarp/upward_stress.jpg`, `gain_check.jpg`, `gain_check_zoom.jpg`, `limbus_check.jpg`, `taper_check.jpg`

## Step 3: re-verification
- **The judges agree:** per-frame improvements from judge1 and judge2 correlate at 0.79; both improve on 10/12 frames and only one improves on 2/12. The error left over is mostly **yaw** (judge1 yaw residual about 5-11° on edge dots). Pitch stays at about -2 to -4° before and after, which is close to the judges' own between-segment drift.
- **Seam:** the largest output-vs-input difference on the ROI border is 1 grey level, so the field is the identity at the border.
- **Visual check (I read the jpgs):**
  - After the fixes, gain-1 outputs look natural. The iris sits where it sits in the real camera frame, with no outline and no sticker look.
  - Leftover cosmetic issue: the re-stamped catchlight can look slightly enlarged or doubled.
  - `video_strip.jpg`: no seams and no visible shimmer after warping back into the 720p frame.
- **Self-consistency (`diag.json`):** I re-measured the iris on the output.
  - The averaged estimator sees most of the requested 2.3 px shift (0.64 px residual).
  - **MediaPipe alone sees only about 15% of a pure pixel shift** (1.96 px residual), yet on real eye rotations it tracks the same 4.2 px as the pixel fit.
  - So MediaPipe, and very likely both judges, read gaze largely from **eye-shape and lid context**, not iris position alone.
- **Judge-gaming check (gain sweep, diagnostic only):** shift gain 1.0 / 1.5 / 2.0 gives 6.73/6.07, 4.94/5.51, **3.92/3.89**.
  - Both judges "like" gain 2, but `gain_check_zoom.jpg` shows it is gaming: the iris overshoots its real camera-look position, the temporal sclera wedge becomes too large, the lid margin gets bright streaks, and the iris edge doubles.
  - **Do not ship a gain above 1.** It exploits judge blind spots and adds artifacts.
- **Upward moves** (`upward_stress.jpg`, `step3.json`; the dots in this recording are near the camera, so Step 2 barely tested vertical moves):
  - Judges follow forced upward moves: about 1.2-1.7° of pitch per px with the lid model, and 0.8-1.1° per px without it. The lid model clearly matters for pitch.
  - Up to 4 px (~11°) it looks plausible, with a faint margin line.
  - At 8 px (~22°) it breaks. With lids on: a wide-eyed stare, white fill blocks under the iris, and margin streaks. With lids off: the iris top is cut flat under the lid (the sticker look).
  - This matches the mathematician's limit table: a pure warp is fine up to about 10-15°, and the lid fold needs learning beyond that.

## What works
- **Target without a gaze estimate:** the camera-look iris in eye-local coordinates is stable across segments (0.02-0.6 px) and needs no screen geometry.
- **Stable output:** flicker and judge jitter equal the input and LP, with no network involved.
- **Real pixels are moved,** so texture and identity are kept. There is no sticker look below ~11°.
- **Data-driven lid model** from the user's own sweep. It gives the right pitch response (it matters for upward moves).

## What fails or is unresolved
1. **Judges read about 6.7° / 6.1° even when the iris pixels are at the real camera-look position.** That is about 40% of the reading error removed by judge1 and about 28% by judge2, against the ~65-75% LP removes. The missing cue is eye-shape/lid appearance that goes with a real rotation (corneal bulge under the lid, apex shift, sclera shading).
2. **Sub-pixel limbus refinement did not beat MediaPipe on jitter** (0.8 vs 0.4-0.55 px frame-to-frame) on this blurry 720p crop. It is still needed to *measure* warped output and pure pixel shifts, where MediaPipe is blind.
3. **rho_rot cannot be identified** from this recording: three methods give 7, 12 and 22 px.
4. **Upward moves above about 4-5 px (12°) produce lid-fold and fill artifacts.**
5. **Speed:** about 18 ms CPU in numpy plus 28 ms landmarks. It needs vectorising or Metal to fit in 15 ms.

## Next step (recommended)
1. **Bounded residual network on top of GeoWarp** (mathematician §8.2): about 0.3-0.5M-parameter U-Net on 64x96 eye crops.
   - Inputs: source crop, GeoWarp output, flow, masks.
   - Outputs: Δflow (tanh·2 px), a fill mask, and RGB fill. Initialise the last layer at zero, so it starts as exactly GeoWarp.
   - **Supervision:** distil the LP teacher's eye-region change on this user's reading frames (LP reaches 2.7/2.8; `train/lp_teacher` already produces pairs). Add L1/LPIPS to the real camera-look frames at matched head pose, plus temporal loss on the clip.
   - Keep judge2 out of training entirely; it is the held-out judge.
   - The residual only has to add the lid/shape cue that geometry lacks. Flicker should stay at GeoWarp's level, because the geometry carries the motion.
2. **Before training, record one new session with dots spread over the whole screen**, including the bottom rows, for vertical angles up to about 20°. That lets us identify rho_rot and the lid coupling and test the upward regime properly. Today's recording only tests the top band of the screen.
3. **Keep the shift gain at 1.0.** Judge it by eye on `gain_check`-style grids as well as both judges, since gain above 1 games the judges.

## Files
- **Code:** `proto/geowarp/common.py` (judges, landmarks, limbus fit, warp, One-Euro), `step01_floor_calib.py`, `step1b_lids.py`, `step2_eval.py`, `step3_verify.py`, `diag.py`, `bench_time.py`.
- **Run order:** `.venv/bin/python proto/geowarp/step01_floor_calib.py && .venv/bin/python proto/geowarp/step1b_lids.py ref && .venv/bin/python proto/geowarp/step2_eval.py && .venv/bin/python proto/geowarp/step3_verify.py`
- **Numbers:** `logs/geowarp/step01.json`, `user.json`, `step2_summary.json`, `step2_frames.json`, `step3.json`, `diag.json` (an earlier run with the averaged estimator, before the fill fixes), `timing.json`.
