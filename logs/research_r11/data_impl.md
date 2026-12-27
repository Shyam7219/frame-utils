# R11 data implementation: recorder upgrade + Columbia exact pairs (20 Dec 2026)

Data engineer report. The camera was never opened, nothing was pushed to Kaggle, and no protected file was edited (`train/kaggle_twoeye/*`, `train/orchestrator.py`, `eyelock*.py`).

## Summary

- **Recorder:** `train/record_dots.py` is upgraded.
  - Its defaults produce exactly the old dot sequence (tested on 5 seeds).
  - Its output works unchanged with `build_mydots.py` (88/88 test frames built).
- **Columbia:** `train/build_columbia_pairs.py` writes **5,600 exact pairs** (56 people x 5 head poses x 20 gaze directions → the same person's (0,0) photo at the same head pose).
  - Output: `data_raw/columbia_pairs/cg_exact_pairs.npz` (46 MB).
  - 0 label/filename mismatches. The sign checks pass.
  - Visual sheet: `logs/research_r11/columbia_pairs_sheet.jpg`.
- **The existing `columbia_*.npz` do NOT give exact pairs.** They contain the (0,0) photos but not which head pose a row belongs to.
  - The trainer's `CAM_P`/`near_cam` (gaze < 5°) picks from **15 frames per person**: (0,0) and (0,±5) at all 5 head poses. Only ~1 in 15 of those draws is an exact pair.
  - Measured: (0,±5) counts as < 5° in float32.
- **Not wired into training yet.** `inner_twoeye.py` (not mine to edit) only reads teacher pairs from `**/lp_pairs.npz`. See section 3.

## 1. Recorder upgrade (`train/record_dots.py`)

**New flags.** All are optional; the old command behaves exactly as before.

| Flag | What it does | Default (= old behaviour) |
|---|---|---|
| `--cam-every N` | a camera-look target before every N-th dot (0 = none) | 8 |
| `--bg black/gray/white` | window colour. gray/white light the face from the screen. Dots become dark red and the camera dot dark green | black |
| `--coverage full` | 9x6 grid reaching 2–98 % of the screen (edges and corners). The random dots use the same range | std (7x5 grid, 5–95 %) |
| `--head-moves K` | every K dots: a text cue ("Move your HEAD a little LEFT…", 7 poses cycling), shown for `--cue-secs` (3 s, nothing saved), then a camera look at the new head pose. Gives exact-ish pairs per head pose | 0 = off |
| `--hud on/off` | live quality check: MediaPipe landmarks at ~10 Hz on a 640-px copy, in its own thread | on |
| `--drop-blinks` | blink frames are not saved, only counted (`dropped_blinks` in labels.json) | off |
| `--settle S` | seconds skipped after each dot jump | 0.7 |
| `--fake DIR\|synthetic`, `--windowed WxH`, `--auto-start`, `--max-seconds`, `--seed` | test mode without the camera | – |

**What the quality HUD checks:**
- **Face width in px** (cheek to cheek). Under 300 → "MOVE CLOSER"; 300–380 → "a bit closer".
- **Eye-region brightness** (eye plus socket box). Under 70 → "add a FRONT light"; over 225 → too bright.
- **Backlight:** whole-frame brightness more than 30 above the eye region → "close the curtain".
- **Blink:** EAR (6-point) below 0.6 x your own running open-eye median, or below 0.12.

**Where the HUD shows:**
- Before start and while paused, a large line in the middle of the screen.
- While recording, it shows only problems, in small text at the bottom-left.

**Output format is unchanged:** `frames/NNNNNN.jpg` plus `labels.json` with `screen_px`, `screen_cm`, `camera_above_cm`, and `samples[file, t, camera, dot_px]`. Additions only:
- per sample: `q` = {face_px, eye_px, eye_luma, frame_luma, ear, blink}, and `head_cue`;
- top level: `recorder` settings and `dropped_blinks`.

`build_mydots.py` and `lp_teacher/build_lp_src.py` read only the old keys.

**Verification (no camera):**
- **Defaults are identical:** `make_targets()` with default arguments equals the old code's target list for 5 RNG seeds.
- **Options work as intended.** With `--points 120 --cam-every 3`: 120 dots and 40 camera looks. With `--coverage full`: x 0.02–0.98, y 0.03–0.97. With `--head-moves 10`: 12 cues, and each cue is followed by a camera look.
- **Quality code tested on 33 of the OLD real frames** (`mydots_mac_2`):
  - face median 268 px (202–312), eye 53 px, eye brightness 105 vs frame 145, EAR median 0.24;
  - 1 blink flagged, and it was the frame with the lowest EAR (0.098);
  - the advice for an old frame reads "face 260 px: MOVE CLOSER; backlit: close the curtain behind you". That matches the colleague's diagnosis.
  - A synthetic frame with no face returns "NO FACE".
- **End-to-end run:** a 15-s run in a 960x540 window, with old frames as the fake camera and gray bg / full coverage / head-moves / drop-blinks / cam-every 3.
  - Saved 88 frames (31 camera, all with `q` and `head_cue`) and dropped 10 blinks.
  - `build_mydots.build()` turned them into 88/88 patches with no error.
  - The test output is in the scratchpad, not in `data_raw`.
- **Not verified:** a live camera (needs your "ready"). The HUD thresholds are heuristics calibrated only on the old frames.

### Exact recommended commands (Mac: screen 28.6 x 17.9 cm, camera 0.8 cm above). Run from the `eyelock` folder

```
# A - head still, 45 cm (~4.3 min: 120 dots + 40 camera looks at 1.6 s)
.venv/bin/python train/record_dots.py --camera 0 --out data_raw/mydots_mac_3a --screen-w-cm 28.6 --screen-h-cm 17.9 --camera-above-cm 0.8 --points 120 --hold 1.6 --cam-every 3 --bg gray --coverage full --drop-blinks
# B - head moves, 45 cm (~5 min: + 12 head cues, each followed by a camera look)
.venv/bin/python train/record_dots.py --camera 0 --out data_raw/mydots_mac_3b --screen-w-cm 28.6 --screen-h-cm 17.9 --camera-above-cm 0.8 --points 120 --hold 1.6 --cam-every 3 --bg gray --coverage full --drop-blinks --head-moves 10
# C - like A but sit at 60 cm (real call distance)
.venv/bin/python train/record_dots.py --camera 0 --out data_raw/mydots_mac_3c --screen-w-cm 28.6 --screen-h-cm 17.9 --camera-above-cm 0.8 --points 120 --hold 1.6 --cam-every 3 --bg gray --coverage full --drop-blinks
```

- Expect ~10–13 frames per target, so ~1,600–2,100 frames per block, with ~1/4 of them camera looks.
- The new folders match `data_raw/mydots_mac*`, so `build_mydots.py` and `build_lp_src.py` pick them up automatically.

### One-page setup checklist (simple language)

1. **Light in FRONT of you.** Put a lamp or phone light behind the laptop, pointing at your face, a little above your eyes. Bounce it off a wall or white paper so it is soft. Turn off the ceiling light if you can.
2. **Nothing bright behind you.** Close the curtain or window behind your head.
3. **Screen brightness 100 %.** The gray background then also lights your face.
4. **Sit about 45 cm away** (one forearm plus a hand). Raise the laptop on books so the camera is at eye level. You should not look down a lot.
5. **Glasses:** if they reflect the lamp, tilt the lamp more to the side.
6. **Start the command and do not press SPACE yet.** Read the "Quality:" line in the middle of the screen.
   - It must be **green, or orange only for "a bit closer"**.
   - If it says MOVE CLOSER, "eyes dark" or backlit, fix the light or distance first.
7. **Press SPACE.** Follow the **red dot with your eyes only**.
   - **Green dot at the top = look INTO the camera lens** (just above the dot).
8. **Blink only when the dot jumps.** Blinks in the middle of a dot are thrown away automatically.
9. **Block B:** when words appear ("Move your HEAD a little LEFT"), turn your head gently and hold it there. Then keep following the dots with your eyes.
10. **SPACE pauses** (take a break any time). **ESC stops and saves.** Do block A, then B, then C at 60 cm. That is ~15 min in total.

## 2. Columbia exact-pair dataset (`train/build_columbia_pairs.py`)

**Method.** I reused the existing pipeline rather than re-running MediaPipe on the 2.5 GB of originals:
- The input is the existing `columbia_<pid>.npz`: FAZE 256x64 two-eye patches and labels [gaze pitch, yaw, head pitch, yaw] in radians, variant `+1-1`, all 56 people passed `check_columbia.py`.
- All 56 files have 105 rows in sorted-filename order.
- **Before trusting the head-pose grouping**, the script re-reads the filenames from `data_raw/columbia_src` and checks every row's gaze label against the filename. pitch = V and yaw = −H: **0 mismatches out of 5,880.**
- Each head pose has exactly one (0V,0H) photo, which is asserted.
- CPU run time: ~4 min, done once.

**Output:** `data_raw/columbia_pairs/cg_exact_pairs.npz` (46 MB) plus `report.json`.
- Per person it uses the same keys as the teacher pairs: `cx<pid>_jpg` / `_tjpg` / `_y` / `_ty`, with `_ty` gaze exactly (0,0) and the target photo's own head labels.
- Extras: `_PVH` (Columbia degrees), `_shift_px` (eye misalignment, source vs target) and `_tdev` (estimator check of the target).
- The filename deliberately matches neither the `columbia_*.npz` nor the `lp_pairs.npz` glob, so no current run loads it by accident.

**Checks:**

| Check | Result |
|---|---|
| Pairs | 5,600 (56 x 5 x 20), 0 label mismatches |
| Eye placement | on the sheet, both eyes sit on the FAZE centres (63,32) and (193,32) for all head poses, with and without glasses |
| Gaze sign | label yaw vs our estimator (bias-corrected) corr **+0.83**. In the image, iris shift vs label: yaw corr −0.75, pitch corr −0.71, so **+yaw = iris moves image-left and +pitch = iris moves up**. This is the same convention `check_columbia.py` draws |
| Head sign | head yaw label vs Columbia P corr **−0.98** (P −30/−15/0/+15/+30 → head yaw +29/+16/+1/−14/−27°). Gaze yaw = −H, so head and gaze use the same flipped sign. Head labels come from the same PnP code as mydots/MPII, so they match the pipeline by construction |
| Source/target alignment | median 1.3 px, p90 3.8 px. 478/5,600 pairs > 4 px (different photos, chin rest) |
| Target really looks at the camera? | estimator vs the person's own camera-look median: median 4.7°, p90 9.4°. 59/280 targets > 8°. Our estimator itself has ~5° error on unseen people, so this is a soft flag, not proof of a bad photo |

**Honest caveats:**
- **The pairs are exact in label, not in pixels.** They are two different photos, ~1 px apart, and lighting and blinks can differ.
- **Some targets may be weak.** Before training, consider filtering pairs with `_shift_px > 4` or `_tdev > 8` (both flags are stored).
- **The eye movements are small.** At 2 m, a 15° gaze change moves the iris only a few px in the patch, as the sheet shows. That is good for learning subtle redirection but weak for large redirections.
- **Licence:** Columbia is for non-commercial research only.
- **Head pitch quirk:** head pitch reads +3 to +7° at the turned poses (normal PnP behaviour, the same in the old files).

## 3. To use it in training (for the owner of `inner_twoeye.py`; I did not edit it)

Upload `cg_exact_pairs.npz` as a Kaggle dataset, then extend the teacher-pair loader glob, for example:

```python
for f in list(_g.glob("/kaggle/input/**/lp_pairs.npz", recursive=True)) + list(_g.glob("/kaggle/input/**/cg_exact_pairs.npz", recursive=True)):
```

The loader already reads only the `_ty` / `_jpg` / `_tjpg` / `_y` keys, so the extras are ignored.

Note that `TP_P` then mixes Columbia and LP pairs by group. Each person is one group, so 56 Columbia groups would outweigh the 1–2 LP groups. A separate `CG_P` share, or merging all Columbia people into one group, would keep control.

## Files
- `train/record_dots.py` (upgraded, backwards compatible)
- `train/build_columbia_pairs.py` (new)
- `data_raw/columbia_pairs/cg_exact_pairs.npz`, `data_raw/columbia_pairs/report.json`
- `logs/research_r11/columbia_pairs_sheet.jpg`
