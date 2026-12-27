# EyeLock: the complete project, explained in depth

*Written 25 Dec 2026. Covers everything from 4 Dec to today. Numbers are from our own tests unless marked.*

---

## 0. One-paragraph summary

EyeLock is a free, real-time tool that changes your eyes in a webcam video so you seem to look at the camera while you are actually reading the screen. It has two tracks:
- **Track A (working today):** our own Python pipeline running Locked Gaze's models, which are installed on the Mac and used read-only.
- **Track B (research):** **our own model**. We want it for Windows, for independence, and to beat Locked Gaze. Its goal is *undetectable* eyes for *any* person.

Track B has gone through ~13 training rounds on Kaggle, and three model families have been tested:
1. redraw the eye (ST-ED);
2. move the pixels (flow);
3. geometric iris warp (GeoWarp).

We can now **measure** realism with a detector we built. Every model is still detectable (score 0.79–0.99, target 0.5). The current run, v3, trains the model *against* the detector.

---

## 1. The goal (precise definition)

| # | Requirement | How we measure it | Target |
|---|---|---|---|
| 1 | Eyes look at the camera while you read | Gaze error in degrees, from 2 independent judge models | ≈3° (the "floor": real camera-look frames score ~3° against each other) |
| 2 | **Nobody can tell it is edited**, human or software | Real-vs-ours **detector AUC** | **0.50** (pure guessing) |
| 3 | Works for **any person**, not only you | Test on people never used in training (MPII p11–p14, 40 SaccadeJS people) | Same scores as on you |
| 4 | Natural motion | Flicker, blink kept, micro-movements, eye width out/in | Same as real (width ratio 1.00) |
| 5 | Real time on the 8 GB M1 Mac | ms per frame | ≤33 ms (30 fps) |
| 6 | Gaze "leak" (how much of your reading movement still shows) | Slope of output gaze vs input gaze | ~1% |

**Important lesson:** for weeks we optimised only #1. In the 24 Dec detector test, an *unedited* off-camera eye scored 0.81, but our *edited* eyes scored 0.99. That means our edits were more noticeable than the problem they fix. Since then, #2 is the main target.

---

## 2. Key ideas explained simply

- **Gaze redirection:** change the picture of an eye so it points in a new direction, here at the camera.
- **Eye patch (256×64):** the crop of both eyes that the model works on. It is normalised the "FAZE" way: the face is rotated and scaled to a standard virtual camera, so every person looks similar in size and angle.
- **Pitch / yaw:** up-down / left-right angle of the gaze, in degrees.
- **Judge:** a separate gaze-estimator network that reads where an eye looks. We have three:
  - judge1 = `eth_xgaze_resnet18.onnx`;
  - judge2 = `resnet18_gaze.onnx` (L2CS-style). It is **never** used for training or choosing models, so it stays an honest outside check;
  - "sted" = ST-ED's own evaluation network.
- **Judge gaming:** if you optimise against a judge, the model learns to fool *that* judge, not to look right. That is why we always cross-check with a second judge and with real frames.
- **AUC (detector score):** shows the detector one real and one edited eye; how often does it pick the edited one? 1.0 = always, 0.5 = coin-flip, which is our target.
- **Person-disjoint split:** test people never appear in training. Without this, scores lie.
- **Flow / warp:** instead of drawing new pixels, the model says "move this pixel 2 px left". It keeps the real skin, but moving pixels blurs them slightly.
- **GAN / adversarial loss:** two networks compete. A detector ("discriminator") tries to spot fakes, and the generator learns to make it fail.
- **Calibration ("cal"):** look at the camera for a few seconds; we measure your personal offset and correct for it.
- **Kaggle:** free cloud GPUs (T4). We use 4 accounts that are all yours, each with 30 GPU hours/week.

---

## 3. Timeline: what we did and why

### Phase 1: Port Locked Gaze's pipeline (4 Dec): Track A, versions v1 → v4.4w
Locked Gaze (LG) is a free Mac app; its code is open source (MIT up to v1.2.0, later AGPL), but its **model weights are not** redistributable. We wrote `eyelock.py`, which runs LG's Core ML models from the installed app (read-only, never copied) and adds our own stages:

| Version | What it added |
|---|---|
| v1 | Base pipeline, tested in Google Meet |
| v2 | Colour match, softer edge, steadier patch |
| v3 | Motion-aware tracking, sharpness match, eye-size cap |
| v3.3 | Full replacement inside the eye opening, so no "ghost iris" on side glances |
| v3.4 | Sharpening + camera-matched grain, so no blur |
| v4.0 | Tuned by an "expert chain" on fixed recordings; passes 7 quality gates |
| v4.2 | Calm auto-sharpener, smooth eye-size limit, "pulse" metric. **Live version** |
| v4.3 / v4.4w | eye_ema 0.8; Windows client (the Mac does the work, Windows OBS receives an MJPEG stream on :8765) |

Commands: `eyes-on`, `eyes-off`, `eyes-on-windows`. Output goes to the **OBS Virtual Camera**.
**Rule we adopted:** a version goes live only after it passes all gates on recordings rec1 and rec3 *and* a visual eye check (rec2 is invalid because it was backlit).

### Phase 2: Benchmark free alternatives (5 Dec)
- Tested MediaPipe, public ST-ED, icontact warp, and "EyeLock-Flow" (warp + ETH-XGaze estimator).
- **Result:** LG wins clearly. The free options are 1.3–1.4× worse.
- Conclusion: to beat LG we must **train our own model** on a GPU.
- We refused to extract or copy LG weights, even for private use, and drafted a permission email to the LG author instead.

### Phase 3: Our own model, Track B (6–12 Dec)
- **Architecture: two-eye ST-ED** ("Self-Transforming Encoder-Decoder", Zheng et al. 2020; details in §4.1). We started from the public ST-ED checkpoint.
- **Compute:** Colab TPU first. One night was wasted on setup bugs (TPU auto-load conflict, read-only input, no cv2), and the free TPU gives only ~1h40/day. So we moved to **Kaggle with 4 accounts** run by `train/orchestrator.py`, which uploads data, launches, watches, downloads, scores and auto-promotes.
- **Data hunt (8–10 Dec)**, every source checked before use:

| Dataset | People | Used? | Why |
|---|---|---|---|
| MPIIFaceGaze | 15 | ✅ | Classic, with labels |
| EOTT (Brown WebGazer) | 51 → 30 kept | ✅ | Labels rebuilt from screen geometry (Tobii axes were tilted ~27°) |
| Columbia Gaze | 56 | ✅ | Fixed head poses and gazes → **exact pairs** |
| GI4E | 103 → 92 kept | ✅ (round 6+) | 12-dot snake grid; pseudo-labels |
| **SaccadeJS** | **1,746 + 257 held-out** | ✅ | Access granted 10 Dec; labels fitted per person |
| TabletGaze | — | ✅ (cleaned) | Tablet viewing |
| GazeCapture (HF copy) | many | ❌ | Only ~2° gaze range per person |
| Gaze360, RT-GENE, MCD-rPPG, HybridGaze | — | ❌ | Eyes too small or blurry, or inpainted |
| **ETH-XGaze** | 110 | ❌ **impossible** | Needs a university or company, a work email and a supervisor (checked 25 Dec) |
| GazeGene (synthetic, 21.8 GB) | synthetic | 🔜 option | Free add-on for variety |

- **Round 5** produced **mf5_acc1**, our first shipped own model: lab 6.98°. LG on the same old test: 3.45°.
- **Rounds 6–7** added GI4E + SaccadeJS, appearance-only data and "bad webcam" degradations. No real gain.

### Phase 4: Reading-specific tricks (13–16 Dec)
- **Eye snapshot:** paste your own best camera-look eyes onto the live face, with a Poisson blend, blink pass-through, and a look-away gate.
  - In the lab, the side-to-side leak was ~10%.
  - **It failed live:** landmark jitter of 1.3–3.6 px per frame made it shake, and a frozen photo of an eye looks fake.
- **Iris-lock:** move only the iris. It failed on up-down (65–88% leak), because **the eyelids carry the up-down cue**: when you read a lower line, the lid drops too.
- **Round 9, a personal fine-tune:** no gain (7.66° vs 6.98°).
- **GazeGaussian** (3D Gaussian head avatar): a dead end. It needs the authors' unpublished face codes, and our own fits failed.
- **LivePortrait teacher:** a face-animation model where keypoints 11/15 move the eyeballs and kp13 controls the upper lid.
  - A solver moves these keypoints until a judge says "camera" and makes **teacher pairs** (eye before → eye after).
  - Problem: judge2 saw only ~58% of the movement, so the solver was partly **gaming judge1**.

### Phase 5: Rounds 10–12, "why are we stuck at ~7°?" (17–22 Dec)
We ran many roles (scientist, mathematician, architect, analyst, data scientist, researcher) in parallel. **Root causes found:**
1. **Dead estimator.** ST-ED predicts the *current* gaze, then rotates it to the target. Its estimator came from a checkpoint trained on **128×128 full faces**, not our 256×64 eye patches, and the image losses pushed it to a near-constant output.
   - Proof: in a label-only test it learns fine (r 0.85/0.92). When the image losses resume, its spread collapses from 6.2° to 2.4°.
   - Since its error (~5°) goes straight into the output, ~5° of our 7° came from this.
2. The **test had only 2 people**, so it could not see differences smaller than 1.6°.
3. A **pitch bias of −3.6°**: the eyes ended up slightly downward on average.
4. Noisy pseudo-labels.

**Fixes tried:**
- `DETACH_EST=1`: stop image losses from killing the estimator. It stayed alive (std 7–7.8°), but the lab score was 7.15° vs 6.98°.
  - This gave **mf11d_acc4m**, the "shield" model: **best on your own video (3.6°)**.
- `EST_PRE`: estimator warm-up.
- `LBL_W`: stronger label weight.
- Round 12 was abandoned: it waited 13 h in the queue, then hit the weekly GPU quota.

### Phase 6: Round 13, three new architectures (20–23 Dec)
- **Gaze-blind ST-ED** (`proto/r13_gazeblind`). Don't estimate the current gaze at all: an adversary (gradient reversal) forces the code to hold no gaze information, then the model draws "camera gaze" directly. The training metric looked great (leak 0.08–0.16), but the fair judge test showed a leak of 0.27–0.30, so **no real gain**.
- **Pixel-mover / flow** (`proto/r13_flow`). See §4.2. It first collapsed to copying the input, which was fixed.
  - **Best on other people: 5.3°** (live model 7.0°), and **best on head movement**.
  - ~400× smaller than ST-ED.
- **GeoWarp** (`proto/geowarp`). Pure geometry: a per-user calibration, then the iris is warped to the camera position.
  - It looks real, with no flicker and the most natural motion, but scores only 6–7°, because **judges read eyelid shape, not only iris position**.
  - A residual eyelid network was designed (`proto/geowarp_res`) but not launched.
- **LG-style finishing** (`EYELOCK_FINISH=1`): One-Euro filters, gating, blink passthrough. It cost 0.8°, so it is off by default.

### Phase 7: Fair scorecard (22–24 Dec)
`bench/unified/` scores every model the same way on:
- mpii (4 unseen people);
- sj40 (40 unseen webcam people);
- shyam (your 40 dot frames + 68 camera-look frames);
- video (60 of your frames);
- stress (head motion: still, nods, turns, fast shake).

It gives 95% confidence intervals and splits error into bias, per-person bias, leak and noise. All scoring runs on Kaggle (`eyelock-unified-eval`).

### Phase 8: Detector, the realism test (24 Dec)
`bench/unified/detect.py` on Kaggle (`eyelock-detect`):
- ResNet18 trained on REAL camera-look eyes vs OURS, with person-disjoint splits and a bootstrap CI over people.
- **Controls passed:**
  - real vs real = 0.49;
  - real vs identity through our paste pipeline = 0.50.
  - Columbia-real vs EOTT-real = 1.00. This shows the detector would cheat on *dataset source* if we didn't match the classes, so matching matters.

### Phase 9: Columbia real pairs + realism fixes (24–25 Dec)
- **v1:** flow trained with 5,600 exact Columbia pairs as the pixel target. It looks closer to real photos (LPIPS 0.073 → 0.065), but the detector is unchanged (0.99).
- **v2:** bicubic warp + re-injected camera grain + eye-openness loss.
  - Eye width is fixed (1.03–1.05).
  - But the re-injected grain contains **ghost edges** of the iris and lid at their old position. That made it easier to detect (codec 0.92), and gaze got worse.
- **v3 (running now):**
  - fresh matched noise only where pixels moved;
  - a correct eyelid-aperture loss (the mathematician found the v2 term was ≈0 for *any* motion);
  - **online adversarial detector** training;
  - checkpoint selection by a held-out detector probe.
  - Smoke results: gaze 2.9°, eye width −0.3%, held-out probe AUC 0.79–0.83.

---

## 4. Architectures in detail

### 4.1 Two-eye ST-ED (live own model mf5_acc1, shield mf11d)
```
input: 256×64 two-eye patch (FAZE-normalised)
  └─ Encoder (DenseNet-style CNN)
        ├─ appearance code z_app      (identity, skin, lighting: should NOT change)
        ├─ gaze pseudo-label pa[-1]   (estimated current gaze, as a rotation embedding)
        └─ head pseudo-label pa[-2]   (estimated head pose)
  └─ redirect(): rotate the gaze embedding from estimated-current → target (camera, 0°,0°)
  └─ Decoder → new 256×64 patch (every pixel redrawn)
  └─ paste back into the frame with an eye mask + colour/sharpness match
```
Losses: pixel L1 against the target image (when a pair exists), perceptual (LPIPS), gaze loss from a frozen gaze network, embedding consistency, and label loss on the estimated gaze (`LBL_W`).
**Weaknesses found:**
- The estimator was dead (§3, Phase 5).
- It redraws every pixel, so the output is blurrier and less noisy than the skin around it.
- Blinks are erased (0 kept), the eye is darkened, and motion is over-smoothed.
- Detector AUC 1.00, even after meeting compression.

### 4.2 Pixel-mover / flow (`proto/r13_flow/train_flow.py`), current best direction
```
input: 256×64 patch + target gaze (0,0)
  ├─ geometric prior: rough iris shift computed from estimated gaze → camera
  └─ small CNN (~100k params, 0.139 GMAC), FiLM-conditioned on target
        outputs: flow field (±8 px), brightness gain, disocclusion residual (new white of eye)
  └─ warp the input by (prior + flow) [bicubic since v2], apply gain + residual
  └─ (v3) add fresh, skin-matched noise only where pixels moved, not on strong edges
```
Losses:
- gaze (W_GAZE 5), cycle consistency (W_CYC 0.2);
- flow penalty only on identity pairs (so it doesn't learn to stay still);
- an aux head on pre-FiLM features;
- Columbia real-pair L1 + LPIPS;
- (v3) eyelid-aperture slope W_LID 2;
- (v3) adversarial W_ADV 0.05 ramped in, with a PatchGAN discriminator, R1 penalty, and meeting-codec augmentation (½ size + JPEG q60).

Anti-collapse metrics: `follow` (does the eye follow the target; target ≫0, we get ~0.7) and `dflow_px` (how much it moves).
**Why it's promising:** it keeps the real skin, lashes and lighting, and it's tiny and fast.
**Weakness:** interpolation loses fine texture. That is the remaining detector cue.

### 4.3 GeoWarp (`proto/geowarp`)
A per-user calibration measures the iris centre when you look at the camera. Live, it detects the iris and warps only it to the calibrated position, using a smooth radial warp.
- It has **the most natural motion** (real blinks, no flicker).
- But it doesn't change the eyelid, so judges still read "looking down" (6–7°).
- Planned fix: a small residual network for the eyelid (`proto/geowarp_res`, data ready at `logs/geowarp_res/data.npz`).

### 4.4 Gaze-blind ST-ED (`proto/r13_gazeblind`): dropped
Encoder plus an adversary that removes gaze information from the code; the decoder draws camera gaze. No fair gain.

### 4.5 Locked Gaze (the reference; from its open-source code, *not* its weights)
- The same idea as our ST-ED: a 256×64 two-eye redirector (Maxine-style).
- Plus a careful pipeline: landmark smoothing (One-Euro/Kalman), gating when you look far away, blink passthrough, difference compositing.
- Its weights were trained by the author on data we don't have. We never copied them.
- We can't run LG on Kaggle (Core ML is Mac-only), so we can't put it on our fair scorecard.

---

## 5. Current scoreboard (fair tests)

**Gaze error (degrees, lower is better; best possible ≈3):**

| Model | Other people (mpii) | 40 unseen | You (reading) | Your video | Head movement |
|---|---|---|---|---|---|
| Live own model mf5_acc1 | 7.0 | 7.4 | 4.0–6.0 | 2.4–6.0 | 6.6–10.8 |
| Shield mf11d | 6.4 | 7.3 | **3.8–4.4** | **3.6–3.8** | 5.5–9.9 |
| Flow A (flow4gn) | **5.3** | **6.1** | 7.5–8.6 | 6.1–7.7 | 5.7–9.1 |
| Flow B (flow3gn) | 5.6 | 6.5 | 6.0 | 4.2–4.8 | **5.0–6.4** |
| Flow v1 + calibration | 6.75 (eth) | — | 4.7 | **3.4** | 6.3 |
| GeoWarp | 10.1 | — | 5.4–5.8 | 5.2–6.9 | 5.6–8.0 |
| LG (old 2-person test only) | ~3.45 | — | not measured | not measured | — |

**Realism (detector AUC; 0.5 = undetectable):**

| Model | Raw | After meeting compression | Eye width out/in |
|---|---|---|---|
| No edit (just looking away) | 0.81 | 0.72 | 1.00 |
| ST-ED live / shield | 1.00 | 1.00 | — |
| Flow B / v1 | 0.99 | 0.79–0.80 | 1.06–1.10 |
| Flow v2 | 0.99 | 0.92 | 1.03–1.05 |
| Flow v3 (smoke run, different probe) | 0.79 | 0.83 | ≈1.00 |
| GeoWarp | 0.60* | — | — |

*The GeoWarp detector was trained on only 5 people, so this isn't comparable.

**Detector cues** (what gives us away, ranked):
1. texture inside the eye (iris 4×, lids 2.4× the attention of other areas);
2. the eye is blurrier and less grainy than the skin;
3. eyes too wide (flow);
4. darker eye, no blinks, over-smooth motion (ST-ED).

The edge of the patch is **not** a giveaway.

---

## 6. Every problem we faced, and what we did

| # | Problem | Cause | Fix / status |
|---|---|---|---|
| 1 | LG weights can't be used outside the Mac app | Licence | Use them only read-only for Track A; build our own model |
| 2 | Colab TPU night wasted | Setup bugs, connected-time quota | Moved to Kaggle, 4 accounts |
| 3 | Stuck at ~7° for 10 rounds | Dead estimator + 2-person test + pitch bias + noisy labels | DETACH_EST, bigger fair test, new architectures |
| 4 | Snapshot shook live | Landmark jitter 1.3–3.6 px | Dropped; learned that smoothing matters |
| 5 | Iris-only can't fix up-down | The eyelids carry the up-down cue | All new models must move the lids |
| 6 | Judge gaming | Optimising against judge1 | judge2 never used for training; cross-check |
| 7 | Gaze-blind looked great in training | Training metric ≠ fair metric | Always judge with the fair scorecard |
| 8 | Flow collapsed to copying | Loss let "do nothing" win | Aux head, flow penalty only on identity, follow metric |
| 9 | Round 11 crash `NoneType.detach` | ST-ED list has empty slots | Skip None, unit test |
| 10 | Kaggle quota / queue | 30 h/week/account | Plan runs; accounts 1 & 3 empty this week |
| 11 | **Mac froze** (load 44–48, swap 10–12 GB) | Amazon Q extension 3.7 GB, local scoring, scrapers, WhatsApp watcher | Removed extensions, rule: **zero heavy compute on the Mac**, stopped the watcher |
| 12 | First dot recording useless | Camera 0 = OBS Virtual Camera (logo) | Use camera 1 (FaceTime) + test photo first |
| 13 | Eval kernel failures | mediapipe version on py3.13, flat dataset unzip, upload drops | Separate pip installs, glob fix, small code dataset, retrying watcher |
| 14 | Every model detectable (0.99) | Edits blur and widen the eye | Detector-driven fixes: v2 → v3 |
| 15 | v2 got worse after compression | Ghost edges from re-injected high-pass | v3 adds fresh noise only where pixels moved |
| 16 | Eye-openness loss did nothing | Math error: the derivative of a bump averages to 0 | Replaced with a least-squares slope (W_LID) |
| 17 | Detector could cheat | Real and edited came from different datasets | Matched classes + control tests |
| 18 | Agent stalled 17 h waiting | The watcher hung on status UNKNOWN | Watchers loop with retries + 2 h self-check |
| 19 | Core ML Neural Engine gives wrong pictures | Likely an fp16 overflow in normalisation layers | Paused; GPU fp16 correct but slower |
| 20 | ETH-XGaze unavailable | Needs an institution and supervisor | Dropped; use SaccadeJS + Columbia + synthetic |

---

## 7. Verification system (the "roles")

Every step is checked by these roles before the next step starts:
- **Mathematician:** loss formulas, scales, stability, statistics (confidence intervals). *Example catch:* the v2 openness loss was mathematically ≈0.
- **Data scientist:** no person in both train and test, correct labels and alignment, matched real/edited classes. *Example catch:* detector rows that included trained-on people.
- **ML engineer:** shapes, smoke runs before full runs, export compatibility. *Example catch:* bicubic warp needs ONNX opset ≥16.
- **AI trainer / tuner:** no collapse (copying, GAN failure), learning curves.
- **AI scientist:** does this actually serve the goal? *Example catch:* ghost edges; "realism not improved yet" in the v1 smoke run.
- **Researcher:** what the literature and Locked Gaze do.
- **Architect:** designs the new model families.
- **Reviewer** (added for v3): re-checks the whole chain at the end.

Hard rules for all of them:
- never use judge2 for selection;
- Kaggle private;
- no tokens printed;
- no LG weights;
- nothing replaces the live model without a live test with you.

---

## 8. Where things live (map)

| Path | What |
|---|---|
| `eyelock.py`, `live/` | Track A live app (LG models, v4.2) |
| `eyelock_ours.py`, `models_ours/` | Our own model runtime + ONNX models (mf5_acc1 live, mf11d shield) |
| `windows/`, `windows_ours/`, `windows_flow/` | Windows clients |
| `train/kaggle_twoeye/inner_twoeye.py` | ST-ED training code |
| `train/orchestrator.py` | Kaggle launcher, watcher, auto-promotion (`--v10`, `--v11`, `--v12`) |
| `train/record_dots.py` | Dot recorder (camera 1, `--cam-every`, `--head-moves`) |
| `train/build_columbia_pairs.py` → `data_raw/columbia_pairs/` | 5,600 exact pairs |
| `train/lp_teacher/` | LivePortrait teacher |
| `proto/r13_flow/` | Pixel-mover (v1/v2/v3) |
| `proto/r13_gazeblind/`, `proto/geowarp*/`, `proto/speed/` | Other prototypes, speed work |
| `bench/unified/` | Fair scorecard + `detect.py` |
| `proto/kaggle_eval/` | Kaggle scoring kernels |
| `logs/research_r11/*.md` | All role reports (flow, detector, columbia_flow, geowarp, gazeblind…) |
| `logs/unified/kaggle5-7`, `logs/detect*` | Score results |
| `docs/LOCKED_GAZE_MODEL_ARCHITECTURE.md` | LG's design notes |

---

## 9. Honest position today (25 Dec)

- **Accuracy on you:** close to the goal (3.4–3.6° vs the ~3° floor).
- **Accuracy on strangers:** 5.3° vs LG's ~3.45°, so not there.
- **Undetectable:** **not there.** The best is 0.79 (raw 0.99); v3 is the first model trained to beat the detector.
- **Real time:** the ONNX model takes 60–100 ms on the CPU. That's too slow until the Neural Engine bug is fixed.
- **Live app:** still v4.2 (Track A), unchanged.

## 10. What comes next

1. **v3 result** → if AUC ≤0.6: speed work, then a live test with you, then a blind A/B with friends.
2. If 0.6–0.8: run B with a sharpening fix (MTF compensation) and stronger adversarial training.
3. If >0.8: switch to a **texture-aware re-synthesis** model trained against the detector, closer to LG, plus **LivePortrait artificial pairs** for thousands of faces and **GazeGene** synthetic eyes for variety.
4. Always: the reviewer pass, unseen-people tests, and nothing goes live without your test.
