# R11 Architect: three new architectures for EyeLock (19 Dec 2026)

Baseline being replaced: `train/kaggle_twoeye/inner_twoeye.py`. It is ST-ED (DenseNet encoder/decoder, 256x64 two-eye FAZE patch) plus a WarpHead. It learns "make image A look like the gaze of image B" from pairs of different frames of the same person.
Shipped result: 6.98 deg lab eye-contact, 10.57 deg ETH-XGaze judge (Locked Gaze: 3.45 / 6.91). The mf10 round got worse, not better (7.56 to 8.27).

## 0. Why we are stuck at about 7 deg (the diagnosis drives the designs)

1. **The gaze signal is indirect.** ST-ED has to *encode* gaze into a latent, *rotate* it, and *decode* it back. Each of those three steps adds degrees of error. The encoder's gaze estimate is only about as good as a cross-person estimator (5-7 deg on unseen people), and that error carries straight into the output. More data or bigger models have not moved it in 10 rounds.
2. **The pair target is noisy.** Frame B differs from A in blink, lighting, micro head pose and label noise (TabletGaze, GI4E and SaccadeJS labels are estimates). The L1 and LPIPS losses to B therefore reward blur and "average eyes". That is where the sticker look comes from.
3. **Redirection is not personal.** The app is used by one person, but the model is generic. The user's own kappa angle (the visual axis vs the optical axis, about 5 deg and different per person) is never learned. Locked Gaze probably gets part of its edge from being geometric and not learned.
4. **There is no temporal state.** Every frame is solved independently, so there is nothing to stop flicker.

Every design below removes at least two of these causes.

**Key measurement to run first (about 30 min, no training).** Run both judges on the user's own *genuine* camera-look frames (we already have dot and camera-look recordings). The mean angle they report is the **floor**: a perfect editor cannot score below it honestly. If the floor is about 3 deg, then 3.5 deg is reachable. If the floor is about 5 deg, the judges themselves are biased on this face, and we should calibrate the target to judge 1 and verify on judge 2 (see Arch 1, step D). Everything else depends on this number, so measure it before believing any plan.

---

## Architecture 1: GeoEye, an analytic eyeball-rotation warp, a personal iris-target map, and a tiny refiner

The idea: do not *learn* gaze. Rotate a fitted 3D eyeball by exactly the angle needed to put the iris where **this user's iris actually sits when they look at the camera**. That target is learned from their own camera-look frames. A small net only cleans up what geometry cannot do: revealed sclera, eyelid follow-through, and the specular highlight.

```
webcam frame
  └─ MediaPipe FaceLandmarker (478 pts incl. iris 468-477, head pose matrix)   ~3-5 ms (already in pipeline)
       ├─ per eye: eye corners c1,c2, lid contour, iris centre i, iris radius r_i
       ├─ head pose (yaw,pitch,roll), eye-opening
       │
       ├─ [Personal Target Map T]  tiny ridge/MLP (≈200 params):
       │      (head yaw, pitch, roll, eye-opening) -> target iris centre i* in eye-corner coords
       │      fitted ONLY on the user's genuine camera-look frames
       │
       ├─ [Eyeball fitter]  sphere centre e, radius R≈ k·|c1c2| (k fit per user once), iris on sphere
       │      current optical axis  o = normalize(i_3d - e);  target axis o* from i*
       │      rotation Q = rot(o -> o*), clamped to |Q| ≤ 25° (no edit when user looks far away)
       │
       ├─ [Analytic flow]  for every pixel p inside the lid mask: back-project onto sphere, rotate by Q^-1,
       │      project -> source pixel s(p).  Pixels outside the sphere/lids: flow = 0.  (pure math, <1 ms, GPU/Metal or numpy)
       │      Highlight handling: detect specular blob (top-k luma in iris), inpaint it before warp, paste it back at
       │      its ORIGINAL image position (highlights stay fixed to the light, not to the eye)
       │
       └─ [Refiner R]  small U-Net, input = [warped eye crop, source crop, flow, lid mask, occlusion mask] (2 eyes, 64x96 each)
              output = residual RGB (tanh, ×0.15) + soft blend alpha + small lid offset (upper-lid follows pitch)
              ~1.5-3 M params
       -> paste back with feathered mask (existing compositor)
```

**Temporal stability.** All the "decisions" are low-dimensional: Q (2 angles), i*, and e. A One-Euro filter on these about 8 numbers gives zero shake with no learning. The refiner sees the previous output as an extra input channel (optional), or we just apply a temporal loss.

**Inputs/outputs.** In: an RGB frame plus landmarks. Out: the edited frame. Runtime params are about 2-3M (refiner) plus MediaPipe.

**Losses (refiner only; the geometry has no parameters to train apart from T).**
- Reconstruction on *self-pairs*: take a genuine frame Y with iris i_Y. Analytically warp it *away* by a random Q (±5-20 deg) to get X. Then the refiner must map warp(X, Q^-1) back to Y. This is supervised exactly, with no label noise, because the target is a real frame. Use L1 on the eye region, LPIPS-alex, and an FFT/high-frequency L1 on the iris ring to stop the iris going soft.
- Cross-frame pairs (EOTT, MPII, the user's dots): A = reading frame, B = the same person looking at the camera with similar head pose (|Δpose| < 3 deg). Loss: L1/LPIPS on the eye region, weighted low (0.3) because B is noisy.
- Gaze-judge loss: L2CS-R18 on the output gives camera-look (0,0) after the user's kappa offset. **The ETH-XGaze R18 is held out and never used for gradients or checkpoint selection, only for the final report.**
- Identity/iris loss: on the iris disk, compare the colour histogram and a Gabor-texture descriptor of the output against the source iris. Use the cosine distance of iris-ring ArcFace-style features if we have them; the histogram plus Gabor is enough to start.
- Flow smoothness: there is no learned flow, so none is needed. If the lid-offset head is used, add TV on the lid offset.
- Temporal: run on EOTT/user video clips. Loss is ‖out_t − warp_flow(out_{t−1})‖ on static-background regions, with the flow computed by RAFT-small offline from the *input*.
- Adversarial (optional, phase 2): a patch discriminator on 32x32 iris patches for real vs edited, at weight 0.01.

**Data recipe.**
- T (target map): about 300-1,000 user camera-look frames across head poses. We can record these any time. It takes 5 minutes: look into the lens while slowly moving the head. Fit takes milliseconds on a Mac.
- R (refiner): self-pairs from *any* face video, which is effectively unlimited: EOTT (30 people), MPII, TabletGaze, the user's recordings. No gaze labels are needed because the synthetic warp gives the pairing. Add 20-30% user frames for personal texture.

**Params and latency (Apple M-series).** MediaPipe 3-5 ms (already paid). Analytic flow under 1 ms. Refiner at 2x64x96 input with base 32 channels, 4 levels: about 0.4 GFLOP, 1-2 ms on ANE via CoreML. Total added cost is about 3 ms, well under 15 ms.

**Why this would beat 7 deg.** Gaze accuracy no longer comes from a learned latent. It comes from (a) MediaPipe iris localisation, which is sub-pixel at about 0.5-1 px on a 30-40 px eye, roughly 1-2 deg, and (b) a *personal* target fitted on genuine camera-look frames, which removes the kappa error and the cross-person estimator error, the two biggest terms today. Real iris pixels are moved, never generated, so there is no sticker, and the iris size is preserved by construction. Shake is a filter on about 8 numbers.

**Risks / uncertain.**
- MediaPipe iris jitter in bad light or with glasses. Mitigations: the One-Euro filter, plus a confidence gate that skips the edit when the iris fit residual is high. Uncertain how bad it is on the user's actual webcam, so measure it on day 1.
- Large upward redirection reveals sclera under the upper lid, which the refiner must invent. The webcam is above the screen, so the edit is mostly *upward* (+8-15 deg). Raising the iris needs the upper lid to rise too. The lid-offset head handles this, but it is the hardest part, so expect some failures here.
- If the judges are biased on this face (the floor is high), true camera-look will not score 3.5. That is why the T fit has an optional "judge-1 calibrated" mode, always validated on judge 2.
- Sphere model error at grazing angles. Small rotations (under 20 deg) are fine. Clamp beyond that.

---

## Architecture 2: RefWarp, a reference-bank correspondence warper (few-shot, generalist)

The idea: the network does not *imagine* a camera-look eye. It **retrieves** the user's own camera-look eyes from a bank and warps them, with cross-attention correspondence, onto the current eye. The iris texture, colour and size come from real pixels of the same person.

```
bank build (once, 2 min recording): K≈64 user camera-look eye crops, keyed by (head pose, lighting stats, eye-opening)
runtime:
  current crop X (2 eyes, 64x96) ──► shared encoder E (MobileNetV3-ish, 1/4 res, 64ch) ─┐
  retrieve top-3 refs by key ──────► E ────────────────────────────────────────────────┤
                                                                                       ▼
                    Correspondence block: cross-attention at 1/4 res (16x24 tokens, local window 7x7 around
                    the analytic iris-shift prior) -> per-ref flow F_k + confidence c_k
                                                                                       ▼
                    Fusion decoder: softmax(c_k) blend of warp(ref_k, F_k) + warp(X, F_self)
                    + residual RGB + mask   (keep X's skin/lids/lighting, take iris/sclera from refs)
                    + ConvGRU state (16x24x32) for temporal coherence
  out -> composite
```

**Inputs/outputs.** In: the current crop, 3 retrieved refs, and the previous GRU state. Out: the edited crop, flows, masks and the new state.

**Losses.**
- Supervised: take person P from EOTT/MPII/TabletGaze/the user. X = a non-camera frame. Target Y = a camera-look frame of P with nearest head pose (Δ < 3 deg), *excluded from the bank*. Bank = other camera-look frames of P. Use L1/LPIPS on the eye region with an iris-ring high-frequency loss.
- Lighting mismatch: before the L1, apply a per-channel affine colour match of Y to X outside the eye. This stops the model being punished for unrelated lighting changes.
- Gaze-judge loss with L2CS-R18 (train), ETH-XGaze held out.
- Cycle: out → (redirect back toward X's gaze, using X itself as the "reference") → should reconstruct X. This gives an unpaired signal on reading frames with no Y.
- Flow smoothness: edge-aware TV on F_k, plus a forward-backward consistency term on F_self.
- Temporal: warp the previous output by input optical flow and penalise the difference. Also add GRU-state truncated BPTT over 8-frame clips.
- Identity: iris colour histogram and Gabor/LPIPS iris-ring loss between the output and the *refs* (this is where the texture should come from).

**Data recipe.** Any multi-person dataset that has camera-look frames per person. EOTT has about 30 people. MPII has 15 near-zero-gaze subsets. TabletGaze is weaker (no camera-look). Add the user's recordings heavily (30%). Camera-look frames for public datasets are selected with |label| < 4 deg.

**Params and latency.** Encoder about 3M, correspondence about 1M, decoder about 3M, GRU about 0.3M, total about 7-8M. Attention at 16x24 tokens with a 7x7 window is cheap: about 1.2 GFLOP for 4 images, about 4-6 ms on ANE. Uncertainty: windowed attention and grid_sample conversion to CoreML can fall back to GPU or CPU, which is a 2-3x latency risk. Measure early with coremltools.

**Why it would beat 7 deg.** The target gaze *is* a real camera-look image of the same person, so gaze error ≈ correspondence error + the head-pose mismatch between bank and frame. The network never estimates gaze angles. Texture is real.

**Risks.** It needs camera-look frames per training person, and public sets have few, so supervision is thin: about 30-45 people. Bank lighting differs from live lighting (morning vs night). Correspondence can fail on blinks (gate with eye-opening). It is the most engineering of the three. Novelty is moderate: it is akin to reference-based face reenactment and few-shot talking heads, but it has not been published for gaze, as far as I know (uncertain).

---

## Architecture 3: PersonaFlow-T, a person-specific recurrent flow student distilled from LivePortrait with unpaired cycle self-supervision

The idea: stop trying to generalise. Train a model *only for this user*. Use LivePortrait plus the judge-guided solver as an offline teacher on the user's good-quality footage. Add unpaired cycle-consistency between the user's natural "reading" and "camera-look" frames, so the student also learns where the teacher fails. Give it recurrent state.

```
X_t (two-eye 256x64 FAZE patch)  ┐
out_{t-1} warped by input flow  ─┼─► tiny encoder (4 levels, 24/48/96/128 ch)
h_{t-1} ConvGRU (1/8 res)        ┘           │
       (+ cond: target gaze offset Δg = kappa-corrected camera direction − current estimate from a SEPARATE
        user-calibrated gaze head, 2 numbers, FiLM)
                                             ▼
                decoder -> backward flow F (2ch, 1/2 res, upsampled) + occlusion/refine mask m + residual r
                out_t = m·warp(X_t, F) + (1−m)·(warp(X_t,F) + r)
```

**Training stages.**
1. **Teacher pairs.** Run lp_solve on about 20-40 min of the user's sharp, well-lit video (dot sessions plus normal calls) to get (X, X_LP) pairs. Keep only pairs where *both* judges agree the LP output is under 3 deg and the iris colour histogram is unchanged. Expect 30-60% yield.
2. **Distillation.** L1, LPIPS and iris-ring high-frequency loss to X_LP; flow distillation if LP flow is exported (L1 on flow); gaze loss with L2CS (train), ETH-XGaze held out.
3. **Unpaired cycle on the user's own frames.** The reading set R and the camera-look set C come from many minutes of the user. G_fwd(R) must fool a small *personal* discriminator D trained on C. G_back(G_fwd(R)) ≈ R (one network conditioned on a ±Δg sign). This extends past the teacher to bad light, glasses and blur, where LP fails.
4. **Temporal.** 16-frame clips with truncated BPTT. Loss ‖out_t − warp(out_{t−1}, flow_in)‖ plus flicker loss on the iris-centre trajectory: penalise the second derivative of the iris centre in the output.

**Losses summary.** Distillation L1/LPIPS/HF, gaze judge (one judge trained, one held out), identity (iris histogram/Gabor plus face-recognition embedding of the full face crop after compositing), flow TV plus Jacobian-determinant penalty (no fold-overs), temporal warp plus jerk loss, GAN at 0.01-0.05.

**Data recipe.** The user only. Record 3 sessions × 15 min (morning, evening and night light; with and without glasses if relevant), with half the time reading and half looking at the camera, plus dot sessions for the gaze head. LP pairs are generated on Kaggle T4 (LP runs about 10-20 fps on T4, so 40 min of video at 6 fps sampling is about 15k frames, roughly 2-4 GPU-hours).

**Params and latency.** About 4-6M (flow U-Net) plus a 0.5M gaze head. About 0.8 GFLOP at 256x64, 3-5 ms on ANE. grid_sample needs care in CoreML (use iOS17+/macOS14 `grid_sample` op, or precompute flow-to-remap on GPU via Metal).

**Why it would beat 7 deg.** Person-specific models remove the cross-person generalisation gap, the 7.4 vs 11 deg unseen-person gap in our own table. The teacher gives near-exact targets on easy frames. The cycle/GAN keeps the student from inheriting the teacher's failures.

**Risks.** It overfits to recorded conditions, so a new room or haircut means re-recording (that is acceptable for a one-user app). LP teacher quality caps the student. LP is known to struggle in dim or blurry frames, which is exactly the "bad-webcam" test. GAN training on a small personal set is fiddly. Judge gaming risk is highest here (strong gradients, small data), so the held-out judge is mandatory. It does not generalise, so the "unseen webcam people" metric will not improve. That metric is irrelevant to the product but is in our scorecard.

---

## Comparison

| | GeoEye (1) | RefWarp (2) | PersonaFlow-T (3) |
|---|---|---|---|
| where gaze accuracy comes from | geometry + personal camera-look target | retrieved real camera-look refs | teacher + personal cycle |
| learned gaze latent? | no | no | partly (Δg cond) |
| real iris texture | yes (moved pixels) | yes (refs) | yes (flow) |
| shake control | filter on 8 numbers | GRU + temporal loss | GRU + jerk loss |
| added latency | ~3 ms | ~5-6 ms (+ CoreML risk) | ~4 ms |
| params | 2-3 M | 7-8 M | 5-6 M |
| needs Kaggle GPU to first result | **no** (geometry works untrained) | yes, multi-day | yes (LP gen + training) |
| biggest unknown | upper-lid / sclera reveal quality | correspondence under light change | LP yield + GAN stability |
| expected eye-contact deg (honest guess) | 3-5 | 4-6 | 3.5-5.5 (user only) |

---

## Pick: build GeoEye (Architecture 1) first

Reasons: it attacks the actual bottleneck, which is learned gaze error and missing kappa. It produces a *measurable* number on day 1 with no training at all. Every piece is reusable: the personal target map and the analytic flow become the prior for RefWarp's correspondence window and the conditioning for PersonaFlow-T. Even if the refiner disappoints, the analytic warp alone tells us within a day whether geometry gets under 5 deg.

### 3-day plan

**Day 1: geometry only, Mac only, no training**
1. Floor measurement (30 min). Run both judges on the user's genuine camera-look frames and record the floor in this file. Also run both on the current shipped outputs for the same clips, as a sanity check against 6.98.
2. Record 5 min of camera-look frames with slow head motion (yaw ±20, pitch ±15), plus 5 min of reading. Store them alongside the existing dot data.
3. Write `geoeye/target_map.py`. Normalise the iris centre into eye-corner coordinates (origin at the corner midpoint, x along c1→c2, scaled by eye width). Fit ridge regression from (yaw, pitch, roll, opening) to (u*, v*). Report the leave-one-session-out error in px and the equivalent degrees.
4. Write `geoeye/flow.py`. Sphere fit (R = k·eye width, k grid-searched on camera-look frames so that iris shift per degree matches dot data), rotation, back-projection, lid mask from MediaPipe lid contour, specular highlight lift/re-paste. No refiner yet: holes are filled by a plain `cv2.inpaint` / stretch.
5. Plug it into a copy of the live pipeline behind a flag (not the shipped `eyelock_ours.py`). Run it on the lab testset and bench, then score with the existing bench scripts on judge 1 and judge 2, plus a flicker metric (iris-centre jerk).
6. **Go/no-go:** geometry-only gaze under 5.5 deg on judge 1 and judge 2 both better than the current model means continue. If it is not better, check the T-map error vs MediaPipe jitter to see which dominates before going further.

**Day 2: refiner training on Kaggle (2-4 accounts in parallel, different seeds/loss weights)**
1. Build self-pair data offline. Take EOTT, MPII and TabletGaze frames plus about 30% user frames. Apply a random analytic rotation (±5-20 deg, biased upward) to get X, then compute the inverse warp. The target is the original frame. Save 256x64 two-eye patches plus flow, masks and lid contours as npz (the same format convention as the current uploads).
2. Train the refiner (2-3M U-Net) for 3-5 h on T4. Losses: L1+LPIPS+iris HF L1, judge-1 gaze loss (L2CS) at 0.5, iris histogram, TV on lid offset. Checkpoint selection uses judge 1 on the val people only. ETH-XGaze is not touched.
3. Account variants: (a) no lid-offset head, (b) lid head, (c) plus patch-GAN at 0.01, (d) user-frame share 60%.

**Day 3: integrate, temporal check, decide**
1. Export the best refiner to ONNX/CoreML and time the full loop on the Mac (target under 15 ms end-to-end).
2. Tune the One-Euro parameters on Q and i* using recorded video. Metrics: iris jerk and a visual A/B.
3. Full scorecard, including the held-out ETH-XGaze judge, the bad-webcam set and unseen people. Promote only under the existing "better on both tests" rule.
4. Write results back into this file. If the lab number is below 5 deg but the upper lid still looks wrong, the next step is PersonaFlow-T with GeoEye flow as its initial flow (residual learning), and LP pairs only for the lid/sclera region.

### Honest uncertainties
- I have not measured MediaPipe iris jitter on this user's webcam. If it is above 1.5 px at 640x480, the gaze floor of this design rises to about 4-5 deg unless the input is upsampled or the iris is refined (sub-pixel ellipse fit on the iris edge is a cheap fix).
- The "upward" edit (webcam above the screen) is the hard direction because of the upper lid. Geometry alone will look slightly "bug-eyed" at more than 12 deg. How much the small refiner can fix is unknown until day 2.
- Whether the judges agree with *true* camera-look on this face is unknown until the floor measurement. That single number decides if 3.5 deg is achievable honestly.
- Locked Gaze's 3.45 is measured by our lab judge, and we do not know how it is built. It may already be essentially this geometric approach.
