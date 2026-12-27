# R13 "pixel-mover" redirector (neural architect), 20 Dec 2026

The model **moves the real eye pixels** (ECC-Net / DeepWarp family). It does not paint a new eye.
- It outputs a bounded dense flow, a brightness gain map, and a small RGB residual.
- The residual is only allowed where the flow opens up new area (disocclusion).
- This targets the old complaints (sticker look, too sharp, black iris, too big, shaking), because the iris texture, size and sharpness come from the input frame itself.

**Status:** the code is Kaggle-ready, the smoke tests pass, and ONNX and Core ML conversion works. **It has not been trained yet, so there is no quality or gaze number.**

Mac rules followed:
- After the user's "no heavy compute on the Mac" rule, only tests under 1 minute on 2 threads were run. Local training was stopped.
- **No latency was measured.** It was postponed on the coordinator's instruction because the machine was overloaded (load 25–44).
- The camera was never opened, nothing was pushed to Kaggle, and nothing was committed.
- I did not edit `inner_twoeye.py`, `orchestrator.py`, `eyelock*.py` or `live/`. `git status` shows those files as modified by other roles, not by me.

## Files
- `proto/r13_flow/train_flow.py` is the trainer and the model.
  - Same data and environment conventions as `train/kaggle_twoeye/inner_twoeye.py`: downloads MPIIFaceGaze + FAZE labels, uses the identical FAZE 256x64 normalisation, globs the same optional `/kaggle/input` sets, and uses `gaze_best.pt` for the gaze loss.
  - Same run mechanics: 40-min chunks, resume, exit 3, `/kaggle/temp/DONE`.
  - `LOCAL=1` runs the identical code on `train/mpii_twoeye_256x64.h5`.
- `proto/r13_flow/make_driver.py` wraps the trainer in the same crash-proof driver as `train/make_multiface_driver.py`.
  - It bakes the environment variables into the script and writes `proto/r13_flow/kaggle_acc{N}/{train_flow_driver.py, kernel-metadata.json}`.
  - It does not push.
- `proto/r13_flow/export_flow.py` exports to ONNX and Core ML, checks the numbers, and measures latency (set `NO_BENCH=1` to skip the latency part).
- Outputs:
  - `logs/research_r11/flow_files/tiny_overfit.log`
  - `smoke_run.log`
  - `export/` (ONNX + `.mlpackage` + `export_report.json`)

## Design
**Input:**
- the patch (3x64x256, ST-ED prep, [-1, 1])
- `cond` (7 values): target pitch/yaw, current gaze × has, has-flag, (target − current) × has. Setting has = 0 means "no current-gaze estimate"; 30 % of training samples are drawn this way.
- `prior` (2x64x256 px): zeros, or a GeoWarp geometric flow at inference.

**Network:**
- A MobileNet-style U-Net: 5 levels (16/24/40/64/96 channels, depthwise-separable blocks, one dilated block at 4x16), with skip connections.
- FiLM target conditioning at the bottleneck and at all 4 decoder levels.
- **99,905 parameters, 0.139 GMAC per frame.**

**Heads** (all zero-initialised, so at iteration 0 the model is exactly "warp by the prior"; with no prior it is identity):
- **flow** = prior + 8 px · tanh(·). It is predicted at 32x128 and bilinearly upsampled, which gives a smoother field and less shake. It is a backward flow: out(x) = src(x + flow).
- **gain** = 1 + 0.35 · tanh(·), one channel (ECC-Net brightness map), applied in [0, 2] space.
- **residual** = 0.5 · tanh(·) × sigmoid(mask) × **disocclusion gate**. The gate is maxpool5(clamp(1.5 · div(flow), 0, 1)): painting is only possible where the backward flow stretches the source (newly revealed sclera). The mask starts at about 0.02.
- **aux gaze head** on the bottleneck, supervised directly by labels. It keeps the "where is the eye looking now" signal alive; scientist.md found that ST-ED's estimate was dead. It is used only as a loss, never fed back.

**Proxy prior used in training.** GeoWarp flows are not available for MPII on Kaggle, so training uses a stand-in.
- It is a rigid translation under a soft blob around each eye (centres x = 63/193, y = 32; σ 24 x 11 px), flow = 18 px/rad × (target − current).
- I measured the scale on MPII patches (dark-pixel centroid regression on p00, p05, p10): +1 rad pitch moves the iris −10 to −19 px in y, and +1 rad yaw about −16 to −22 px in x.
- 50 % of training samples get the prior and 50 % get zeros, so both modes work.
- The real GeoWarp flow from `proto/geowarp` can go into the same input at inference (same pixel / backward convention), but **that has not been tested.**

**Losses** (weights set by environment variables W_*):
- 2 × eye-weighted L1 + 1 × LPIPS (alex) against the **real target image** (same person, head pose within 6°, gaze change within 25°)
- 1 × gaze loss from the **training estimator** `gaze_best.pt` (ResNet18, trained without p13/p14), never from the held-out judges
- 0.05 × edge-aware flow smoothness, plus 0.5 × gain smoothness
- 0.5 × residual sparsity
- 1 × **cycle a→b→a**
- the batch is bidirectional (a→b and b→a)
- 10 % identity pairs plus a small flow-magnitude term, so that "already looking there" means zero motion and no shake
- 0.5 × aux-gaze L1
- optional eye-contact term CAM_W (estimator change = label change), **off by default**

Data, validation and test splits:
- For "looks-only" datasets (sj, sx, gi, tg), the condition labels come from the training estimator rather than their biased labels.
- **Validation people are p11 and p12** (scientist.md found that selecting on p13/p14 leaks the test). p13 and p14 are never trained on and never used for selection.

## Verification (what was actually run)
| Check | Result |
|---|---|
| Patch builder on the Kaggle path (`faze_one`) vs local h5, p00 frames 0 and 500 | **identical**: 0.0 pixel diff, 0.000° label diff |
| Full training step, all losses (L1, LPIPS, gaze estimator, TV, residual, aux, cycle, bidirectional, prior/none mix) | runs on CPU: 6 iterations (19 Dec) and 4 iterations (20 Dec) without errors. Train loss 1.14 → 0.67 over 4 iterations (BS 4, noisy) |
| Tiny overfit, 2 real MPII pairs (Δgaze about 9°, same head pose), 25 iterations, 5 s | eye-weighted L1 **0.2007 (= identity copy) → 0.0833**. Flow learns about 2 px mean and 7.9 px max (at the bound); gain deviation 0.08; mask 0.04. Gradients reach every head |
| Generalisation (validation loss going down on unseen people) | **NOT shown.** On the overloaded Mac one iteration took about 15 s, and the runs were stopped under the no-compute rule. Only it-0 validation was logged (L1 0.37, LPIPS 0.25, estimator gaze 6.6°) |
| ONNX export (opset 17), compared with onnxruntime | full graph (with grid_sample) max diff 2.6e-5; fields-only graph 3.6e-7. Sizes 553 KB / 420 KB |
| Core ML (mlprogram, fp16, macOS13), all 4 compute units | **converts and runs.** Fields-only max diff **0.002–0.004 px**: fine. Full graph max diff **0.14–0.21** in [-1, 1] units on random-noise input: fp16 grid coordinates cost about 0.1 px, which random noise amplifies. Use the fields graph and warp on the host, or keep the grid in fp32 |
| Bug found and fixed | Core ML gave garbage (diff 7.6 px) when the export wrapper was left in train mode (BatchNorm). Fixed with `.eval()` on the wrappers; fp32 then matches to 2e-7 |
| Latency (CPU / GPU / ANE, ORT, cv2.remap host warp) | **postponed, not measured** |

To get latency later, run this once the Mac is quiet. It takes about 2 minutes:
```
.venv/bin/python proto/r13_flow/export_flow.py random logs/research_r11/flow_files/export
```
Expected size: 0.14 GMAC is about 1/30 of the shipped ST-ED redirector. That is an estimate, not a measurement.

## Kaggle launch (exact config)
```
# 1) build driver (one per account/seed); attaches <user>/eyelock-gazenet (gaze_best.pt) + datasets below
INNER_ENV='{"BS":"48","LR":"1e-3","MAX_FLOW":"8","PRIOR_P":"0.5","NONE_P":"0.3","CAM_P":"0.3","ID_P":"0.1","HEAD_TOL":"6","MAXD":"25","MPII_P":"0.6","USE_CG":"1","USE_ET":"1","USE_GI":"0","USE_SJ":"0","USE_TG":"0","VAL_SET":"p11,p12","EVAL_EVERY":"500","CAM_W":"0"}' \
EXTRA_DS=eyelock-columbia,eyelock-eott,eyelock-lppairs \
.venv/bin/python proto/r13_flow/make_driver.py 1 0 3
# 2) push (orchestrator/human): kaggle kernels push -p proto/r13_flow/kaggle_acc1
```
- **Outputs:** `/kaggle/working/flow_seed0_best.pt` / `_last.pt` (`{"flownet": state_dict, "cfg": {...}}`) and `flow_seed0_log.json`.
- **Second seed / ablation:** use acc2 with SEED 1 and `"CAM_W":"0.3"`, which adds the eye-contact term.
- **LP teacher pairs:** add `"TP_P":"0.2"` only if `eyelock-lppairs` is attached. They give a real target image for exactly the camera-look edit.
- **Budget:** 3 h on 2x T4. Iterations per second are unknown; per-image CPU prep (histogram equalisation for about 96 images per iteration) is the likely bottleneck.

## Risks (honest)
1. **No trained result yet.** Whether a pixel-mover beats GeoWarp's 6–7° (geowarp_C.md) is open. The network can learn lid and eye-shape motion as flow, but it cannot create corneal shading beyond what gain and the small residual allow.
   - Large upward moves above about 12° may still need painting, and the disocclusion gate restricts painting by design.
2. **Supervision mismatch.** MPII pairs differ in more than gaze (blinks, small head motion, lighting). Mitigations are the head-pose filter at 6° and the eye-weighted loss, but the L1 target is still not a pure gaze edit. LP teacher pairs are the cleanest signal.
3. **The gaze loss uses `gaze_best.pt`.** It is our own estimator (trained on MPII without p13/p14, plus personal data), so the model can learn to fool it. Selection uses L1 + LPIPS + 0.02 × estimator gaze on p11/p12. The held-out judges must stay out of training.
   - The inherited convention feeds it histogram-equalised images, although it was trained on raw RGB (same as inner_twoeye.py).
4. **The proxy prior is crude.** It is a fixed eye-centre blob, while real eye centres vary from about x = 42 to 63 px between people. Using the real GeoWarp flow as the input prior is untested (a train/inference distribution shift), but the 50 % zero-prior training means the no-prior mode is the safe default.
5. **The disocclusion gate is a heuristic** (positive divergence). Sharp flow edges at the lid could open it in the wrong place. The residual is also bounded (0.5) and L1-penalised.
6. **Domain:** flow and gain are predicted on the equalised patch. At inference, the fields graph lets the host warp the RAW (or higher-resolution) patch, which is the intended use. The residual, though, lives in equalised colour space, so it needs scaling or skipping on raw pixels.
7. **Temporal stability is not trained** (no video pairs). Smooth flow, identity pairs and flow predicted at 32x128 help, and an alpha-beta filter on the flow (Intel's approach) is the planned inference-side fix.
8. **Core ML:** whether ANE placement actually happens is unverified. The full graph has fp16 grid_sample error. The coremltools 9 + torch 2.15 combination is "untested" upstream, though it worked here.
9. **Untested code paths:** the CAM_W eye-contact term, TP teacher pairs, DataParallel/AMP on CUDA, and the extra datasets. All are syntax-checked and mirror inner_twoeye.py, but none has executed. A 10-minute Kaggle smoke (`HOURS=0.15`) before the full run is recommended.

## Update: Kaggle smoke diagnosis and fix
Run: `KUSER4/eyelock-flow-smoke`, 0.15 h, 1035 iterations. Logs are in `train/outputs/flow_smoke/`.

**Symptom.** VAL metrics stayed frozen at the identity-copy values: L1 0.3026, LPIPS 0.2307, flow 0.0000 px, gaze 6.81°.

**What was actually wrong.** There were two measurement bugs, and they hid a real training failure.
1. **VAL only ran prior-free mode.** Eval set has = 1 and prior = 0, so it measured only the mode where the network must create all motion by itself. It never measured deploy mode, where the proxy prior is on whenever the current gaze is known.
2. **The network learned no motion of its own in any mode.** TRAIN `flow_px` of 0.07–0.10 was almost entirely the proxy prior.
   - At it 0, VAL with the prior on 100 % gives 0.29 px. Prior on 35 % of training samples (PRIOR_P 0.5 × has 0.7) therefore predicts about 0.10 px, which matches TRAIN.
   - The network's own delta went to 0, and so did gain (gain_dev 0.0000).
3. **Cause: everything pulled toward identity, and the image loss barely pushed back.**
   - A tiny check on 120 p11/p12 pairs (same head pose within 6°, mean gaze change 6°/9°) shows that the correctly signed geometric move improves eye-L1 by only **0.7 %** over identity (0.2315 → 0.2299). Better on 55–61 % of pairs; the wrong sign is worse.
   - Frame-to-frame differences unrelated to gaze dominate L1/LPIPS about 100:1, so identity is almost the L1 optimum.
   - Meanwhile `W_FMAG` pulled the flow toward zero on **every** pair, and cycle at weight 1 is satisfied perfectly by identity.
   - The gaze loss (weight 1, in radians) was too weak to win.
4. **Label leak in the aux head.** It read bottleneck features **after** FiLM, and FiLM receives the current-gaze label through `cond`. So VAL aux error of 0.33° (has = 1 always) was fake; train showed 2.2° because 30 % of samples have has = 0.
5. **Selection score** was L1 + LPIPS + 0.02 × gaze. It is blind to small eye moves, so it picks the identity-like checkpoints.

**Changes (all in `proto/r13_flow/train_flow.py`).**
- **Aux head:** now reads the pre-FiLM `e4` features. No parameter change, so old checkpoints still load.
- **Eval:** reports deploy mode (prior on, plain keys) **and** prior-free mode (`np_*` keys).
- **New metrics:**
  - `dflow_px`: the network's own motion, |flow − prior|
  - `follow`: estimator gaze change ÷ requested change (0 = identity, 1 = full move)
  - `move_err_deg`
- **`W_FMAG`:** now applied only to identity pairs (a == b, where the true motion is 0), at weight 0.05.
- **Defaults:**
  - `W_CYC` 1 → **0.2** (Intel's ratio)
  - `W_GAZE` 1 → **5**
  - `PRIOR_P` 0.5 → **0.8**
- **Selection:** `SEL=gaze` (default) scores gaze_deg + 10 × L1. `SEL=image` restores the old score.
- **Tiny CPU check** (4 iterations, under 1 minute): runs clean and the new keys are logged.
  - At it 0 the deploy-mode VAL `follow` is **0.04**: a pure iris translation moves our training estimator only about 4 % of the request. This agrees with geowarp_C.md (estimators read lid and eye shape). The network has to learn more than translation, and `follow` is now the number to watch.

**Regenerated driver (not pushed).** `proto/r13_flow/kaggle_acc4`: KSLUG `eyelock-flow-smoke`, HOURS 0.15, the same environment as the last smoke except PRIOR_P 0.8 (CAM_W 0.3, TP_P 0.1, datasets columbia/eott/lppairs).

**Pass criteria for the next smoke:**
- VAL `np_dflow_px` and `dflow_px` clearly above 0 (above about 0.05)
- `follow` rising above the it-0 prior baseline (0.04)
- `gaze_deg` falling below 6.6

If `follow` stays near 0 with these weights, the next step is CAM_W 1 and TP_P 0.3. LP pairs are the only same-frame targets, where L1 actually sees the edit.

## Update: scorecard adapter (`bench/unified/adapters.py`, kind `flow`)
- **Space:** eye256. **Edit:** target = `meta["target"]`, i.e. the (0,0) camera look in the patch frame. The model has no head input; the head stays as it is because only eye pixels are moved.
- **Fields from one image, warp on the other:** flow, gain and residual are predicted from the equalised patch (as in training) and applied to the RAW patch. There is no colour matching.
- **Torch device:** follows `UNI_THREADS` / `UNI_GPU`.
- **Modes** (`flow:<ckpt>[:mode]`). The harness gives no current gaze, so it must be estimated.
  - `gn`, recommended: current gaze from our ResNet18 training estimator `gaze_best.pt` (not a judge), then deploy mode as trained (prior on).
  - `gnnp`: same, prior off.
  - `est` (default): current gaze from the model's own aux head, prior on.
  - `estnp`: same, prior off.
  - `none`: has = 0, never validated.
- **Current-gaze error** on p13 (7 frames, pitch/yaw MAE): aux head 3.9°/6.0° (yaw correlation 0.49); `gaze_best` 1.3°/2.1° (correlation 0.98). The aux head under-reads yaw, so `est` will under-correct in yaw.
- **The training VAL numbers used TRUE current-gaze labels** (follow 0.84, cam 2.3° for seed1), so they are an upper bound.
- **Self-check** (2 + 7 frames, all modes): output ≠ input, shape and dtype are kept, and the change is concentrated in the eye region (eye-area mean |d| 1.4–4.0 vs 0.6–1.9 outside).
