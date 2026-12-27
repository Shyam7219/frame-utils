# Columbia exact pairs as a direct pixel target for the flow mover (24 Dec)

## What changed (`proto/r13_flow/train_flow.py`, all opt-in, default off)
- `CX_P` (0.3 used): share of samples taken from `cg_exact_pairs.npz` (same person + head pose, target = that person's REAL camera-look photo). Loss = the usual L1/LPIPS/gaze/cycle/cam terms, but now against a real target.
- Target re-aligned to the source by global phase-correlation shift (head jitter between shots is not the mover's job). Drops: shift > 6 px (189), estimator says target is > 10° off the person's own camera look (443). Kept 4,968 / 5,600.
- Person hold-out: 11 Columbia people (id % 5 == 0: 0005…0055) never trained on, neither as exact pairs nor as `cg*` near-pairs (TRAIN "other" 86 → 75 = 45 Columbia + 30 EOTT).
- New VAL keys on held-out exact pairs: `cx_*` (prior on) / `cxnp_*` (prior off); `id_l1` = copy-the-input baseline.
- `SEL=cxmix`: gaze_deg + 10·l1 + cx_gaze_deg + 10·cx_l1 + 5·cx_lpips (judge2 never used).
- Drivers: `proto/r13_flow/kaggle_acc3cxs` (smoke), `kaggle_acc4cx` (3 h, KUSER4/eyelock-flow-cx). Private datasets `KUSER3/eyelock-cgpairs`, `KUSER4/eyelock-cgpairs`.
- Rest of recipe = flow_acc3 (CAM_W 1, TP_P 0.3, PRIOR_P 0.8, seed 2).

## Role checks
- **Mathematician:** proxy prior already lowers real-pair L1 at it 0 (0.094 vs copy 0.103 locally) → prior sign/scale right. Score terms are same order (gaze ~3, 10·l1 ~3, cx terms ~3).
- **Data scientist:** all 56 people pass filename/label check (report.json). Alignment lowers non-eye |a−b| 14.1 → 12.5 grey levels (rest = lighting/expression between shots, so L1 has a floor). Patches are FAZE 64×256. No train/val person leak (checked by people count).
- **ML engineer:** local 4-it CPU check OK; Kaggle GPU smoke (0.2 h, 1,291 it) OK.
- **AI trainer:** no copy-collapse: smoke VAL follow 0.67, dflow_px 0.48, np_follow 0.62; cx_l1 0.126 < id 0.135.
- **AI scientist:** flag: held-out cx_lpips does not improve (0.073 at it 0 → 0.075), only L1 does. Realism vs a real target is not yet better than prior-only warping.

## Smoke (acc3, 0.2 h) VAL
| it | gaze_deg | follow | dflow_px | cx_gaze_deg | cx_l1 (copy 0.135) | cx_lpips |
|---|---|---|---|---|---|---|
| 0 | 5.84 | 0.09 | 0.00 | 4.16 | 0.132 | 0.073 |
| 1200 | 2.85 | 0.67 | 0.48 | 1.56 | 0.126 | 0.075 |

## Full run v1 (`KUSER4/eyelock-flow-cx`, 3 h, 20,890 it; best = it 15,000) → `train/outputs/flow_cx/flow_seed2_best.pt`
Held-out-people VAL (11 Columbia people, real targets): cx_l1 **0.113** vs copy 0.135 (−16 %), cx_lpips 0.073 → **0.065**, cx_gaze_deg 4.16 → 1.26. p11/p12 VAL: gaze_deg 2.69 (flow_acc3 2.61), follow 0.71, dflow_px 0.44 (no copy-collapse). AI-scientist LPIPS flag from the smoke is resolved: LPIPS does fall in the full run.

### Unified scorecard (acc2 eyelock-unified-eval, logs/unified/kaggle6; flow3gn/flow4gn re-run there, numbers identical to kaggle5)
rel gaze error, deg (lower is better); sharp = eye sharpness out / real camera-look (1 = real)
| cand | mpii eth | mpii l2cs | shyam eth | shyam l2cs | video l2cs | stress l2cs | sharp mpii/stress |
|---|---|---|---|---|---|---|---|
| flow4gn | 7.13 | 5.20 | 7.48 | 8.63 | 7.67 | 9.06 | 0.69/0.52 |
| flow3gn | 7.63 | 5.26 | 6.05 | 5.96 | 4.21 | 6.44 | 0.67/0.50 |
| **flowcxgn** | 7.76 | 5.42 | 6.83 | 6.76 | 4.61 | 8.09 | 0.70/0.48 |
| flowcxgnnp | 7.72 | 5.39 | 6.77 | 6.47 | 4.99 | 8.76 | 0.67/0.48 |
| f3c (cal) | 7.11 | 5.10 | 4.29 | 4.78 | 3.48 | 5.71 | 0.65/0.46 |
| **fcxc** (cal) | 6.75 | 5.05 | 4.72 | 4.59 | 3.39 | 6.34 | 0.66/0.45 |

### Detector (acc2 eyelock-detect, logs/detect_cx) AUC real camera-look vs ours, 81 people (0.5 = undetectable)
| cand | AUC | meeting codec | sharp cue | noise cue | EAR out/in (stress, video) |
|---|---|---|---|---|---|
| ident (no edit, gaze floor) | 0.81 | 0.72 | 0.50 | 0.50 | 1.00–1.01 |
| flow3gn | 0.992 | 0.792 | 0.29 | 0.38 | 1.07–1.10 |
| flowcxgn | 0.992 | 0.799 | 0.29 | 0.38 | 1.06–1.08 |

**Verdict v1:** the real-pair target helps on held-out real pairs (pixel + LPIPS) and with `cal:` is best on mpii and video, but without `cal:` it is a bit worse than flow3gn on gaze, and it is **not less detectable**. The detector giveaways (blur/denoise inside the eye, eyes ~7 % wider) are untouched by a better pixel target: they come from the warp itself.
Caveat (data scientist): the detector's Columbia rows (AUC 1.0) include people that both flow models trained on; the eott/mpii rows are the cleaner read.

## v2 = v1 + detector fixes (`KUSER4/eyelock-flow-cx2`, 3 h)
- `WARP=bicubic` grid sampling; `HP_SIGMA=0.8`: the input's high-pass (5-tap Gaussian residual) stays in place and only the low-pass is moved, so the eye keeps the sensor noise of the skin. Unit checks: zero flow gives an exact identity (max err 3e-6).
- `W_OPEN=5`: per-eye lid-aperture term = Gaussian-window mean of −∂fy/∂y (+0.10 for a 10 % vertical stretch, 0 for a pure translation; both checked).
- Cfg stored in the checkpoint (`warp`, `hp_sigma`); `bench/unified/adapters.py` reads it (old checkpoints unchanged); `eyelock-eval-code` dataset re-versioned with it.
- Smoke (0.15 h, 900 it): follow 0.57, dflow 0.39 px, open_pct ≈ 0.0 %. **Mathematician flag:** the flow-divergence aperture is already ~0 % while the detector's landmark EAR says +7 %, so this proxy may not catch what EAR sees (likely iris/lid moving up together, or gain). Judge by the detector's ear_ratio.
- ONNX note (ML engineer): bicubic GridSample needs opset ≥ 16; Core ML support is unverified.

## v2 results (`train/outputs/flow_cx2/flow_seed2_best.pt`, best it 5,500; acc2 runs 25 Dec → logs/unified/kaggle7, logs/detect_cx2)
VAL: gaze_deg 2.56, follow 0.76, dflow 0.45 px (no collapse), cx_l1 0.121 (v1 0.113: in-place high-pass costs pixel L1), open_pct ≈ 0.
| cand | AUC raw | AUC codec | sharp cue | noise cue | EAR out/in | mpii eth | shyam l2cs | video l2cs | stress l2cs |
|---|---|---|---|---|---|---|---|---|---|
| ident (floor) | 0.81 | 0.72 | 0.50 | 0.50 | 1.00 | – | – | – | – |
| flow3gn | 0.992 | 0.792 | 0.29 | 0.38 | 1.07–1.10 | 7.63 | 5.96 | 4.21 | 6.44 |
| flowcxgn (v1) | 0.992 | 0.799 | 0.29 | 0.38 | 1.06–1.08 | 7.76 | 6.76 | 4.61 | 8.09 |
| flowcx2gn (v2) | 0.993 | **0.915** | **0.42** | **0.44** | **1.03–1.05** | 7.80 | 7.67 | 7.09 | 8.56 |
| fcx2c (v2 + cal) | – | – | – | – | – | 6.78 | 5.26 | 4.16 | 7.86 |
(sharp out/real-camlook: v2 0.72/0.73/1.19/0.67 on mpii/shyam/video/stress vs flow3gn 0.67/0.67/1.08/0.50)

### Role checks on v2
- **Data scientist:** detector Columbia rows still include trained-on people; eott/mpii rows agree (eott 0.97 → 0.99, worse; mpii 0.95 → 0.92, better).
- **Mathematician:** EAR fell to 1.03–1.05 though the flow-divergence term was ≈ 0 already, so the gain is mostly from bicubic/hp, not W_OPEN; the openness proxy is too weak for what EAR measures.
- **AI trainer:** no collapse, but gaze is worse without `cal:` (shyam l2cs 7.67 vs 5.96).
- **AI scientist (main flag):** the per-frame cues got closer to real (sharp 0.29 → 0.42, noise 0.38 → 0.44), but **codec AUC got worse, 0.79 → 0.915**. Likely cause: the in-place high-pass also keeps the iris/lid EDGES at the old position (a ghost edge). That is visible after downscale and also pulls the gaze back. Net: v2 is not shippable; v1 ≈ flow3gn.

## Next step
Replace in-place high-pass with *noise-only* re-injection: estimate the input's noise σ on the skin (MAD of a 3×3 Laplacian) and add matched fresh noise only where |flow| > 0.3 px, gated off on strong edges. Keep bicubic. Make W_OPEN act on landmark-style lid positions, or use the detector's EAR as a validation metric. Add the detector (codec AUC on held-out people) to checkpoint selection.

## v3 = v1 recipe + bicubic + fresh matched noise + online adversarial D + lid term (25 Dec)
### What changed (`proto/r13_flow/train_flow.py`, all opt-in; old checkpoints load unchanged)
- **No in-place high-pass** (HP_SIGMA 0, so no ghost edges). `NOISE`: fresh noise is added after the warp, matched to the skin. σ = 1.4826·MAD(3×3 Laplacian on skin)/√20 per channel, and the cross-channel correlation ρ is taken from the same Laplacians. Added variance = σ²·(1 − Σw²ₓΣw²ᵧ), using the bicubic weight energy at each pixel's sub-pixel offset. That is exactly 0 for zero or integer flow. The noise is gated to |flow| > ~0.3 px and muted on strong edges (smoothed gradient / `NOISE_EDGE`). Run A uses NOISE 1.25 and NOISE_EDGE 0.4.
- `SHARP` (optional, run B only): MTF compensation. It unsharp-masks the *warped* image by 1/√kept − 1, so nothing from the old position comes back.
- **Adversarial** (`W_ADV` 0.05, ramped over it 2000→4000; D trains from it 300). D is a PatchGAN with 48–192 channels (no spectral norm: the SN version was too weak in smoke 1). Loss is non-saturating with lazy R1 (γ 1, every 4 its), D Adam 2e-4 (0.5, 0.99), D frozen during the G loss.
  - REAL = a person's genuine camera-look frame (gaze < 4°). OURS = an unused off-camera frame (8–25°) of the same person with the nearest head pose, redirected to (0,0) and blended with the eye mask.
  - Both classes get the same flip/roll and the same codec, chosen per batch (straight-through JPEG): p 0.5 meet (0.5× area + q60 + bicubic up, identical to detect.py) or q90 at full resolution.
- **People:** D trains on D_TR (57 people, 573 pairs). D_SEL (19 people, 190 pairs; md5 % 5 == 0) is never seen by D. An assert enforces that neither pool contains VAL p11/p12, LAB p13/p14, ME, or the 11 CX_VAL Columbia people.
- **Held-out probe** at each eval: a fresh ImageNet ResNet18, 150 steps, fixed seed, 2-fold person-disjoint inside D_SEL, scored raw (q90) and meet. This makes the AUC comparable across checkpoints; the online D AUC is logged too. Also logged: the detector's sharp/noise cue AUCs (cue_feats), the same cues without noise (`*_plain`), and an ident floor.
- `W_LID` 2: eye-aperture term = edge-weighted LS slope of fy vs y in each eye window, so a translation gives 0 and a vertical scale s gives s exactly.
  - Mathematician fix: the v2 `W_OPEN` was the window mean of a derivative of a compact bump, so it is ≈0 for *any* local motion. That explains open_pct ≈ 0 while EAR read +7 %.
- **SEL=v3** = cxmix + 10·(probe_auc_meet − .5)₊ + 5·(probe_auc_raw − .5)₊ + 0.5·|cam lid %|. It is only eligible once W_ADV is fully on, and every eval checkpoint is saved. judge2 is never used.
- `SELFTEST` (on Kaggle): identity max err 0.0; lid: translation 0.000, +10 % scale 0.100. Noise σ 0.05 after a ½-px warp: 0.025 → 0.041 with fresh noise (82 % in the Laplacian domain, hence NOISE 1.25).
- Eval wiring: `bench/unified/adapters.py` reads cfg noise/noise_edge/sharp; `kernel_detect/detect.py` and `kernel_acc2/run_eval.py` pick up `flow_cx3_best.pt`; `eyelock-eval-code` was re-versioned.

### Smokes (acc4 `KUSER4/eyelock-flow-cx3smoke`, 0.3 h each → train/outputs/flow_cx3smoke, flow_cx3smoke2)
| run | it | gaze_deg | follow | dflow | cx_l1 | cam_lid % | probe AUC raw/meet (ident) | online D AUC | cue sharp/noise (ident .47/.47) |
|---|---|---|---|---|---|---|---|---|---|
| s1 (SN D 32 ch, NOISE 1) | 1000 | 2.99 | 0.67 | 0.55 | 0.129 | +0.1 | 0.82/0.78 (0.70/0.67) | 0.65 | 0.38/0.40 |
| s2 (no-SN D 48 ch, NOISE 1.25, edge .4) | 1200 | 2.94 | 0.69 | 0.59 | 0.131 | −0.3 | 0.79/0.83 (0.71/0.67) | 0.74 | 0.39/0.41 |
- **ML engineer:** both smokes run end to end on a T4 with the adversarial path, R1, probe and resume state. About 3,800 it/h (v1 ran about 6,500): the D step, CPU JPEG and probe evals cost time.
- **AI trainer:** no copy-collapse (follow 0.67–0.69, dflow 0.55–0.59). No GAN collapse: s2 d_real/d_fake 0.65/0.55, d_loss 1.36 (≈ 2 ln 2), online AUC rising 0.52 → 0.74. s1's D was too weak to give any signal.
- **Mathematician:** loss terms at full weight: adv 0.05×0.6–0.8 ≈ 0.04, lid 2×|≈0.003|, against l1 2×0.13 ≈ 0.26, gaze 5×~0.05 rad. So adv is a low-weight nudge, as intended. Selection terms are of the same order (cxmix ~7, AUC terms 2–3, lid ≤ 2).
- **Data scientist:** the assert passed. D_SEL = cg0002/07/09/19/34/37/39/47/48/49, et01/17/18/28/39, p04/07/08/09, none in CX_VAL (multiples of 5). The final detector's clean read = col0005…col0055 + MPII p11–p14: never seen by G, D or the selector. EOTT, Columbia-train and Shyam rows still include trained-on people.
- **AI scientist (flag):** in-probe sharp/noise cues did not move with NOISE (0.38 → 0.41). The giveaway is texture lost to interpolation, not only the sensor-noise floor. Run B was meant to test SHARP, but acc3 and acc1 are both at the 30 h weekly GPU limit, so only run A went.

### Full run A (`KUSER4/eyelock-flow-cx3`, 3 h, 13,0xx it; best = it 5000 by SEL=v3) → `train/outputs/flow_cx3/flow_seed2_best.pt` (+ every eval ckpt `_it*.pt`)
In-training VAL at the selected it 5000 ≈ end of the run. gaze_deg 2.75, follow 0.71, dflow 0.46 (no copy-collapse). cx_l1 0.119 (v1 0.113, copy 0.135), cx_lpips 0.066, cx_gaze 1.3°, cam lid −0.2 %.
- Probe AUC (D_SEL people) raw 0.76–0.82, meet 0.73–0.79; ident 0.71/0.67. So the edit is still more detectable than the gaze floor, and the probe moves only within its own noise (±0.04, 19 people) over the run.
- Online D at the end: d_real 0.71 / d_fake 0.27, g_adv 1.47. D wins but there is no collapse: follow holds at 0.69.
- **Cues (AI scientist):** in-probe sharp 0.37 → 0.42 and noise 0.39 → 0.44 over the run, and the `*_plain` value (same output with the fresh noise off) differs by only ≤ 0.005. So **fresh noise contributes ~nothing to the cue**. The gain comes from bicubic and the D pushing the flow.

Unified scorecard (acc2, logs/unified/kaggle8; rel error, deg; sharp = out / real camera-look):
| cand | mpii eth | mpii l2cs | shyam l2cs | video l2cs | stress l2cs | sharp mpii/stress |
|---|---|---|---|---|---|---|
| flow3gn | 7.63 | 5.26 | 5.96 | 4.21 | 6.44 | 0.67/0.50 |
| flowcxgn (v1) | 7.76 | 5.42 | 6.76 | 4.61 | 8.09 | 0.70/0.48 |
| **flowcx3gn (v3 A)** | 7.60 | 5.69 | 5.25 | 3.45 | 7.64 | **0.78/0.58** |
| fcx3c (v3 + cal) | 7.07 | 5.34 | 4.97 | 3.59 | 6.57 | 0.77/0.61 |
(the mpii abs error is worse for v3: eth 11.27 / l2cs 7.5 vs v1 9.51 / 6.88)

Detector (kernel_detect):
- First acc2 run (v5): reproduced flow3gn 0.992/0.792 and flowcxgn 0.992/0.799 exactly, then **SIGFPE** while generating flowcx3gn.
- Faulthandler (v6) located it: `fresh_noise` → `torch.randn_like(w[:, :1])` on a strided view, CPU path in the adapter.
- Fix: contiguous `torch.randn(shape)` + `nan_to_num`. This changes the RNG layout only, not the distribution, so the trained ckpt is unaffected. `eyelock-eval-code` was re-versioned.
- Re-run v7 (ident + flowcxgn + flowcx3gn) and an acc4 mirror (`KUSER4/eyelock-detect` on the private `KUSER4/eyelock-eval-mirror` + `eyelock-eval-code`) are both **queued on Kaggle**.

Parallel runs launched (all private, all QUEUED on Kaggle GPUs at the time of writing):
- **B** acc1 `KUSER1/eyelock-flow-cx3b`: run A + SHARP 1, NOISE 1.0.
- **C/D** acc3 `KUSER3/eyelock-flow-cx3cd`: two configs in one T4×2 session (new `proto/r13_flow/make_driver2.py`, one config per GPU). C = A with W_ADV 0.1; D = C + SHARP 1, NOISE 1.0.

## v3 brain note (2026-12-27)
- Detector kernel SIGFPE was torch.randn in `fresh_noise` on CPU; replaced by numpy RNG, eval-code dataset re-versioned, detect relaunched (acc2).
- v1 flowcxgn detector: raw AUC 0.992 (CI .984-.998), meet-codec 0.799; EAR ratio ~1.07; real-vs-real 0.487 (detector sane). Roles: mathematician - CIs bootstrap over people; data scientist - real-vs-real control ok; ML eng - smoke not rerun, one-line RNG change; trainer - n/a; scientist - v3 must drop raw AUC far below 0.99 to serve goal.
