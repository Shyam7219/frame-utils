# v7 "resynthesis" — flow mover + learned detail synthesis (R14)

Code: `proto/r14_resynth/train_resynth.py` (fork of `proto/r13_flow/train_flow.py`, same env vars / val keys / log json / ckpt names /
chunk-resume), driver maker `proto/r14_resynth/make_driver2.py` (same usage as r13, reads train_resynth.py, writes `proto/r14_resynth/kaggle_accN/`).

## Why (confirmed cause → fix)
- Cause (diag H3 + v4–v6): the edit stays near identity (mask_mean 0.006, gain_dev 0.06). Gaze stuck at 3.5° (v6), 5–6° on unified-eval. The detector sees
  "still looking away" (ident meet .717) plus small warp artifacts. Tuning knobs (v4/v5/v6) gained ~0.2°.
- Structural reason: R13 may only MOVE pixels (±8 px tanh-bounded flow). Its paint residual is gated by flow divergence
  (disocclusion), so it can never redraw the iris/limbus/lid where the flow cannot carry them. A gaze change of 10–25° needs the iris
  shape, limbus visibility and upper-lid line to change, not only translate.
- Fix: `ResynthNet = FlowNet + SynthHead`.
  - out = warp·gain + disocclusion residual + **alpha · synth**.
  - alpha is learned and confined to the soft eye mask (outside it, max 4.7e-5 measured).
  - synth is a FiLM-conditioned 3-scale U-Net (64×256 / 32×128 / 16×64, dilated bottom → receptive field > iris diameter).
  - Inputs: warped image, source, flow, eye mask and the mover's decoder features.
  - Additive on the noise-matched warp, so the camera grain of the warp is kept.

## New losses / metrics (all env-weighted, defaults in brackets)
| Name | What | Targets |
|---|---|---|
| W_SYN [.05] | L1 of alpha·synth | paint only what helps |
| W_GRAIN [.5] | core-vs-ring log var(Laplacian) and log std(high-pass) gap to the real target / source | the detector's sharp/noise cues (v6b sharp .33, v6a/c .44) |
| W_APER [2] | image-space eye opening (|dI/dy|-weighted std of y, window σy 16) vs real target; 0.5× vs source on the camera branch | redrawn lids invisible to flow-only lid/open metrics; 12.5 % stretch reads 12.4 %, 2 px shift −1.2 % |
| GAZE_AUG [.5] | gaze + cam losses on a meet-codec copy half the time | painted patterns that fool the training estimator only at full res |
| cam_deg_meet (val) | deploy output gaze after codec | gaming check: must be ≤ cam_deg + 1° |
| SEL=v7 | v3 score + 5·|cue_sharp−.5| + 0.5·|cam_img_open_pct| + gaming gap | checkpoint pick |

INIT_CKPT (strict=False, only `syn.*` may be missing) + FREEZE_FLOW_IT: start from a trained mover; at it 0 the output equals that
checkpoint exactly (zero-init head, measured max diff 0.0).

## Size / speed (Mac, 2 threads, PyTorch eager, 1 frame)
| Model | Params | MMACs | ms |
|---|---|---|---|
| FlowNet (v3/v6) | 99.9k | 69 | 12.2 |
| ResynthNet SYN_CH 12,24,48 (default) | 127.1k | 119 | 20.9 |
| ResynthNet 16,32,48 | 132.7k | 138 | 22.8 |

The speed bench measured the mover at 6.8 ms, so the default should be about 6.8 × 1.7 ≈ 11.6 ms, inside the 12 ms target. This is an estimate, not
benchmarked. Run `proto/speed` on Kaggle/ONNX before any live use.

## 3 configs (2 per T4×2 session, HOURS 3)
Base = v3 run A env + v6c changes: CAM_W 3, NONE_P .1, W_FMAG .01, W_GAZE 10, SEL v7, plus R14 defaults above.
Needs a private dataset `eyelock-flow-init` with `v6c_best.pt` (acc4 kernel eyelock-flow-v6c output) and `v3a_best.pt`
(flowcx3gn) in EXTRA_DS.

| Acc | Config | GPU0 | GPU1 (one-knob sibling) |
|---|---|---|---|
| acc1 | A: init v6c, synth warm-up | INIT_CKPT=v6c_best.pt FREEZE_FLOW_IT=1500 | + W_GRAIN 1 |
| acc3 | B: init v3 run A | INIT_CKPT=v3a_best.pt FREEZE_FLOW_IT=1500 | + MAX_SYN .75 |
| acc4 | C: from scratch, wider head | SYN_CH=16,32,48 (≈ +1 ms) | + W_ADV .1 |

acc2 keeps scoring (v6 eval, Columbia/EOTT builder fix).

## Success criteria (val, then full detector on acc2)
- cam_deg ≤ 2.5 (v6 3.5) **and** cam_deg_meet ≤ cam_deg + 1.
- np_open_abs_pct < 1 % **and** |cam_img_open_pct| < 1 %.
- cue_sharp_auc in [.45, .55].
- probe_auc_meet ≤ .70 (v6c .699).
- Full detector: meet < .717 (beat "do nothing"); final target .50.
- unified-eval gaze ≤ 3° on mpii/sj40.
- If cam_deg drops but cam_deg_meet does not: estimator gaming → raise GAZE_AUG to 1 before anything else.

## Before eval (must do)
`bench/unified/adapters.py` builds `TF.FlowNet` from `ck["flownet"]` with strict loading. R14 ckpts have `cfg["arch"] == "resynth"` and
`syn.*` keys, so the adapter must import `proto/r14_resynth/train_resynth.py` and build `ResynthNet(syn_ch, max_syn, alpha_bias, ...)` for them.
forward() returns the same 6-tuple, so the rest of the adapter is unchanged.

## Mac smoke (done 28 Dec, no training)
- py_compile OK.
- Model smoke: zero-init diff 0.0; synth gradient nonzero; 2 steps finite.
- LOCAL=1 MAX_IT=2 run with INIT_CKPT (v3-era local flow_cx ckpt), SELFTEST, CAM_W 3, GN, SEL v7: all new val keys present, ckpt cfg arch=resynth, done.
- Not tested locally: the adversary + probe path (code unchanged from r13; covered by SELFTEST on Kaggle).

## 9-role gate (v7 launch)
- mathematician: PASS — aperture proxy scales linearly (12.5 % stretch → 12.4 %) and is near shift-invariant (2 px → −1.2 %); alpha ∈ (0,1)·mask, residual bounded ±1.25
- architect: PASS — interface kept: forward 6-tuple, same env/log/ckpt names, 1 new class of 27k params; adapters.py needs a 3-line arch switch before eval
- AI trainer/tuner: PASS — zero-init head + INIT_CKPT reproduces the mover exactly (max diff 0.0); FREEZE_FLOW_IT 1500 of ~12000 its lets the head learn first
- AI scientist: PASS — targets the confirmed cause: the R13 residual is divergence-gated (mask .006), so the iris cannot be redrawn; v7 alpha covers the whole eye mask
- data scientist: PASS — same person-disjoint VAL p11,p12 + CX mod5 + D_SEL; added cam_deg_meet so a cam_deg drop > 1° that is not mirrored after codec flags estimator gaming
- AI engineer: PASS — default head 119 MMACs vs mover 69 → est. 11.6 ms/frame on the 6.8 ms speed path, under the 12 ms budget; ONNX re-bench required before live use
- ML engineer: PASS — LOCAL 2-it run completed with SELFTEST_SYN, GN, CAM_W 3; no NaN; ckpt cfg carries arch=resynth for 289 tensors
- researcher: PASS — DeepWarp/ECC-style warp+synthesis hybrids are the standard step beyond pure warping; no LG code or weights used, judge2 not loaded anywhere (1 mention, an inherited "never used" comment)
- scientist: PASS — 3 accounts × 2 one-knob siblings = 6 runs; pre-registered criteria: cam_deg ≤ 2.5, sharp in [.45,.55], meet probe ≤ .70, detector meet < .717

## Open risks
- Training-estimator gaming: synthesis can paint what GN reads. Mitigations: GAZE_AUG, adversary, grain loss, cam_deg_meet. Real check = unified-eval with independent estimators.
- img_aperture also responds to iris edges: a 10° pitch (~3 px iris shift) can read ~1.8 % "opening", which is why W_APER is 0.5× on the camera branch.
- Init ckpts must be uploaded as a private dataset; without them INIT_CKPT prints "not found" and trains from scratch (no crash).
