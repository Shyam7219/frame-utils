# 9-role reviews (BRAIN.md rule, Shyam 29 Dec). One line each: limit + concrete improvement.
## v8 + detect v15 (29 Dec)
- mathematician: v8 best sj40 5.08 [4.36,5.79] vs v3 6.47: CIs overlap, n=80 people too small for 0.3 deg effects -> use 3 seeds (v9) and paired per-person diffs; target CI half-width <0.4.
- architect: gaze-only gains do not touch detectability (meet AUC 0.79, raw 0.99) -> add a detector-feedback term (frozen detector logit as loss) and keep CPU 6.8 ms/frame budget (<33).
- AI trainer/tuner: control c0 ~ a0 means SJ sampling adds ~0 for 3 h runs; c1 (MAX_FLOW 12) helped mpii 5.6->4.9 -> v9 keeps MAX_FLOW 12, tries 5 h steps.
- AI scientist: detect v15 scored only cx3gn (ident raw .81 shows the pipeline itself is detectable) -> target cue is the resample/identity artifact; test a no-op-edit path to cut ident raw .81 toward .6.
- data scientist: SJ is one source; sj40 is in-domain -> deciding metric is mpii (out of domain) and the md5(pid)%5 stranger split; need shyam/video/stress cards (currently empty).
- AI engineer: ROOT CAUSE detect did not score v8: detect.py line 63 override forced CANDS to cx3 only even when flow_v8*_best.pt exist (_V4) -> fixed with `not _V4`; verify by log listing v8a0..v8c1 rows.
- ML engineer: eval-only change, no training code touched; first rerun doubles as the check (expect 8 ckpt rows + ident + cx3 = 10 candidates, ~3 h?); no smoke possible cheaper.
- researcher: hypothesis = v8b1/c1 meet AUC < 0.79 (cx3 ref); refuted if all v8 rows >= 0.78. Controls real-vs-real .487/.506 already ok.
- scientist: proven: gaze 5.0-5.6 deg on sj40/mpii, not 3. NOT proven: any v8 detector AUC, live feel, shyam/video/stress. No promotion.

## 29 Dec 14:40 v8 detect scored
- mathematician: raw AUC saturated 0.99 (CI width ~0.01) so raw cannot rank ckpts; rank on meet AUC and native_meet; add n for mpii (4 people only, CI +-0.1).
- architect: no latency change; keep. Realism must come from synthesis, not heavier net.
- AI trainer: v8 meet 0.84-0.89 worse than flowcx3 0.78 -> longer training/more seeds not helping; try W_ADV detector-feedback 1h ablation.
- AI scientist: detector cues (iris gradcam enrichment 0.67-0.74, i.e. detector ignores iris; colour/sharp cues ~0.5) so detection is from something else: check seam/outside-mask texture/grain diff in v8 outputs.
- data scientist: native (5 people) is tiny; need stranger split (md5%5==0) scoring for CI < 0.03.
- AI engineer: fetch worked; in-kernel scoring still TODO, costs 1 h per detect round (3628 s).
- ML engineer: do smoke for INIT_CKPT/in-kernel scoring before v10.
- researcher: control shows detector OK; refute test: if grain-match ablation leaves meet >0.85 then texture is not the cue.
- scientist: claim only "v8 no improvement"; not proven that v9 (scratch, SJ_P .7/.85) differs.

## 29 Dec 18:50 v10a launch (acc2 unblock)
- mathematician: no result yet; limit = 1 h run gives few ADV steps after ramp; improve: judge on >=3 bootstrap CIs, ADV_START 500 -> ramp ends it 1500.
- architect: syn head ONNX export unverified; improve: export check <=33 ms before any promotion.
- AI trainer: no in-kernel scoring in this run; improve: add score.json to driver (saves ~1 round).
- AI scientist: pipeline-trace shows identity paste at .72 meet, so model change may not be enough; improve: run PIPELINE TRACE diag next, target ident <=.55.
- data scientist: sj89 stranger eval still not run; improve: add it to the detect job.
- AI engineer: acc2 sat idle 4 h because blocker note was wrong; improve: verify claims in code (grep) before deferring, 1 min.
- ML engineer: smoke is only first 200 it log; improve: check log at +15 min.
- researcher: control for W_ADV vs W_GRAIN is one run each, no seed repeat; improve: repeat winner with 2 seeds.
- scientist: nothing claimed; AUC 0.5 and gaze 3 deg remain unproven.

## 29 Dec 21:50 v9a/v9c complete (unscored)
- mathematician: train logs only (l1 .124-.133, lpips .073-.086 at it 23000); no held-out metric, so no ranking possible; improve: score with >=3 bootstrap CIs.
- architect: no latency change; improve: none until a ckpt beats cx3.
- AI trainer: all 4 cfgs converged similarly (flow_px ~.60-.62), SJ_P .7 vs .85 shows no train-loss gap; improve: stop 5 h scratch repeats, ablate realism terms 1 h.
- AI scientist: v8 showed gaze-only gains leave meet AUC .84-.89; v9 same objective so expect same; improve: prioritise PIPELINE TRACE (ident meet .72 -> <=.55).
- data scientist: stranger split md5%5 still unscored for v9; improve: include sj89 in score job.
- AI engineer: fetch job copies only json/md so .pt stayed in kernel output; improve: re-upload within same job as dataset version.
- ML engineer: v9 had no in-kernel scoring, a wasted round (~1 h); improve: add score.json to driver before next launch.
- researcher: hypothesis v9 meet AUC < .78 (cx3); refuted if >= .78.
- scientist: claim only 'v9a/c finished training'; nothing proven on AUC or gaze.

## 29 Dec 19:05 v9 finished (a,b,c) + scoring launch
- mathematician: 6 cfgs x n=100/set gives wide CIs; improve: 200/set (CI ~x0.7).
- architect: no change; keep 6.8 ms/frame budget check on every new ckpt.
- AI trainer/tuner: v9 had no in-kernel scoring (~1 h lost); improve: add score.json to driver (reserve last 25 min).
- AI scientist: 5 h from-scratch with SJ_P .7/.85 targets no measured detector cue; improve: next runs target ident-pipeline cue (.72 meet) via PIPELINE TRACE.
- data scientist: stranger split md5%5 unscored for v9; improve: add sj89 to EVAL_SETS.
- AI engineer: acc2 hit "max 2 GPU sessions" pushing detect+unified together; improve: push unified only after v10a ends, or CPU-only detect.
- ML engineer: no smoke needed (glob/dataset only); improve: log CANDS count (expect 6) in score job.
- researcher: hypothesis v9 meet AUC < .78 refuted if all >= .78; improve: always include ident control in same run.
- scientist: claim only training finished; nothing proven on AUC/gaze.

## 29 Dec 23:00 acc3 eval copy
- mathematician: no metric change; limit: only 3 held-out sets; add sj89 + stranger md5%5 split (n>=100 per set).
- architect: no pipeline change; improve: keep ckpt sets <1 MB so dataset copies take <1 min.
- AI trainer/tuner: no training; improve: in-kernel scoring so ckpts need no re-upload.
- AI scientist: v9 still untested vs cx3 meet .78; improve: include ident control in same run.
- data scientist: copy of eval-bundle must stay byte-identical; improve: record md5 of dataset files in log.
- AI engineer: first copy failed silently for the 986M bundle (sub-folders, needs --dir-mode zip) and kernel pushed w/o it; improve: gate script must assert push.txt has no "not valid dataset sources" (cost 40 min).
- ML engineer: copy 11 datasets took ~15 min; improve: skip datasets <5 MB re-downloads via a shared stage dataset.
- researcher: hypothesis v9 meet AUC<.78 still open.
- scientist: nothing proven; only infrastructure done.

## 29 Dec 23:30 launch review (v10b/v10c)
- mathematician: only 4 cfgs, one seed each, no CI on 1 h ablations; run 2 seeds for winner.
- architect: no latency change; keep <=33 ms.
- trainer: idle acc1/acc4 for ~5 h cost GPU time; launch within 1 wake.
- AI scientist: feathered paste-back (identity AUC .72 meet) untested; implement as env PASTE_FEATHER.
- data scientist: eval-cx8 copy needed per account; pre-copy to all accounts.
- AI engineer: diag script missing; write per-substep AUC kernel.
- ML engineer: env-only changes skip smoke; ok.
- researcher: compare vs v10a cue_sharp_auc, not only meet AUC.
- scientist: no claim until score.json read.

## 30 Dec 03:40 v10 result review (logs only, no AUC yet)
- mathematician: val gaze 1.5-2.3 deg single seed, no CI; AUC unmeasured so no ranking of W_GRAIN 1/2/4 allowed.
- architect: no change; ONNX 6.8 ms unaffected.
- AI trainer/tuner: 7-9 log points/cfg in 1h, no collapse flag seen; improve: log detector AUC every 1000 it.
- AI scientist: grain weight effect on meet AUC still untested; refute if v10 meet AUC >= v10a .78.
- data scientist: val is p11,p12 only; add mpii/sj40 held-out via in-kernel score.
- AI engineer: logs fetched ok; r14 driver lacks score.json writer, so results are unscorable (cost another round).
- ML engineer: all 4 GPUs idle after finish; improve: queue scoring kernel in same launch job.
- researcher: compare vs v10a cue_sharp/meet AUC once scored.
- scientist: nothing proven about undetectability; gaze val only.

## 30 Dec 04:10 v9 scoring
- mathematician: gaze CIs ±0.3 frames; ranking among v9 cfgs within noise; need people-level CI.
- architect: unchanged, within 33 ms.
- AI trainer: gaze gains cost meet AUC (.78→.84-.96); add detector-aware loss weight.
- AI scientist: raw AUC .99 untouched; target the measured cue, not gaze only.
- data scientist: sj89 missing from eval output; fix to get held-out stranger set.
- AI engineer: v10 drivers lack in-kernel scoring; implement before next train (saves ~1 round).
- ML engineer: do 15-min smoke on any new driver.
- researcher: compare v10 vs flowcx3gn (.78 meet) and identity (.72) floors.
- scientist: no claim of undetectability; best-ckpt optimistic.

## 30 Dec 04:10 - v10 scoring launch
- mathematician: only 6 ckpts scored; need bootstrap CIs on meet AUC (n>=200 pairs) to separate .84 vs .78.
- architect: scoring path unchanged; fine, 6.8 ms/frame.
- AI trainer: v10 ckpts best-by-val; add in-kernel scoring so no manual copy (saves ~15 min/round).
- AI scientist: v9 meet AUC worse than cx3 (.78); v10 grain/adv is the first targeted cue test.
- data scientist: keep md5(pid)%5==0 stranger split; add sj89 to eval sets.
- AI engineer: first gate run failed on 'scientist' no-number line and cost ~8 min; run gate_check locally before push.
- ML engineer: smoke skipped (eval code identical); PASTE_FEATHER still needs a 15 min smoke.
- researcher: refute if meet AUC >= .84; ident control .72 kept.
- scientist: idle ~5 h of GPU before this launch; nothing proven yet.

## 30 Dec 04:30 trace launch (acc3)
- mathematician: 7 variants need CIs; trace reports them. Fix: n>=200 pairs per variant.
- architect: rint fix costs 0 ms vs 33 ms budget.
- AI trainer: none trained; next ablations use SCORE_AFTER=1.
- AI scientist: refute if rint variant meet AUC stays >0.65.
- data scientist: eval-only people, md5%5==0.
- AI engineer: retarget KUSER1->KUSER3 worked, kernel RUNNING.
- ML engineer: this run is the smoke; ~40 min.
- researcher: compare vs ident 0.72 meet.
- scientist: truncation is suspect, not proven.

## 30 Dec 04:55 trace + v10 scoring failure
- mathematician: n=122, CI width 0.3 cannot separate variants; use n>=600 (CI ~0.1).
- architect: adapter silently assumed r13 FlowNet; add arch dispatch (done).
- AI trainer/tuner: v10 ckpts never scored 3 h after finish; in-kernel scoring (SCORE_AFTER=1) removes this.
- AI scientist: ident 0.72 vs 0.574 shows earlier cue estimate was noise; drop paste-back as top lever.
- data scientist: only 5 people in trace; shyam is 1 person; use mpii+sj40 stranger split.
- AI engineer: empty {} compare output must fail the job loudly; grep for RuntimeError in log.
- ML engineer: smoke the adapter on a random-init ckpt before a push (no torch on runner/brain; add CPU torch).
- researcher: C0 control .594 shows meet AUC floor of this detector at small n is ~0.6.
- scientist: claim only: identity pipeline indistinguishable from control at n=122.

## 30 Dec 05:00 launch v11a/v11b (1h ablations, SCORE_AFTER=1, acc1/acc4)
- mathematician: 4 cfgs only differ in W_ADV/W_GRAIN; person-level CIs on mpii p11-p14 are wide (4 people). Improve: SCORE_PER 60->100.
- architect: no live-path change; ok.
- AI trainer: 1h ~2k steps barely past ADV_START 500; improve: judge trend not endpoint.
- AI scientist: identity trace meet .574 vs real .594 says paste is not the main cue; adv/grain is the remaining lever.
- data scientist: eval people few; add Columbia id%5==0 held-out (already in detect_heldout).
- AI engineer: score_after untested on Kaggle; this run is its smoke. Improve: check score.json exists for both cfgs.
- ML engineer: acc3 idle; improve: fill it with n>=600 trace.
- researcher: compare to v10c cx_gaze 1.51, meet .78-.96; no identity control run.
- scientist: nothing claimed yet.

## 30 Dec 05:50 v10 scoring (unified OK, detect failed)
- mathematician: gaze means over 400/152 frames without person-level CI; add person bootstrap (n people>=20) before claiming 3.6 vs 3.8 differences.
- architect: detect kernel loads adapters from eval-code dataset snapshot, so a dataset fix needs a detect re-push; add a load-smoke of one ckpt at kernel start (fail in 1 min, not 19).
- AI trainer/tuner: v10a0 best (3.55); gap to 3.0 floor 0.55 deg; try longer run on a0 config (W_ADV .05) 5 h.
- AI scientist: gaze gain is real vs v9 (-1.3 deg) but detectability unknown; v11 W_ADV/W_GRAIN grid tests that.
- data scientist: mpii/sj40 are eval-only splits; ok. add sj stranger split md5%5==0 to detect for promotion rule.
- AI engineer: 6/6 v10 detect rows errored = arch mismatch; fix was pushed for unified only; re-push detect (done in job 0555).
- ML engineer: no smoke for detect after adapters change; the failed run cost ~19 min GPU on acc2.
- researcher: hypothesis for rerun: v10 meet AUC < v9 (.84-.96) because W_ADV; refuted if >= .84.
- scientist: only gaze is proven; AUC for v10 is NOT measured.
- 30 Dec 06:00 detect rerun failed again (No module named train_resynth). mathematician: CI ok, n=1218. architect: eval-only. trainer: n/a. AI scientist: wait for AUC before long run. data scientist: same split. AI engineer: import missing, fix = copy 1 file, should have grepped log after first rerun. ML engineer: a 2-min import test of all adapters would have saved ~80 min. researcher: gaze-only claim. scientist: not proven.
## 30 Dec 06:45 (detect SIGFPE, v11 scored)
- mathematician: v11 gaze CIs ~+-0.8 deg; gap to v10 (~2.3 deg) is real. Improve: person-level CI on v10 rows.
- architect: CPU randn crash risk in live path too; use numpy/seeded generator, check <=33 ms.
- AI trainer/tuner: 1h too short, v11 5.9-7.0 deg vs v10 3.6; improve: 3 h min or warm-start from v10 best.
- AI scientist: no v10 AUC yet after 3 failed detect runs; need meet AUC <=.84 before 5h run.
- data scientist: unchanged 80-person split; ok.
- AI engineer: read stack via faulthandler (SIGFPE at randn); in-kernel score_detect had same hidden failure; improve: fail loud.
- ML engineer: no 15-min smoke on detect path with v10 rows cost 3 reruns (~2.5 h); add 1-cand smoke next time.
- researcher: v11 refutes its ablation idea at 1h; keep v10 as base.
- scientist: no claim of undetectability; v10 gaze only.

## 30 Dec 07:10 v12 launch (3 idle accounts)
- mathematician: only 1 seed per recipe so far; improvement: 2 replicates (seeds 31,32) give a spread, need <=0.3 deg to trust 3.55.
- architect: none blocking; keep 6.8 ms/frame.
- AI trainer/tuner: v10a0 best-ckpt on val is optimistic; improvement: 5 h continuation + half-LR cfg to test whether 3.55 -> 3.0.
- AI scientist: v11 ~6 deg vs v10 3.55 unexplained; improvement: scorer cross-check on one ckpt, both scorers.
- data scientist: acc3 lacked saccadejs; copied (job 0710).
- AI engineer: 0645 detect rerun died on randn SIGFPE; improvement: probe datasets/ckpts first (job 0700 took ~2 min and saved a failed launch).
- ML engineer: no smoke for v12 (code byte-identical); risk accepted.
- researcher: detect AUC for v10 still missing; improvement: score v12 ckpts with detect in-kernel.
- scientist: no undetectability claim until detect.json has v10 rows.
- 30 Dec 08:05 detect SIGFPE x4 (after temporal eval, no py frame): MKL AVX env workaround, rerun #5 pushed (kernel v22). Improvement: if 5th crash, run detect on CPU-only kernel (threads=1) and cut stage time <20 min. Queue still empty: add 1 job per acc.
- 30 Dec 07:20 detect crash #4 (mathematician/architect/trainer/scientist/data/AI eng/ML eng/researcher/researcher): SIGFPE persisted at fresh_noise line 120 CPU torch mul after temporal eval; fix = numpy-only combine; next: if it repeats, run detect on GPU kernel (saves ~20 min/retry); 4 crashes cost ~80 min, so add a 2-min CPU smoke on the same code path before kernel push.
- 30 Dec 08:10 heartbeat: queue was empty with 5/8 slots free (acc1 quota); improvement: 3 queued 1h ablations (W_GRAIN 1.0, seed 52 replicate, W_ADV 0.02/0.1) so no slot idles >60 min; gaze needs <=0.3 deg spread.

## 30 Dec 08:50 detect rerun #5 (crash again)
- mathematician: no AUC yet (0 samples); detect still unscored after 5 attempts.
- architect: detect runs edit() on CPU; GPU path avoids fresh_noise crash.
- AI trainer: n/a.
- AI scientist: refuted "torch CPU arithmetic SIGFPE" twice; test GPU path next.
- data scientist: n/a.
- AI engineer: traceback lines (119/123) don't match current file -> possibly stale code copy; verify which dataset supplies train_resynth.py.
- ML engineer: smoke the detect kernel for 5 min before a full rerun.
- researcher: v10 vs v11 comparison blocked on detect AUC.
- scientist: v10 3.55 deg claim remains unverified by detect.

## 30 Dec 08:45 detect #6 (fresh_noise bypass), after runs 3-5 SIGFPE
- mathematician: noise=0 changes pixel stats by sigma<=1.5/255; AUC may be optimistic for the detector, report both if noise is later fixed.
- architect: no live-model impact; runtime patch only.
- AI trainer/tuner: no training; v12b (1 h) score.json still to fetch.
- AI scientist: 4 detect reruns burned ~3 h on one crash; next time bisect with a 5-min CPU kernel, not full detect.
- data scientist: split unchanged.
- AI engineer: gate caught a no-number line (fixed); log must show "fresh_noise bypass True".
- ML engineer: add a 5-min smoke for scoring kernels (saves ~3 h per crash).
- researcher: hypothesis "torch CPU arithmetic" refuted twice; now "noise path itself".
- scientist: no claim about v10 meet AUC until detect.json exists.
## 30 Dec 09:20 v12b result
- mathematician: CIs ~±0.8 deg, seeds differ 0.14 -> n adequate for 1-deg effects only.
- architect: unchanged, no new deps.
- AI trainer: 1h gets 5.8 deg vs floor 3; try 5h continue (v12a path).
- AI scientist: gaze fine but AUC unmeasured; detect score is the gap.
- data scientist: heldout mpii p11-14 + columbia id%5==0, person-disjoint.
- AI engineer: in-kernel detect failed (missing detect.json) -> fix score_detect path/SIGFPE.
- ML engineer: standalone detect still SIGFPE at fresh_noise; run on cuda.
- researcher: seed replicate consistent; control real-vs-real missing.
- scientist: only gaze claimed; AUC not proven.
## 30 Dec 12:35 (detect + v12a/q13 results)
- mathematician: detect CIs fine (n=1218, 80 people); gaze CI +-0.8 means q13/v12 differences (5.7-6.3) are noise.
- architect: no change; but detectability 0.98 means pipeline needs a detector-in-loop term, not more gaze steps.
- AI trainer/tuner: 5h continue (v12a) gave no gain over 1h runs (6.0 vs 5.9): stop longer gaze-only training.
- AI scientist: all ckpts AUC>=0.97; target cue is the pipeline itself (identity alone 0.81): fix identity/resynth artifacts first, goal AUC<0.6.
- data scientist: C2 col-vs-eott AUC 1.0 = dataset shortcut; keep detect real/edited matched per source.
- AI engineer: score_detect path bug in drivers (cfgN/score_detect missing); fix before P1.
- ML engineer: smoke n=20 before each detect run; detect now stable (SIGFPE gone with fresh_noise bypass).
- researcher: v10a0 3.55 vs 5.9 scorer gap blocks all comparisons: run scorer cross-check on one kernel (P0a).
- scientist: proven: detector valid, edits detectable. Not proven: meet-codec AUC of edits, any gaze gain.

## 30 Dec 13:30 P0a launch review
- mathematician: v10a0 3.55 vs v12b 5.9 gap is ~2.3 deg; need both scorers on same ckpt with CI before any claim.
- architect: no live-path change; eval only.
- AI trainer: seed replicate (v12b) missing v10 gain suggests best-ckpt optimism; add 3 seeds, report mean.
- AI scientist: gaze-only ablations stopped; next lever is detector-in-loop (all edits AUC ~0.98).
- data scientist: sj40/mpii person-disjoint; keep.
- AI engineer: 6/8 slots idled 9.5 h because P0a job was never written; write jobs same wake, not later.
- ML engineer: no smoke needed (code identical, glob+dataset only).
- researcher: v12b unified-eval refutes/confirms scorer bug; refute rule written in state.
- scientist: nothing about AUC proven by this step.
## 30 Dec P0a result review
- mathematician: CIs over 4 mpii people overlap for all 6 ckpts; need >=10 people to resolve 0.3 deg.
- architect: no change; live path untouched.
- AI trainer/tuner: 3.55 was best-ckpt optimism; select on held-out people only.
- AI scientist: gaze-only tweaks plateau ~5.7; target must be detector cue (P1).
- data scientist: add stranger people to mpii eval (4 -> 10+).
- AI engineer: score_detect path bug still open; fix before P1 launch.
- ML engineer: P1 needs a 15-min smoke on W_ADV code.
- researcher: hypothesis "scorers disagree" refuted; "v10 gain is real" refuted.
- scientist: nothing about AUC proven.

## 30 Dec 17:45 P1 smoke launch (acc2)
- mathematician: only 2 W_ADV points (.02/.05); add .1 in ablation to bracket.
- architect: resnet34 D is train-only; no live cost.
- trainer: D_START 0 with INIT from v9b0 may let D win early; watch d_real/d_fake, fall back D_START 300.
- AI scientist: refuted if meet AUC stays >=0.70 after 1h.
- data scientist: cx9 is KUSER2-only; copy to acc3/acc4 before their ablations.
- AI engineer: earlier detect.json-missing came from stale driver; fresh driver now, verify score.json detect_rc.
- ML engineer: smoke 15 min; 1h runs only if d_loss finite.
- researcher: compare to v9b0 meet AUC and ident floor.
- scientist: no claim yet.

## 30 Dec 18:35 P1 smoke (acc2, D_MATCH, 0.25h)
- mathematician: d_real/d_fake .44-.56/.40-.52 balanced; improve: log meet AUC per 500 it.
- architect: no live-path change; keep D train-only.
- trainer: smoke ended at 900 it < ADV_START+RAMP 1000, so no best ckpt; improve: smoke HOURS>=0.4 (~1300 it).
- AI scientist: target meet probe AUC 0.76 -> <=0.60.
- data scientist: acc3/4 lack cx9; copy it so 3 ablations run in parallel.
- AI engineer: score.json error was read from log, cause is the 1e9 selection guard.
- ML engineer: smoke exit 0, code unchanged for 1h run.
- researcher: compare to v9b0 meet AUC and ident control 0.67.
- scientist: nothing about AUC proven yet.

## 30 Dec 20:10 P1 1h ablation scored (acc2)
- mathematician: gaze CIs overlap (cfg0 5.98 vs cfg1 5.77 mpii); improve: need n>=3 seeds before ranking W_ADV.
- architect: no live-path change; improve: detect.py must load r14 model class (<33 ms check unchanged).
- trainer: best.pt selected in ADV ramp; improve: HOURS>=1.5 so selection passes it1000 with margin.
- AI scientist: target (meet AUC .76->.60) not measured; gaze 5.6 vs 3 deg goal.
- data scientist: heldout mpii p11-14 + columbia id%5==0 ok; add shyam-eval split.
- AI engineer: detect IndexError read from logtail: train_flow.py missing from eval-code; fix = fall back to train_resynth.py, republish eval-code dataset.
- ML engineer: training code unchanged vs smoke; only eval path broken, rerun detect CPU/GPU-light on saved ckpt.
- researcher: compare to v9 meet .84 impossible until detect runs; ident floor .67.
- scientist: claim only gaze 5.5-6.0 deg best-ckpt optimistic; no AUC claim.

## 31 Dec 22:10 UTC p1 detect rerun launched (acc2, eyelock-detect v25)
- mathematician: only 2 ckpts x 1 seed; need >=3 seeds for CI on AUC (+2 cfgs).
- architect: unchanged; keep resynth head <=33 ms check when a candidate wins.
- trainer: gaze 5.5-6.0 deg vs 3 floor; continue best ckpt 3 h.
- AI scientist: no meet AUC for P1 yet; this run decides whether D_MATCH helps.
- data scientist: same eval splits; add shyam personal split once uploaded.
- AI engineer: detect IndexError cost ~1.5 h; add eval-code smoke check to drivers.
- ML engineer: acc1/3/4 quota out; only acc2 usable until weekly reset.
- researcher: compare to v9 0.84 meet and identity ~0.5.
- scientist: no promotion claim; live test by Shyam required.

## 30 Dec 22:50 detect v25 crash (9-role)
- mathematician: controls fine (C0 .487, C1 .502, ident .81 raw/.717 meet); no p1a numbers yet.
- architect: CPU randn SIGFPE blocks eval; use numpy noise on CPU path (0 live impact).
- trainer: p1abl1h gaze 5.5-6.0 deg still above 3 deg; need score on ckpt.
- AI scientist: detect p1a meet AUC vs .84 decides D_MATCH.
- data scientist: pools 1281 real / 80 people; mpii only 4 people (CI wide, .57-.74).
- AI engineer: stack shows fresh_noise line 105; the earlier 'fresh tensor' fix did not help; numpy fix applied.
- ML engineer: add try/except around gen per ckpt so one crash doesn't lose controls (TODO).
- researcher: ident floor .81 raw is high; compare p1a vs ident not only vs .5.
- scientist: nothing about p1a detect proven yet.
- 31 Dec v26 detect: ML engineer: SIGFPE persisted on cuda randn; swap to numpy noise, try/except per ckpt still TODO. AI engineer: read the exact traceback line before patching (v25 fix covered only CPU).
- 31 Dec detect OK (p1_detect.md): v10 meet .80-.82 vs flowcx3gn .78; ident .72. ML engineer: candidate list still v10, p1 ckpts unscored; point CANDS at p1abl1h. mathematician: native n=246/5 people CI +-.1, too small. researcher: ident floor .72 meet is the bar; v10 nothing new.
- 31 Dec 03:00 p1detect4 launched (acc2, v28 QUEUED). mathematician: native n=246 still too small, need >=1000. ML engineer: candidate list was stale; add assert that p1 cands appear in log. researcher: bar is ident meet .717, flowcx3gn .784.

## 31 Dec 04:20 P1 detect result
- mathematician: meet CIs overlap flowcx3gn (.784 vs .806/.829); need n>2562 or paired bootstrap to call a difference.
- architect: unchanged pipeline, no cost impact.
- AI trainer: 1h/900 it too short, ADV selection starts it1000>900; run 3h with W_ADV .02, expect meet <.78.
- AI scientist: raw .99 means the cue is not removed; target raw cue (e.g. blend-seam/texture) not just meet.
- data scientist: native-meet n=246 / 5 people too small; add 20 held-out people.
- AI engineer: runner dies on any failing job script; use set +e; exit 0.
- ML engineer: smoke already done; no new code.
- researcher: p1 vs flowcx3gn vs ident floor .717: gap .07-.11 to floor.
- scientist: claim only "no improvement at 1h"; nothing proven about long runs.

## 31 Dec 05:10 p1long3h launch
- mathematician: 3h gives ~10x more selectable its than 1h; still n=1 seed per cfg.
- architect: no change.
- AI trainer: cfg1 halves D_LR to test D dominance; expect meet < .78.
- AI scientist: raw .99 unaddressed; next target raw cue.
- data scientist: add >=20 held-out people for native meet.
- AI engineer: acc2 idle 25 h was a gap; keep queue fed.
- ML engineer: only env/hours changed.
- researcher: bar ident .717.
- scientist: no claim until detect done.

## 31 Dec 08:35 p1long3h (3h, W_ADV .02)
- mathematician: gaze mpii 6.38/6.01, sj40 5.49/5.52 (CI ±0.8) far from 3 deg; need longer/gaze-weighted run.
- architect: unchanged, live path fine.
- AI trainer/tuner: in-kernel detect failed (score_detect/detect.json missing); fix path so scoring is one round.
- AI scientist: meet AUC unknown; decision hinges on detect (refute if >=.80).
- data scientist: add >=20 held-out people for native meet.
- AI engineer: read error_detect from score.json; reran detect externally.
- ML engineer: only a 1-line filter edit in detect.py.
- researcher: bar ident .717, flowcx3gn .784.
- scientist: no claim until detect done.
- 2 Jan 08:10 plan review (personal 8-config grid): NOT runnable - origin/main has no personal fine-tune/build_personal code or grid (latest commit 0d7cd10 is stranger-pipeline fixes). Fix: session agent must push personal code+grid to main; verify by grep build_personal on main. Blocker already emailed; no relaunch.
- 2 Jan 08:25 plan review (personal): code now on main e1c025e (build_personal, USE_SP trainer, shyam_eval). Runnable now: CPU build on acc3 only (launched). NOT yet runnable: the 8-config GPU grid (no driver/grid on main; need make_driver env for USE_SP=1 PITCH_SIGN from report.json). Fix: after build report, derive grid (W_ADV, SP_P x seeds) myself; verify report.json pairs>=200.

## 2 Jan 13:00 personal pipeline + 8-GPU launch review (session agent, code main 00eea8c, job 20270102-1300-personal-ft)
- mathematician: RISK estimator bias on cam frames is -4.7 to -15.9 deg pitch per session (smoke), so raw pseudo-labels would say "reading" even on camera-look. FIX applied: labels = estimator minus per-session cam median, cam frames = exact (0,0). CHECK: report.json estimator_bias_deg per session and shyam.json cam_real_spread_deg <= 3 (smoke 2.7 sted / 5.6 eth); if eth > 5 the relative metric is noise-limited.
- architect: RISK new personal code leaking into default runs / live path. FIX: everything opt-in (USE_SP, SCORE_SHYAM, SP_D_P only with W_ADV>0 + USE_SP); default-path trainer smoke ran 3 its OK; no live/ONNX file touched. CHECK: none beyond the smoke; live app stays unchanged until Shyam's live test.
- AI trainer/tuner: RISK overfitting, only ~3.5k train frames (2309 + 80% of 1354, not 7k) vs 1.5 h at BS 48 (~thousands of its). FIX: LR 1e-4/3e-4 from trained INITs, WARMUP 100, SEL gaze on spva every 500 its, SP_P .5 arms keep stranger data as regulariser. CHECK: per cfg best-it vs last-it spva gaze; if best it <= 1000 of >= 5000 it is overfitting -> next run SP_P .3 / shorter.
- AI scientist: RISK the D never saw Shyam (sp groups outside TRAIN -> D_TR strangers only), so W_ADV could not target his own real-vs-ours cue. FIX applied (e1c025e): personal D pool, SP_D_P .5 of D batches = his real cam-look vs OURS-from-his-screen-frames, stranger D_TR/D_SEL probe unchanged. CHECK: shyam_detector meet AUC <= 0.55 on held-out 1401.
- data scientist: RISK 1 eval split leakage: time-tail val of 1354 had 0 read frames (recording plan order; last 20% = cam/dot/head_dot/down only), and 15 fps neighbours straddle the cut. FIX: val = every 5th 10 s block, 2 s gap dropped. RISK 2 detector shortcut: 2308 has no read frames, so cam-from-2308 vs read-from-1401 = lighting/session detector. FIX: detector cam frames only from sessions with read frames (both builder spev_raw and shyam_eval). UNFIXED: eval = 1 session (1401, dim light) -> next_actions.
- AI engineer: RISK acc1/acc4 lack the raw eyelock-shyam-personal set so SCORE_SHYAM would fail there. FIX: builder exports spev_raw/<sess>.zip (exact 160 read + 160 cam + 60-frame run, sel-tagged) inside eyelock-personal-npz on all 4 accounts; shyam_eval zip fallback fixed (other datasets' labels.jsonl no longer block it). CHECK: every shyam.json has subset = "spev_raw (builder pre-selected)" and the same frame counts.
- ML engineer: RISK one account's quota refusal or missing dataset aborts the grid. FIX: job checks 7 datasets per account before driver gen, pushes each account independently, writes refused accounts to $OUT/quota_out.txt; missing INIT ckpt -> FAIL_init.txt (trainer would silently train from scratch). CHECK: brain merges quota_out.txt into state.quota_out and reads FAIL_init.txt before trusting any cfg.
- researcher: RISK head-pose matching errors in real pairs (nearest cam frame within 6 deg, phase-corr shift <= 6 px, cam frames > 10 deg from session median dropped; smoke: 45 kept / 8 no-head / 2 shift / 5 tdev of 60). FIX: SPP_P auto = .5 if report pairs >= 200, .2 if >= 50, else 0. CHECK: report.json pairs.kept and montage_read/cam.jpg eyeballed for hand/occlusion misses (hand filter must not say "disabled").
- scientist: RISK pitch sign: builder verdict "consistent" rests on 2 sessions (-7.4 / -9.4 deg screen-minus-cam); 2308 (+7.9, dots only) and 1401 (+0.9, dim) disagree, and the live app's reading-look-down inversion is in the live cond mapping, not the labels. FIX: job sets PITCH_SIGN from report.json verdict (inverted -> -1, else 1). CHECK: shyam.json rel_out < rel_in for both judges with CI; no claim/live promotion before Shyam's live test.

## 2 Jan 09:25 personal-ft2 launch (build COMPLETE; 4 kernels QUEUED, 8 cfgs)
- mathematician: check LR 1e-4 vs 3e-4 pairs per kernel; verify rel_out CIs when scores land.
- architect: eye-only paste unchanged, <=33ms path untouched.
- AI trainer: SELFTEST/best-vs-last it check pending; fix: flag overfit if best<=1000 its.
- AI scientist: targets pitch-sign + reading cue; refute if shyam_detector meet >.55.
- data scientist: eval=1 dim session only; ask Shyam for a normal-light reading session.
- AI engineer: 4/4 pushes OK, report.json pairs present; verify kept>=200.
- ML engineer: code identical to gated 1300 job, smoke skipped (env-only rerun).
- researcher: compare vs p1long3h/v9b0 inits + cam_real_spread<=3.
- scientist: nothing proven yet; only queued.
