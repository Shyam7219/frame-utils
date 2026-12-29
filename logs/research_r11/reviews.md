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
