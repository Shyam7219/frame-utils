# P1 (D_MATCH, p1abl1h 1h ablation) detector scores, acc2 job 20261231-0415 (kernel eyelock-detect v28)
Controls (earlier run): real-vs-real raw .487, meet .506; identity raw .81 / meet .717 (n=2562, 81 people).
| ckpt | raw AUC [CI] | meet AUC [CI] | native-meet (n=246, 5 ppl) |
| p1a0gn (W_ADV .02) | .985 [.973,.995] | .806 [.777,.837] | .60 [.52,.69] |
| p1a1gn (W_ADV .05) | .989 [.980,.997] | .829 [.801,.858] | .594 [.56,.70] |
| flowcx3gn (prev best) | .992 | .784 [.75,.82] | - |
Verdict: P1 does NOT beat flowcx3gn on meet AUC (a0 .806, a1 .829 vs .784; CIs overlap, a1 worse). Raw still ~.99. Floor = identity pipeline .717.
Not proven: 1h ablation only, best-ckpt (optimistic), no gaze score here. Hypothesis "D_MATCH lowers meet AUC" not supported at 1h.
Infra note: runner aborts all jobs if one job script exits non-zero (set -e on subshell); write jobs errexit-safe (set +e; exit 0).
