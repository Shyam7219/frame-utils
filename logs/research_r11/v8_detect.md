# v8 detector scores (acc2 eyelock-detect, 29 Dec; 5-fold, boot 1000, 81 people)
Controls: real-vs-real 0.487 [0.467,0.507] meet 0.506; real-vs-identity-pipeline 0.502 meet 0.496 -> detector sound, floor ok.
| ckpt | raw AUC | meet AUC | native(5p) raw | native meet |
|---|---|---|---|---|
| flowcx3 (prev) | 0.991 | 0.781 | - | - |
| ident | 0.81 | 0.717 | - | - |
| v8a0 | 0.992 | 0.842 | 0.954 | 0.605 |
| v8a1 | 0.996 | 0.887 | 0.852 | 0.673 |
| v8b0 | 0.994 | 0.840 | 0.788 | 0.569 |
| v8b1 | 0.993 | 0.881 | 0.865 | 0.687 |
| v8c0 | 0.996 | 0.853 | 0.945 | 0.635 |
| v8c1 | 0.992 | 0.883 | 0.865 | 0.634 |
Verdict: no v8 ckpt beats flowcx3 on detectability (meet 0.84-0.89 vs 0.78); all raw ~0.99 (trivially detected). Best of v8 = v8b0 (best-ckpt, optimistic). Goal AUC 0.5 NOT met; gaze/temporal fine (aim 4-7 deg, flicker ~1.04). Not proven: robustness to a different detector.
