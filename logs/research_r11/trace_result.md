# Pipeline trace (30 Dec, acc3)
n=122 (61 real/61 edited), 5 people, 5-fold, bootstrap CI over people.
| variant | raw AUC | meet AUC [CI] |
|---|---|---|
| C0 real-vs-real | .528 | .594 [.45,.79] |
| C1 current | .624 [.57,.74] | .574 [.48,.73] |
| linear feather rint | .586 | .577 |
| linear hard rint | .553 | .590 |
| cubic feather rint | .533 | .572 |
| lanczos feather rint | .543 | .574 |
| trunc bias only | .506 | .580 |
Reading: all meet AUCs inside the C0 control CI; the earlier ident 0.72 was not reproduced. Raw: current .62 vs fixes .53-.59, a hint (CIs overlap) that rint/cubic helps raw. NOT proven: any cue from paste-back; sample too small (CI width ~0.3).
