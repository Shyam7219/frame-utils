# Full-res remap detector result (eyelock-detect v10, 5-fold, 6 ep, boot 1000)
| model | raw AUC | meet AUC [CI] | native 2x AUC | sharp_core cue |
|---|---|---|---|---|
| controls: real-vs-real | .487 | .506 [.484,.531] | - | .499 |
| controls: real-vs-identity | .502 | .496 [.473,.519] | - | .492 |
| ident (off-camera unedited) | .810 | .717 [.686,.750] | .631 | .496 |
| flowcx3gn | .991 | .788 [.763,.819] | .786 | .392 |
| flowcx3gn_fr (full-res) | .993 | .792 [.758,.832] | .694 | .398 |

Findings: full-res remap lowers native-2x AUC (.786 -> .694) but NOT meet AUC (.788 -> .792) or raw (.99). Both flow models are WORSE than ident on meet AUC (.79 vs .72). Strong remaining cue: sharp_core_vs_skin (.39, i.e. edited eye core is blurrier than skin; ident 0.50). Colour/noise/seam cues are near .5.
Not proven: the CNN detector's actual cue (only the sharpness cue is identified); n=5 people on native; per-model single seed.
Controls OK (C0/C1 ~0.5), so detector is not biased.
