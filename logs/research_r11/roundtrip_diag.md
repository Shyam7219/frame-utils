# Roundtrip diagnostic (27 Dec), from existing C1 control (no new run)
C1 = real vs identity adapter through the full pipeline (frame -> 256x64 patch -> paste_back -> patch), i.e. exactly "roundtrip0".
Source: cloud/results/20261227-0835-detectout2/detect.json
- all (80 people, n=1218): AUC 0.502 [0.478, 0.526]; meet AUC 0.496 [0.473, 0.519]
- per source: col .481, eott .502, mpii .632 (4 people, CI .55-.78), shyam .626 (1 person, no CI)
- cues: colour dL .491, dab .498, sharp_core_vs_skin .492; occlusion all ~.50
Reading: double resampling alone is NOT detectable overall (~.50). Only the sharpest sources (mpii/shyam) drift to ~.63, small n.
So the blur cue (sharp_core_vs_skin .39-.45) comes from INSIDE the flow/gain/residual output, not from resampling. Full-res remap (item 2) is lower priority; would at most help mpii/shyam by ~.1.
Not proven: effect of remap on flow models (not tested). Eye size in px per source not measured.
