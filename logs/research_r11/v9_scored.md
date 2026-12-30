# v9 scored (30 Dec) - unified-eval3 (acc3) + detect (acc2)
Gaze abs deg mean [95% CI over frames]; sj89 not in output. Best-ckpt picks, optimistic.
- flow3gn | mpii 5.61 [5.32, 5.9] | sj40 6.47 [5.86, 7.06] | sj89 -
- flowcx3gn | mpii 6.25 [5.91, 6.59] | sj40 6.06 [5.51, 6.61] | sj89 -
- v9a0gn | mpii 5.38 [5.1, 5.67] | sj40 5.5 [5.02, 5.97] | sj89 -
- v9a1gn | mpii 5.14 [4.86, 5.41] | sj40 5.14 [4.67, 5.63] | sj89 -
- v9b0gn | mpii 4.97 [4.71, 5.25] | sj40 4.95 [4.5, 5.44] | sj89 -
- v9b1gn | mpii 5.3 [4.99, 5.58] | sj40 5.09 [4.64, 5.55] | sj89 -
- v9c0gn | mpii 4.86 [4.61, 5.12] | sj40 5.13 [4.66, 5.61] | sj89 -
- v9c1gn | mpii 5.32 [5.04, 5.6] | sj40 5.33 [4.88, 5.79] | sj89 -

Detector (raw AUC / meet-codec AUC): C0 real-vs-real 0.487/0.506, identity 0.81/0.717, flowcx3gn 0.991/0.783,
v9a0 .991/.842, v9a1 .994/.916, v9b0 .992/.908, v9b1 .993/.902, v9c0 .993/.899, v9c1 .996/.956.
Reading: v9 improves gaze (best mpii 4.86 c0, sj40 4.95 b0, from 5.6/6.5) but is NOT near 3 deg, and detector AUC is worse than flowcx3gn on meet (0.84-0.96 vs 0.78). Raw AUC ~0.99 for all. Not proven: any undetectability; v9 trades detectability for gaze.
