# v10 scored (30 Dec) - unified-eval (acc2, after adapters arch=resynth fix)
Gaze abs deg mean (sted, mpii n=400 / sj40 n=152 frames). Best-ckpt picks, optimistic. No person-level CI computed here.
- v10a0gn 3.55 / 3.63 | v10a1gn 3.63 / 3.85 | v10b0gn 3.60 / 3.75 | v10b1gn 3.71 / 4.08 | v10c0gn 3.83 / 3.63 | v10c1gn 3.71 / 3.82
- v9 best was 4.86 / 4.95; flow3gn 5.61 / 6.47. v10 is ~1.2-1.4 deg better; floor is ~3.
Detector: v10 rows FAILED (detect kernel ran with old adapters: FlowNet state_dict unexpected syn.* keys). Not scored. Controls fine: C0 real-vs-real 0.487, identity pipeline 0.502 [.478,.526] (n=1218), ident 0.81, flowcx3gn 0.993.
Not proven: any undetectability for v10. Re-run detect with fixed eval-code (job 20261230-0555-v10detect).
- 30 Dec 06:45 detect rerun #3 crashed: SIGFPE in torch.randn (train_resynth.py:117, CPU) after ident+flowcx3gn rows; no v10 AUC yet. Fix: numpy RNG on CPU, rerun #4.
