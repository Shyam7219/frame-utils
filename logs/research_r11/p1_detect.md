# Detect kernel (acc2, job 20261231-0230) - first complete run after SIGFPE fix (numpy noise)
Controls OK: real-vs-real raw .487 [.467,.507], meet .506; identity pipeline raw .502, meet .496 (n=1218, 80 people); col-vs-eott 1.0 (source shortcut, expected).
Ident (edit-path, no gaze change): raw .81, meet .717. flowcx3gn raw .992, meet .784 [.75,.82].
v10a0..c1 meet AUC .80-.82 (CI ~.78-.85), raw .97-.99; native-res meet .53-.62 (n=246, 5 people, CI wide).
Temporal: flicker ratio 1.00-1.02, blink counts match, ear_ratio 1.06-1.15 (eye width drift), jitter ~ input.
NOT proven: the kernel scored the OLD candidate list (v10, flowcx3gn). P1 ckpts (p1a0/p1a1, D_MATCH) were NOT scored: candidate list in kernel_detect not pointed at p1abl1h outputs.
Takeaway: no v10 variant beats flowcx3gn (.784); edit path itself (ident) leaves .72 meet AUC, so paste/pipeline is the floor to beat.
