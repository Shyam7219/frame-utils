# detect v8 (full detector, 5 folds, 1000 boot)
C0 real/real raw .487 meet .506 (null OK). ident (pipeline w/o edit) raw .81 meet .72.
flowcxgn raw .992 meet .799; flowcx3gn raw .994 meet .794 (mpii .905, shyam .998).
Role notes: math: CIs from 1000 boot, null CI covers .5; DS: per-person folds, 80 people; scientist: goal AUC->.5 not met, gap to ident (.81) suggests the pipeline itself is detectable, not just the edit.
