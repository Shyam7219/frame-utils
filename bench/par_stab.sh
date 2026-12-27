#!/bin/zsh
# run stability_eval for several versions in PARALLEL (one process each, 2 threads each), then merge into one table.
# usage: SNAPKW='{...}' zsh bench/par_stab.sh rec_dir ver1 ver2 ...
D=$1; shift; cd "$(dirname $0)/.."
export OMP_NUM_THREADS=2 ORT_NUM_THREADS=2
# make sure the shared input cache exists first (one process), then fan out
[[ -f $D/cache_input_stats.npz ]] || VERS=input TAG=_input .venv/bin/python bench/stability_eval.py $D > $D/par_input.log 2>&1
for v in "$@"; do VERS=$v TAG=_$v .venv/bin/python bench/stability_eval.py $D > $D/par_$v.log 2>&1 & done; wait
.venv/bin/python - "$D" "$@" <<'PY'
import json, sys
D, vers = sys.argv[1], sys.argv[2:]; r = {}
for v in vers: r.update(json.load(open(f"{D}/stability_{v}.json")))
json.dump(r, open(f"{D}/stability_par.json", "w"), indent=1)
segs = [s for s in next(iter(r.values())) if s != "ms"]
for m in ["sharp_pct", "gaze_move_pct", "contact_deg", "flicker_pct", "jitter_px", "jumps"]:
    print(m); print("  %-9s" % "ver" + "".join("%10s" % s[:9] for s in segs))
    for v, d in r.items(): print("  %-9s" % v[:9] + "".join(("%10.1f" % d[s][m]) if m in d.get(s, {}) else "%10s" % "-" for s in segs))
for v, d in r.items(): print(v, "ms %.0f" % d["ms"])
PY
