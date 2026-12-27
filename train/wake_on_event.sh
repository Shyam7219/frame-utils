#!/bin/zsh
# Exit (= wake Claude) as soon as anything changes: a training run finishes/fails/downloads, a report is written,
# a tuner finishes or dies, or any Kaggle job changes status. Checks every 60 s; MAX_MIN is only a fallback.
cd "$HOME/Projects/job-search-toolkit/eyelock" || exit 1
set -a; . ./.env; set +a
MAX_MIN=${MAX_MIN:-90}
ev() { cat logs/orch_v2.log logs/orch_v3.log logs/orch_v4.log logs/orch_v5.log logs/orch_v6.log 2>/dev/null | grep -cE "COMPLETE, checkpoints|REPORT|failed|incomplete|-> retry|lab eye|error \(will retry"; }
kst() { for a in 1 2 3 4; do u=$(cat .kaggle_user$a); eval t=\$KAGGLE_${a}_KEY
          for k in eyelock-r4-train-m eyelock-r5-train eyelock-r5-train-m; do KAGGLE_API_TOKEN=$t .venv/bin/kaggle kernels status $u/$k 2>/dev/null | grep -oE 'KernelWorkerStatus\.[A-Z_]+' | sed "s/KernelWorkerStatus/a$a-${k:8:4}/" || echo "?"; done; done | tr '\n' ' '; }
tuners() { pgrep -f tune_ours | wc -l | tr -d ' '; }
e0=$(ev); k0=$(kst); t0=$(tuners); why="fallback ${MAX_MIN} min"
for i in $(seq 1 $MAX_MIN); do
  sleep 60
  [ "$(ev)" != "$e0" ] && { why="orchestrator event"; break; }
  [ "$(tuners)" != "$t0" ] && { why="tuner finished or stopped"; break; }
  if (( i % 5 == 0 )); then k=$(kst); [[ "$k" != *"?"* && "$k0" != *"?"* && "$k" != "$k0" ]] && { why="kaggle status: $k0-> $k"; break; }; [[ "$k0" == *"?"* ]] && k0=$k; fi
done
echo "WAKE: $why at $(date '+%H:%M')"; echo "kaggle acc1-4: $(kst)"
grep -hE "ACCEPT|TUNE DONE|FINAL|Traceback|Error" logs/tune_mf2_*.log | tail -6 | cut -c1-200
grep -E "COMPLETE, checkpoints|REPORT|failed|incomplete|lab eye|error" logs/orch_v5.log logs/orch_v6.log 2>/dev/null | tail -4 | cut -c1-200
