#!/bin/zsh
# poll Kaggle kernels; exit on any training ERROR/COMPLETE, or once both trainings have run 25 min
cd "${0:a:h}/.."; start=$(date +%s); typeset -A since
while true; do
  line=""
  for n in 1 4; do
    T=$(grep -E "^KAGGLE_${n}_KEY=" .env | cut -d= -f2-); U=$(cat /tmp/claude-501/kuser$([ $n = 1 ] && echo "" || echo $n))
    s=$(KAGGLE_API_TOKEN="$T" .venv/bin/kaggle kernels status "$U/eyelock-twoeye-train" 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR|CANCEL[A-Z_]*' | head -1)
    line="$line acc$n=$s"
    [[ "$s" == RUNNING && -z "${since[$n]}" ]] && since[$n]=$(date +%s)
    if [[ "$s" == ERROR || "$s" == COMPLETE || "$s" == CANCEL* ]]; then echo "$(date +%H:%M) $line -> STOP: account $n $s"; exit 0; fi
  done
  echo "$(date +%H:%M) $line"
  now=$(date +%s); ok=0; for n in 1 4; do [[ -n "${since[$n]}" && $((now - since[$n])) -gt 1500 ]] && ok=$((ok+1)); done
  [[ $ok -eq 2 ]] && { echo "both trainings running >25 min (data prep passed)"; exit 0; }
  [[ $((now - start)) -gt 9000 ]] && { echo "monitor timeout"; exit 0; }
  sleep 180
done
