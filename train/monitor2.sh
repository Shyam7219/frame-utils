#!/bin/zsh
# exit when a training run errors, or shows its first validation line ("it 500"), or after 3 h
cd "${0:a:h}/.."; start=$(date +%s)
while true; do
  for n in 1 4; do
    T=$(grep -E "^KAGGLE_${n}_KEY=" .env | cut -d= -f2-); U=$(cat /tmp/claude-501/kuser$([ $n = 1 ] && echo "" || echo $n))
    s=$(KAGGLE_API_TOKEN="$T" .venv/bin/kaggle kernels status "$U/eyelock-twoeye-train" 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR|CANCEL[A-Z_]*' | head -1)
    lg=$(KAGGLE_API_TOKEN="$T" .venv/bin/kaggle kernels logs "$U/eyelock-twoeye-train" 2>&1 | grep -vi warn | grep -E "^it |p[0-9][0-9] [0-9]|Traceback|Error|done" | tail -2 | tr '\n' ' ')
    echo "$(date +%H:%M) acc$n $s | ${lg:0:200}"
    [[ "$s" == ERROR || "$s" == CANCEL* ]] && { echo "STOP: account $n $s"; exit 0; }
    echo "$lg" | grep -q "^it \|it [0-9]" && { echo "FIRST VALIDATION on account $n"; exit 0; }
  done
  [[ $(( $(date +%s) - start )) -gt 10800 ]] && { echo "monitor timeout"; exit 0; }
  sleep 150
done
