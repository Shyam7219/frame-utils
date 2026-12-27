#!/bin/zsh
# wait for the warp (acc3) + gaze (acc4) trainings, download their models into train/outputs/
cd "${0:a:h}/.."; [[ -f logs/.after_aux_done ]] && exit 0; mkdir -p train/outputs/warp train/outputs/gaze; start=$(date +%s)
u() { cat .kaggle_user$1; }; t() { grep -E "^KAGGLE_${1}_KEY=" .env | cut -d= -f2-; }
while true; do
  s1=$(KAGGLE_API_TOKEN="$(t 3)" .venv/bin/kaggle kernels status "$(u 3)/eyelock-warp-train" 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR' | head -1)
  s2=$(KAGGLE_API_TOKEN="$(t 4)" .venv/bin/kaggle kernels status "$(u 4)/eyelock-gaze-train" 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR' | head -1)
  l1=$(KAGGLE_API_TOKEN="$(t 3)" .venv/bin/kaggle kernels logs "$(u 3)/eyelock-warp-train" 2>&1 | grep -E "^it " | tail -1); l2=$(KAGGLE_API_TOKEN="$(t 4)" .venv/bin/kaggle kernels logs "$(u 4)/eyelock-gaze-train" 2>&1 | grep -E "^it " | tail -1)
  for spec in "3 warp kaggle_warp $s1" "4 gaze kaggle_gaze $s2"; do
    parts=(${=spec}); n=${parts[1]}; nm=${parts[2]}; dir=${parts[3]}; st=${parts[4]}
    if [[ "$st" == ERROR ]]; then r=$(cat logs/.retry_$nm 2>/dev/null || echo 0)
      if [[ $r -lt 2 ]]; then echo $((r+1)) > logs/.retry_$nm
        KAGGLE_API_TOKEN="$(t $n)" .venv/bin/kaggle kernels push -p train/$dir --accelerator NvidiaTeslaT4 >/dev/null 2>&1
        echo "$(date +%H:%M) $nm failed -> resubmitted (retry $((r+1))/2)" >> logs/after_aux.log
        [[ $nm == warp ]] && s1=RETRY || s2=RETRY
      fi
    fi
  done
  echo "$(date +%H:%M) warp=$s1 [$l1] | gaze=$s2 [$l2]" >> logs/after_aux.log
  [[ ( $s1 == COMPLETE || $s1 == ERROR ) && ( $s2 == COMPLETE || $s2 == ERROR ) ]] && break
  [[ $(( $(date +%s) - start )) -gt 86400 ]] && break; sleep 300
done
KAGGLE_API_TOKEN="$(t 3)" .venv/bin/kaggle kernels output "$(u 3)/eyelock-warp-train" -p train/outputs/warp >/dev/null 2>&1
KAGGLE_API_TOKEN="$(t 4)" .venv/bin/kaggle kernels output "$(u 4)/eyelock-gaze-train" -p train/outputs/gaze >/dev/null 2>&1
echo "$(date +%H:%M) downloaded: warp=[$(ls train/outputs/warp | tr '\n' ' ')] gaze=[$(ls train/outputs/gaze | tr '\n' ' ')]" >> logs/after_aux.log
touch logs/.after_aux_done
