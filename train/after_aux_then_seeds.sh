#!/bin/zsh
# When acc3 warp / acc4 gaze finish, reuse those free GPUs for the remaining redraw seeds (0 on acc3, 1 on acc4). acc1/acc2 stay queued as they are.
cd "${0:a:h}/.."; t() { grep -E "^KAGGLE_${1}_KEY=" .env | cut -d= -f2-; }; u() { cat .kaggle_user$1; }
p3=0; p4=0; start=$(date +%s)
while [[ $p3 -eq 0 || $p4 -eq 0 ]]; do
  s3=$(KAGGLE_API_TOKEN="$(t 3)" .venv/bin/kaggle kernels status "$(u 3)/eyelock-warp-train" 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR' | head -1)
  s4=$(KAGGLE_API_TOKEN="$(t 4)" .venv/bin/kaggle kernels status "$(u 4)/eyelock-gaze-train" 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR' | head -1)
  if [[ $p3 -eq 0 && $s3 == COMPLETE ]]; then sleep 120; KAGGLE_API_TOKEN="$(t 3)" .venv/bin/kaggle kernels push -p train/kaggle_twoeye_run1_acc3 --accelerator NvidiaTeslaT4 >> logs/seeds_b.log 2>&1; p3=1; echo "$(date +%H:%M) acc3 free -> pushed seed0" >> logs/seeds_b.log; fi
  if [[ $p4 -eq 0 && $s4 == COMPLETE ]]; then sleep 120; KAGGLE_API_TOKEN="$(t 4)" .venv/bin/kaggle kernels push -p train/kaggle_twoeye_run2_acc4 --accelerator NvidiaTeslaT4 >> logs/seeds_b.log 2>&1; p4=1; echo "$(date +%H:%M) acc4 free -> pushed seed1" >> logs/seeds_b.log; fi
  [[ $(( $(date +%s) - start )) -gt 43200 ]] && { echo "$(date +%H:%M) timeout" >> logs/seeds_b.log; break; }
  sleep 240
done
