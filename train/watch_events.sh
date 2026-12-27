#!/bin/zsh
# Wakes Claude on any Kaggle job state change (start / finish / fail), or after 60 min as a heartbeat.
cd "${0:a:h}/.."; SNAP=logs/.job_snapshot; start=$(date +%s)
t() { grep -E "^KAGGLE_${1}_KEY=" .env | cut -d= -f2-; }
JOBS=("1 eyelock-multiface-train" "2 eyelock-multiface-train" "3 eyelock-multiface-train" "3 eyelock-warp-train" "4 eyelock-multiface-train")
snap() { for spec in $JOBS; do n=${spec%% *}; k=${spec#* }; s=$(KAGGLE_API_TOKEN="$(t $n)" .venv/bin/kaggle kernels status "$(cat .kaggle_user$n)/$k" 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR|CANCEL[A-Z_]*' | head -1); echo "acc$n:$k=${s:-UNKNOWN}"; done; }
[[ -f $SNAP ]] || snap > $SNAP
while true; do
  sleep 240; now=$(snap)
  if [[ "$now" != "$(cat $SNAP)" ]] && ! echo "$now" | grep -q "=UNKNOWN"; then
    echo "$(date +%H:%M) CHANGE:"; diff <(cat $SNAP) <(echo "$now") | grep "^>" ; echo "$now" > $SNAP; echo "--- all:"; echo "$now"; exit 0
  fi
  if (( $(date +%s) - start > 600 )); then echo "$(date +%H:%M) HEARTBEAT (no change):"; echo "$now"; exit 0; fi
done
