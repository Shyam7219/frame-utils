#!/bin/zsh
# SaccadeJS end-to-end: training people -> held-out people -> labels + gates -> private Kaggle dataset on all 4 accounts -> round 6.
# Every step resumes (done people are skipped). Log: logs/sj_chain.log
cd "$(dirname "$0")/.." || exit 1
LOG=logs/sj_chain.log; log() { echo "$(date '+%m-%d %H:%M') $*" >> $LOG; }
PY=.venv/bin/python
log "chain start"
until $PY train/saccadejs_pipeline.py --dl 16 --workers ${SJ_WORKERS:-7} >> logs/saccadejs.log 2>&1; do log "pipeline exited non-zero, retry in 60s"; sleep 60; done
log "training people done: $(ls data_raw/saccadejs/raw | wc -l) raw files"
until $PY train/saccadejs_pipeline.py --heldout --dl 16 --workers ${SJ_WORKERS:-7} >> logs/saccadejs.log 2>&1; do log "heldout exited non-zero, retry in 60s"; sleep 60; done
log "held-out people done: $(ls data_raw/saccadejs/raw | wc -l) raw files"
$PY train/finalize_saccadejs.py >> $LOG 2>&1 || { log "FINALIZE FAILED"; exit 1; }
for n in 1 2 3 4; do
  d=data_raw/kaggle_sj_$n; rm -rf $d; mkdir -p $d
  for f in data_raw/saccadejs/sj/sj_*.npz; do ln -f $f $d/; done
  printf '{"title": "eyelock-saccadejs", "id": "%s/eyelock-saccadejs", "licenses": [{"name": "other"}]}' "$(cat .kaggle_user$n)" > $d/dataset-metadata.json
  out=$(KAGGLE_API_TOKEN=$(grep "^KAGGLE_${n}_KEY=" .env | cut -d= -f2-) .venv/bin/kaggle datasets create -p $d 2>&1 | tail -1)
  log "acc$n upload: $out"
done
# Kaggle needs a few minutes to process a new 2+ GB dataset before kernels can attach it
for n in 1 2 3 4; do
  for k in {1..60}; do
    st=$(KAGGLE_API_TOKEN=$(grep "^KAGGLE_${n}_KEY=" .env | cut -d= -f2-) .venv/bin/kaggle datasets status "$(cat .kaggle_user$n)/eyelock-saccadejs" 2>&1 | tail -1)
    [[ "$st" == *ready* ]] && break; sleep 30
  done
  log "acc$n dataset status: $st"
done
pgrep -f "orchestrator.py --v6" >/dev/null || { nohup caffeinate -i $PY train/orchestrator.py --v6 >> logs/orch_v6_stdout.log 2>&1 & log "round 6 orchestrator started"; }
log "chain done"
