#!/bin/zsh
# Unattended finish line: wait for the 4 Kaggle runs -> download -> model soup -> ONNX -> score vs Locked Gaze -> report
cd "${0:a:h}/.."; R=$PWD; [[ -f logs/.after_training_done ]] && exit 0; OUT=train/outputs; mkdir -p $OUT models_ours; start=$(date +%s)
log() { echo "$(date +%H:%M) $*" | tee -a logs/after_training.log; }
user() { cat .kaggle_user$1; }
tok() { grep -E "^KAGGLE_${1}_KEY=" .env | cut -d= -f2-; }
while true; do
  done_n=0; q_n=0; line=""
  for n in 1 2 3 4; do
    s=$(KAGGLE_API_TOKEN="$(tok $n)" .venv/bin/kaggle kernels status "$(user $n)/eyelock-twoeye-train" 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR|CANCEL[A-Z_]*' | head -1)
    v=$(KAGGLE_API_TOKEN="$(tok $n)" .venv/bin/kaggle kernels logs "$(user $n)/eyelock-twoeye-train" 2>&1 | grep -E "^it " | tail -1 | cut -c1-90)
    if [[ "$s" == ERROR || "$s" == CANCEL* ]]; then           # auto-retry a failed run, max 2 times
      r=$(cat logs/.retry_twoeye_$n 2>/dev/null || echo 0)
      if [[ $r -lt 2 ]]; then
        echo $((r+1)) > logs/.retry_twoeye_$n
        KAGGLE_API_TOKEN="$(tok $n)" .venv/bin/kaggle kernels push -p train/kaggle_twoeye_run$n --accelerator NvidiaTeslaT4 >/dev/null 2>&1
        log "acc$n failed -> resubmitted (retry $((r+1))/2)"; s="RETRY"
      fi
    fi
    line="$line | acc$n $s ${v:+[$v]}"; [[ "$s" == COMPLETE || "$s" == ERROR || "$s" == CANCEL* ]] && done_n=$((done_n+1)); [[ "$s" == QUEUED ]] && q_n=$((q_n+1))
  done
  log "$line"
  [[ $done_n -eq 4 ]] && break
  [[ $done_n -ge 2 && $((done_n + q_n)) -eq 4 ]] && { log "proceeding with the finished runs (others still queued)"; break; }
  [[ $(( $(date +%s) - start )) -gt 86400 ]] && { log "timeout waiting for runs"; break; }
  sleep 300
done
for n in 1 2 3 4; do mkdir -p $OUT/acc$n; KAGGLE_API_TOKEN="$(tok $n)" .venv/bin/kaggle kernels output "$(user $n)/eyelock-twoeye-train" -p $OUT/acc$n >/dev/null 2>&1; log "acc$n outputs: $(ls $OUT/acc$n | tr '\n' ' ')"; done
.venv/bin/python - <<'EOF' 2>&1 | tee -a logs/after_training.log
import torch, glob, json, os
cks = sorted(glob.glob("train/outputs/acc*/*_best.pt")); print("best checkpoints:", cks)
if not cks: raise SystemExit("no checkpoints")
scores = []
for c in cks:
    lg = glob.glob(os.path.join(os.path.dirname(c), "*_log.json")); v = json.load(open(lg[0]))[-1]["val"] if lg else {}
    scores.append((v.get("l1_redirect", 9) + v.get("lpips_redirect", 9), c)); print(c, "val", v)
best = min(scores)[1]; print("best single:", best)
sds = [torch.load(c, map_location="cpu", weights_only=False) for c in cks]
soup = {"encoder": {}, "decoder": {}, "bottleneck": [1, 4]}
for part in ("encoder", "decoder"):
    for k in sds[0][part]:
        t = [s[part][k].float() for s in sds]
        soup[part][k] = (sum(t) / len(t)).to(sds[0][part][k].dtype) if sds[0][part][k].is_floating_point() else sds[0][part][k]
torch.save(soup, "models_ours/twoeye_soup.pt"); torch.save(torch.load(best, weights_only=False), "models_ours/twoeye_best.pt"); print("saved soup + best")
EOF
for m in soup best; do .venv/bin/python train/export_onnx.py models_ours/twoeye_$m.pt models_ours/twoeye_$m.onnx 2>&1 | grep -E "exported|Error" | tee -a logs/after_training.log; done
for m in soup best; do log "LAB TEST ($m) vs Locked Gaze:"; PER_SUBJECT=60 .venv/bin/python bench/ours_bench.py models_ours/twoeye_$m.onnx 2>&1 | grep -vE "Warning|warn|coremltools|n_bits" | tail -14 | tee -a logs/after_training.log; cp bench/ours_results.json bench/ours_results_$m.json; done
cat > logs/score_ours.py <<'EOF'
import sys, os, json, glob; R = sys.argv[1]; sys.path.insert(0, R); sys.path.insert(0, f"{R}/versions")
import boost, eyelock_ours as O, ev1
m = ev1.Models(); LG = json.load(open(f"{R}/bench/phaseb_results.json")); out = {}
for rec in ("rec1", "rec3", "recwin"):
    boost.FILES = sorted(glob.glob(f"{R}/testset/{rec}/*.jpg")); boost.TS = json.load(open(f"{R}/testset/{rec}/timestamps.json"))
    r = boost.evaluate(O, {}, m, m); lg = LG[rec]["lg_v1"]; out[rec] = r
    print(f"[{rec}] OURS vs LG v1: score={boost.score(r, lg):.3f} (1.0=equal, lower=better) worse-on={boost.passes(r, lg)}  {boost.fmt(r)}", flush=True)
json.dump(out, open(f"{R}/bench/ours_scorecard.json", "w"), indent=1)
EOF
BEST=$(.venv/bin/python -c "import json;a=json.load(open('bench/ours_results_soup.json'))['ours'];b=json.load(open('bench/ours_results_best.json'))['ours'];print('soup' if a['eye_contact_err']+a['redirect_err']<=b['eye_contact_err']+b['redirect_err'] else 'best')")
log "SCORECARD on your recordings with the $BEST model:"
cp models_ours/twoeye_$BEST.onnx models_ours/twoeye.onnx
EYELOCK_OURS_MODEL=$R/models_ours/twoeye.onnx .venv/bin/python logs/score_ours.py $R 2>&1 | grep -E "^\[rec" | tee -a logs/after_training.log
log "ALL DONE"; touch logs/.after_training_done
