#!/bin/zsh
# per person: download webcam videos + Tobii log -> build patches -> verify + write -> delete raw (disk is tight)
cd "$(dirname $0)/.."; Z=https://webgazer.cs.brown.edu/data/WebGazerETRA2018Dataset_Release20180420.zip
S=data_raw/eott_src/WebGazerETRA2018Dataset_Release20180420
for i in $(seq -w 1 64); do p=P_$i
  [[ -f data_raw/eott/eott_$p.npz ]] && continue
  grep -q "\"pid\": \"$p\"" data_raw/eott/report.jsonl 2>/dev/null && continue
  echo "$(date +%H:%M) $p download"
  .venv/bin/python train/rzip_get.py $Z "/$p/.*(\.webm|\.json|$p\.txt)$" data_raw/eott_src > /dev/null 2>&1 || { echo "$p download failed"; continue; }
  [[ -d $S/$p ]] || { echo "$p not in zip"; continue; }
  STEP=6 .venv/bin/python train/build_eott.py $p --all-pages 2>&1 | grep -E "^P_|no start"
  .venv/bin/python train/check_eott.py $p --write | grep -E "KEEP|DROP"
  rm -rf $S/$p data_raw/eott/raw_$p.npz
  df -h ~ | tail -1 | awk '{print "  disk free", $4}'
done
echo "$(date +%H:%M) EOTT PIPELINE DONE"
