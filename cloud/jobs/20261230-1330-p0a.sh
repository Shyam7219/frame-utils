set +e
exec </dev/null
D=/tmp/cx12; rm -rf $D; mkdir -p $D; o=/tmp/o12b; mkdir -p $o
kg 4 kernels output KUSER4/eyelock-resynth-v12b -p $o >/dev/null 2>&1
for k in 0 1; do cp $(ls $o/cfg$k/flow_seed*_best.pt | head -1) $D/flow_v12b${k}_best.pt 2>/dev/null; done
ls -l $D > $OUT/cx12_files.txt
echo '{"title":"eyelock-eval-cx12","id":"KUSER2/eyelock-eval-cx12","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 2 datasets create -p $D > $OUT/ds_create.txt 2>&1
for i in $(seq 1 12); do sleep 20; kg 2 datasets status KUSER2/eyelock-eval-cx12 > $OUT/ds_status.txt 2>&1; grep -qi ready $OUT/ds_status.txt && break; done
cat $OUT/ds_status.txt >> $OUT/ds_create.txt
kg 2 kernels push -p proto/kaggle_eval/kernel_acc2 > $OUT/push.txt 2>&1
exit 0
