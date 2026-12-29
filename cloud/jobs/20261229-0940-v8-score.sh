set +e
exec </dev/null
D=/tmp/cx8; rm -rf $D; mkdir -p $D
for p in "a 1 KUSER1/eyelock-flow-v8a" "b 3 KUSER3/eyelock-flow-v8b" "c 4 KUSER4/eyelock-flow-v8c"; do
 set -- $p; o=/tmp/o8$1; rm -rf $o; mkdir -p $o
 kg $2 kernels output $3 -p $o >/dev/null 2>&1
 for k in 0 1; do mkdir -p $OUT/v8$1/cfg$k; tail -c 20000 $o/cfg$k/*.log >> $OUT/v8$1/cfg$k/log_tail.txt 2>/dev/null; cp $o/cfg$k/*.json $OUT/v8$1/cfg$k/ 2>/dev/null; cp $(ls $o/cfg$k/flow_seed*_best.pt | head -1) $D/flow_v8$1${k}_best.pt 2>/dev/null; done
done
ls -l $D > $OUT/cx8_files.txt
echo '{"title":"eyelock-eval-cx8","id":"KUSER2/eyelock-eval-cx8","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 2 datasets create -p $D > $OUT/ds_create.txt 2>&1
for i in 1 2 3 4 5 6 7 8; do sleep 20; kg 2 datasets status KUSER2/eyelock-eval-cx8 > $OUT/ds_status.txt 2>&1; grep -qi ready $OUT/ds_status.txt && break; done
cat $OUT/ds_status.txt >> $OUT/ds_create.txt
kg 2 kernels push -p proto/kaggle_eval/kernel_detect > $OUT/push.txt 2>&1
kg 2 kernels push -p proto/kaggle_eval/kernel_acc2 >> $OUT/push.txt 2>&1
exit 0
