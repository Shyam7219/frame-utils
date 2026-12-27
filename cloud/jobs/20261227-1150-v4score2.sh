set +e
D=/tmp/cx4; mkdir -p $D
for p in "a 1 KUSER1/eyelock-flow-v4a" "b 3 KUSER3/eyelock-flow-v4b" "c 4 KUSER4/eyelock-flow-v4c"; do
 set -- $p; o=/tmp/o/$3; mkdir -p $o
 kg $2 kernels output $3 -p $o >/dev/null 2>&1 || true
 for k in 0 1; do [ -f $o/cfg$k/flow_seed3_best.pt ] && cp $o/cfg$k/flow_seed3_best.pt $D/flow_v4$1${k}_best.pt; cp $o/cfg$k/flow_seed3_log.json $OUT/v4$1${k}_log.json 2>/dev/null; done
done
ls -l $D > $OUT/cx4_files.txt
echo '{"title":"eyelock-eval-cx4","id":"KUSER2/eyelock-eval-cx4","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 2 datasets create -p $D --dir-mode skip > $OUT/ds_create.txt 2>&1 || kg 2 datasets version -p $D -m v4 --dir-mode skip >> $OUT/ds_create.txt 2>&1
sleep 60
kg 2 kernels push -p proto/kaggle_eval/kernel_detect >> $OUT/ds_create.txt 2>&1
kg 2 kernels push -p proto/kaggle_eval/kernel_acc2 >> $OUT/ds_create.txt 2>&1
kg 2 kernels status KUSER2/eyelock-detect >> $OUT/ds_create.txt 2>&1
kg 2 kernels status KUSER2/eyelock-unified-eval >> $OUT/ds_create.txt 2>&1
true
