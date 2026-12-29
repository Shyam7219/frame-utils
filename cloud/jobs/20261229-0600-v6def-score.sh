set +e
exec </dev/null
D=/tmp/cx7; rm -rf $D; mkdir -p $D
for p in "d 1 KUSER1/eyelock-flow-v6d" "e 3 KUSER3/eyelock-flow-v6e" "f 4 KUSER4/eyelock-flow-v6f"; do
 set -- $p; o=/tmp/o7$1; rm -rf $o; mkdir -p $o
 kg $2 kernels output $3 -p $o >/dev/null 2>&1
 for k in 0 1; do cp $o/cfg$k/flow_seed6_best.pt $D/flow_v6$1${k}_best.pt 2>/dev/null; done
done
ls -l $D > $OUT/cx7_files.txt
echo '{"title":"eyelock-eval-cx7","id":"KUSER2/eyelock-eval-cx7","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 2 datasets create -p $D > $OUT/ds_create.txt 2>&1
for i in 1 2 3 4 5 6 7 8; do sleep 20; kg 2 datasets status KUSER2/eyelock-eval-cx7 > $OUT/ds_status.txt 2>&1; grep -qi ready $OUT/ds_status.txt && break; done
cat $OUT/ds_status.txt >> $OUT/ds_create.txt
kg 2 kernels push -p proto/kaggle_eval/kernel_detect > $OUT/push.txt 2>&1
kg 2 kernels push -p proto/kaggle_eval/kernel_acc2 >> $OUT/push.txt 2>&1
exit 0
