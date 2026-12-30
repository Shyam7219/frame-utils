set +e
exec </dev/null
D=/tmp/code_ds; rm -rf $D; mkdir -p $D
kg 2 datasets download KUSER2/eyelock-eval-code -p $D --unzip > $OUT/dl.txt 2>&1
cp bench/unified/adapters.py $D/adapters.py; cp proto/r14_resynth/train_resynth.py $D/train_resynth.py
ls -l $D > $OUT/code_files.txt
echo '{"title":"eyelock-eval-code","id":"KUSER2/eyelock-eval-code","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 2 datasets version -p $D -m "adapters: arch=resynth support + train_resynth.py" > $OUT/ds_version.txt 2>&1
for i in $(seq 1 12); do sleep 20; kg 2 datasets status KUSER2/eyelock-eval-code > $OUT/ds_status.txt 2>&1; grep -qi ready $OUT/ds_status.txt && break; done
cat $OUT/ds_status.txt >> $OUT/ds_version.txt
kg 2 kernels push -p proto/kaggle_eval/kernel_acc2 > $OUT/push.txt 2>&1
exit 0
