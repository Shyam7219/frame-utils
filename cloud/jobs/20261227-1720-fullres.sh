set +e
exec </dev/null
D=/tmp/code_ds; rm -rf $D; mkdir -p $D
kg 2 datasets download KUSER2/eyelock-eval-code -p $D --unzip > $OUT/dl.txt 2>&1
ls -l $D > $OUT/code_files.txt
cp bench/unified/adapters.py $D/adapters.py
echo '{"title":"eyelock-eval-code","id":"KUSER2/eyelock-eval-code","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 2 datasets version -p $D -m "adapters: FlowFullRes (frflow)" > $OUT/ds_version.txt 2>&1
sleep 60
kg 2 datasets status KUSER2/eyelock-eval-code >> $OUT/ds_version.txt 2>&1
kg 2 kernels push -p proto/kaggle_eval/kernel_detect > $OUT/push.txt 2>&1
sleep 20
kg 2 kernels status KUSER2/eyelock-detect >> $OUT/push.txt 2>&1
exit 0
