set +e
exec </dev/null
K=/tmp/ktrace; rm -rf $K; cp -r proto/kaggle_eval/kernel_trace $K
sed -i 's/KUSER1/KUSER3/g' $K/kernel-metadata.json
for d in eyelock-columbia eyelock-eott eyelock-eval-bundle eyelock-eval-code eyelock-eval-extra; do kg 3 datasets status KUSER3/$d >> $OUT/ds.txt 2>&1; done
kg 3 kernels push -p $K > $OUT/push.txt 2>&1
sleep 30; kg 3 kernels status KUSER3/eyelock-pipeline-trace >> $OUT/push.txt 2>&1
exit 0
