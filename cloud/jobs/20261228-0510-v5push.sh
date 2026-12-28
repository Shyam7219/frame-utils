set +e
exec </dev/null
kg 2 datasets status KUSER2/eyelock-eval-cx5 > $OUT/push.txt 2>&1
kg 2 kernels push -p proto/kaggle_eval/kernel_detect >> $OUT/push.txt 2>&1
kg 2 kernels push -p proto/kaggle_eval/kernel_acc2 >> $OUT/push.txt 2>&1
sleep 20
kg 2 kernels status KUSER2/eyelock-detect >> $OUT/push.txt 2>&1
kg 2 kernels status KUSER2/eyelock-unified-eval >> $OUT/push.txt 2>&1
exit 0
