set +e
exec </dev/null
kg 2 datasets status KUSER2/eyelock-saccadejs > $OUT/ds_sj.txt 2>&1
kg 2 kernels push -p proto/r14_resynth/kaggle_acc2 > $OUT/push.txt 2>&1
sleep 30
kg 2 kernels status KUSER2/eyelock-resynth-v10a >> $OUT/push.txt 2>&1
exit 0
