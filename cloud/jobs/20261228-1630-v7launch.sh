set +e
exec </dev/null
for a in 1 3 4; do
 kg $a kernels push -p proto/r14_resynth/kaggle_acc$a >> $OUT/push.txt 2>&1
done
sleep 30
for p in "1 KUSER1/eyelock-resynth-v7a" "3 KUSER3/eyelock-resynth-v7b" "4 KUSER4/eyelock-resynth-v7c"; do set -- $p; kg $1 kernels status $2 >> $OUT/status.txt 2>&1; done
exit 0
