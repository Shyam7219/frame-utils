set +e
exec </dev/null
for p in "1 v5a" "3 v5b" "4 v5c"; do set -- $p
 kg $1 kernels push -p proto/r13_flow/kaggle_acc$1 >> $OUT/push.txt 2>&1
done
sleep 30
for p in "1 KUSER1/eyelock-flow-v5a" "3 KUSER3/eyelock-flow-v5b" "4 KUSER4/eyelock-flow-v5c"; do set -- $p; kg $1 kernels status $2 >> $OUT/status.txt 2>&1; done
exit 0
