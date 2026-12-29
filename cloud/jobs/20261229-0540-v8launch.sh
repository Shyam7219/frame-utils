set +e
exec </dev/null
for a in 1 3 4; do
 kg $a kernels push -p proto/r13_flow/kaggle_acc$a >> $OUT/push.txt 2>&1
done
sleep 30
for p in "1 KUSER1/eyelock-flow-v8a" "3 KUSER3/eyelock-flow-v8b" "4 KUSER4/eyelock-flow-v8c"; do set -- $p; kg $1 kernels status $2 >> $OUT/status.txt 2>&1; done
exit 0
