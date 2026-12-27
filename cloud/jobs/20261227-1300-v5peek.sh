set +e
exec </dev/null
for k in "1 KUSER1/eyelock-flow-v4a" "3 KUSER3/eyelock-flow-v4b" "4 KUSER4/eyelock-flow-v4c" "2 KUSER2/eyelock-flow-v5smoke" "2 KUSER2/eyelock-detect" "2 KUSER2/eyelock-unified-eval"; do set -- $k; kg $1 kernels status $2 >> $OUT/status.txt 2>&1; done
mkdir -p /tmp/o && kg 2 kernels output KUSER2/eyelock-flow-v5smoke -p /tmp/o > $OUT/dl.txt 2>&1
ls -la /tmp/o >> $OUT/dl.txt
for f in /tmp/o/*.log; do tail -c 2500 "$f" > $OUT/smoke_tail.txt; done
find /tmp/o -name '*.json' -size -2000k -exec cp {} $OUT/ \;
exit 0
