set +e
exec </dev/null
D=/tmp/odet; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-detect -p $D > $OUT/dl.txt 2>&1
for f in $(find $D -name "*.log" -o -name "*.json" | head -5); do echo "== $f"; tail -c 2500 $f; done > $OUT/det_tail.txt 2>&1
exit 0
