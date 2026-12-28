set +e
exec </dev/null
D=/tmp/odiag; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-diag -p $D > $OUT/dl.txt 2>&1
ls -l $D >> $OUT/dl.txt
mkdir -p $OUT/diag
find $D \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/diag/ \;
for l in $(find $D -name "*.log" -o -name "*.txt" | head -3); do tail -60 $l > $OUT/diag/$(basename $l).tail; done
exit 0
