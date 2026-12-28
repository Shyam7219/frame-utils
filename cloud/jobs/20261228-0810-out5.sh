set +e
exec </dev/null
for k in detect unified-eval; do
D=/tmp/o_$k; rm -rf $D; mkdir -p $D $OUT/$k
kg 2 kernels output KUSER2/eyelock-$k -p $D > $OUT/$k/dl.txt 2>&1
ls -l $D >> $OUT/$k/dl.txt
find $D \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/$k/ \;
done
kg 2 kernels status KUSER2/eyelock-diag > $OUT/diag_status.txt 2>&1
exit 0
