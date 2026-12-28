set +e
exec </dev/null
D=/tmp/ue; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-unified-eval -p $D > $OUT/dl.txt 2>&1
ls -lR $D | tail -30 >> $OUT/dl.txt
mkdir -p $OUT/ue
find $D \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/ue/ \;
for l in $(find $D -name "*.log" -o -name "*.txt" | head -3); do tail -40 $l > $OUT/ue/$(basename $l).tail; done
exit 0
