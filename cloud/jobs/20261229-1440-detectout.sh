set +e
exec </dev/null
D=/tmp/od; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-detect -p $D > $OUT/dl.txt 2>&1
ls -lR $D | head -40 >> $OUT/dl.txt
find $D \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/ \;
for l in $(find $D -name "*.log" -o -name "*.txt" | head -3); do tail -60 $l > $OUT/$(basename $l).tail; done
exit 0
