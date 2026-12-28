set +e
exec </dev/null
D=/tmp/ocg; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-pilot-celebagaze -p $D > $OUT/dl.txt 2>&1
ls -l $D >> $OUT/dl.txt
mkdir -p $OUT/cg
find $D \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/cg/ \;
for l in $(find $D -name "*.log" -o -name "*.txt" | head -2); do tail -40 $l > $OUT/cg/$(basename $l).tail; done
exit 0
