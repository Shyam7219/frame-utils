set +e
exec </dev/null
mkdir -p $OUT/d
kg 2 kernels output KUSER2/eyelock-detect -p $OUT/d > $OUT/dl.txt 2>&1
for f in $OUT/d/*.log; do tail -n 40 "$f" > $OUT/tail_$(basename $f).txt; done
find $OUT -size +2M -delete
exit 0
