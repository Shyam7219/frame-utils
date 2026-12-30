set +e
exec </dev/null
mkdir -p $OUT/v12b
kg 4 kernels output KUSER4/eyelock-resynth-v12b -p $OUT/v12b > $OUT/dl_v12b.txt 2>&1
for f in $OUT/v12b/cfg*/score.json $OUT/v12b/score*.json; do [ -f "$f" ] && echo "== $f" >> $OUT/scores.txt && head -c 1500 "$f" >> $OUT/scores.txt; done
find $OUT -size +1M -delete
find $OUT -type f | head -40 > $OUT/files.txt
exit 0
