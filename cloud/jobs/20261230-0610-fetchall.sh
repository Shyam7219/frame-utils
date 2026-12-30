set +e
exec </dev/null
for s in "2 eyelock-detect det" "1 eyelock-resynth-v11a v11a" "4 eyelock-resynth-v11b v11b"; do
 set -- $s
 mkdir -p $OUT/$3
 kg $1 kernels output KUSER$1/$2 -p $OUT/$3 > $OUT/dl_$3.txt 2>&1
done
for d in v11a v11b; do for k in 0 1; do mkdir -p $OUT/$d/cfg$k; cp -r $OUT/$d/cfg$k/. $OUT/$d/cfg$k/ 2>/dev/null; done; done
for f in $OUT/det/*.log; do tail -c 2500 $f > $f.tail; done
find $OUT -size +1M -delete
find $OUT -type f | head -50 > $OUT/files.txt
exit 0
