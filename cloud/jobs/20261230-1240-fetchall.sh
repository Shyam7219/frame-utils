set +e
exec </dev/null
f(){ a=$1; s=$2; mkdir -p $OUT/$s; kg $a kernels output KUSER$a/eyelock-$s -p $OUT/$s > $OUT/dl_$s.txt 2>&1
 for x in $(find $OUT/$s -name 'score*.json' -o -name 'detect*.json'); do echo "== $x" >> $OUT/scores.txt; head -c 1800 $x >> $OUT/scores.txt; echo >> $OUT/scores.txt; done; }
f 2 detect; f 3 resynth-v12a; f 4 resynth-q13c; f 2 resynth-q13a; f 3 resynth-q13b
find $OUT -size +1M -delete
find $OUT -type f | head -60 > $OUT/files.txt
exit 0
