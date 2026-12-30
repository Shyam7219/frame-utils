set +e
exec </dev/null
for p in "2 eyelock-resynth-v10a" "4 eyelock-resynth-v10b" "1 eyelock-resynth-v10c" "2 eyelock-detect"; do
  set -- $p; D=/tmp/o$1$2; rm -rf $D; mkdir -p $D
  kg $1 kernels output KUSER$1/$2 -p $D > $OUT/dl_$2.txt 2>&1
  for c in $(cd $D; find . -type d -name "cfg*"); do
    mkdir -p $OUT/$2/$c
    find $D/$c \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/$2/$c/ \;
    for l in $(find $D/$c -name "*.log" -o -name "*.txt" | head -3); do tail -40 $l > $OUT/$2/$c/$(basename $l).tail; done
  done
  find $D -maxdepth 1 \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/$2/ \; 2>/dev/null
done
exit 0
