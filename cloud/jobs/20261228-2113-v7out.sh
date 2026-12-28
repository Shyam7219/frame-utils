set +e
exec </dev/null
for p in "1 eyelock-resynth-v7a" "3 eyelock-resynth-v7b" "4 eyelock-resynth-v7c"; do
  set -- $p; D=/tmp/o$1; rm -rf $D; mkdir -p $D
  kg $1 kernels output KUSER$1/$2 -p $D > $OUT/dl$1.txt 2>&1
  ls -R $D | head -60 >> $OUT/dl$1.txt
  for c in $(cd $D; find . -type d -name "cfg*"); do
    mkdir -p $OUT/$2/$c
    find $D/$c \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/$2/$c/ \;
    for l in $(find $D/$c -name "*.log" -o -name "*.txt" | head -3); do tail -60 $l > $OUT/$2/$c/$(basename $l).tail; done
  done
  find $D -maxdepth 1 \( -name "*.json" -o -name "*.md" -o -name "gpu_util.txt" \) -size -2000k -exec cp {} $OUT/$2/ \;
done
exit 0
