set +e
exec </dev/null
for p in "1 eyelock-flow-v6d" "3 eyelock-flow-v6e" "4 eyelock-flow-v6f"; do
  set -- $p; D=/tmp/o$1; rm -rf $D; mkdir -p $D
  kg $1 kernels output KUSER$1/$2 -p $D > $OUT/dl$1.txt 2>&1
  ls -lR $D | head -40 >> $OUT/dl$1.txt
  for c in $(cd $D; find . -type d -name "cfg*"); do
    mkdir -p $OUT/$2/$c
    find $D/$c \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/$2/$c/ \;
    for l in $(find $D/$c -name "*.log" -o -name "*.txt" | head -3); do tail -60 $l > $OUT/$2/$c/$(basename $l).tail; done
  done
done
exit 0
