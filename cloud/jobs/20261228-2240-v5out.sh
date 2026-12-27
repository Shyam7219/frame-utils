set +e
exec </dev/null
for p in "1 eyelock-flow-v5a" "3 eyelock-flow-v5b" "4 eyelock-flow-v5c"; do
  set -- $p; D=/tmp/o$1; rm -rf $D; mkdir -p $D
  kg $1 kernels output KUSER$1/$2 -p $D > $OUT/dl$1.txt 2>&1
  ls -l $D >> $OUT/dl$1.txt
  mkdir -p $OUT/v5_$1
  find $D \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/v5_$1/ \;
  for l in $(find $D -name "*.log" -o -name "*.txt" | head -3); do tail -60 $l > $OUT/v5_$1/$(basename $l).tail; done
done
exit 0
