set +e
exec </dev/null
for s in eyelock-unified-eval eyelock-detect; do
  D=/tmp/o_$s; rm -rf $D; mkdir -p $D
  kg 2 kernels output KUSER2/$s -p $D > $OUT/dl_$s.txt 2>&1
  mkdir -p $OUT/$s
  find $D \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/$s/ \;
  for l in $(find $D -name "*.log" | head -2); do tail -40 $l > $OUT/$s/$(basename $l).tail; done
done
exit 0
