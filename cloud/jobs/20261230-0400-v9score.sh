set +e
exec </dev/null
for p in "3 eyelock-unified-eval3" "2 eyelock-detect"; do
  set -- $p; D=/tmp/s$1; rm -rf $D; mkdir -p $D
  kg $1 kernels output KUSER$1/$2 -p $D > $OUT/dl_$2.txt 2>&1
  mkdir -p $OUT/$2
  find $D \( -name "*.json" -o -name "*.md" \) -size -2000k | grep -v cache | while read f; do cp "$f" $OUT/$2/$(echo "$f" | sed "s#$D/##; s#/#_#g"); done
  tail -30 $OUT/dl_$2.txt | cut -c1-200 > $OUT/$2/dl.tail
done
ls -R $OUT | head -60
exit 0
