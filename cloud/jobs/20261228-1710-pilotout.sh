set +e
exec </dev/null
for d in dirl utmv ava celebagaze; do
  D=/tmp/p_$d; rm -rf $D; mkdir -p $D
  kg 2 kernels output KUSER2/eyelock-pilot-$d -p $D > $OUT/dl_$d.txt 2>&1
  mkdir -p $OUT/$d
  find $D -name "report.json" -size -2000k -exec cp {} $OUT/$d/ \;
  for l in $(find $D -name "*.log" | head -2); do tail -40 $l > $OUT/$d/$(basename $l).tail; done
  ls -l $D >> $OUT/dl_$d.txt
done
exit 0
