set +e
exec </dev/null
for k in detect unified-eval diag; do
 D=/tmp/o_$k; rm -rf $D; mkdir -p $D
 kg 2 kernels output KUSER2/eyelock-$k -p $D > $OUT/dl_$k.txt 2>&1
 ls -l $D >> $OUT/dl_$k.txt
 mkdir -p $OUT/$k
 find $D \( -name "*.json" -o -name "*.md" \) -size -2000k -exec cp {} $OUT/$k/ \;
 for f in $D/*.log; do [ -f "$f" ] && tail -c 4000 "$f" > $OUT/$k/$(basename $f).tail; done
done
exit 0
