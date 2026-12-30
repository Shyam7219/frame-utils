set +e
exec </dev/null
o=/tmp/p0a_out; rm -rf $o; mkdir -p $o
kg 2 kernels output KUSER2/eyelock-unified-eval -p $o >/dev/null 2>&1
find $o -type f \( -name '*.json' -o -name '*.md' \) -size -2000k | while read f; do d=$OUT/$(dirname ${f#$o/}); mkdir -p $d; cp $f $d/; done
ls -R $o | head -40 > $OUT/ls.txt
tail -30 $o/*.log 2>/dev/null | tail -30 > $OUT/logtail.txt
exit 0
