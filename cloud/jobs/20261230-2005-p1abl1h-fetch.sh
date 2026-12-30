set +e
exec </dev/null
o=/tmp/p1a_out; rm -rf $o; mkdir -p $o
kg 2 kernels output KUSER2/eyelock-resynth-p1abl1h -p $o >/dev/null 2>&1
find $o -type f \( -name '*.json' -o -name '*.md' \) -size -2000k | while read f; do d=$OUT/$(dirname ${f#$o/}); mkdir -p $d; cp $f $d/; done
for f in $(find $o -name '*.log'); do d=$OUT/$(dirname ${f#$o/}); mkdir -p $d; echo "== $f"; grep -E "D_MATCH|d_loss|NaN|nan|score" $f | tail -8 > $d/loggrep.txt; tail -15 $f > $d/logtail.txt; done
ls -R $o | head -30 > $OUT/ls.txt
exit 0
