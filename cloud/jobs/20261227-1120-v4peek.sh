for p in "1 KUSER1/eyelock-flow-v4a" "3 KUSER3/eyelock-flow-v4b" "4 KUSER4/eyelock-flow-v4c"; do
 set -- $p; d=/tmp/o/$(basename $2); mkdir -p $d
 kg $1 kernels output $2 -p $d >/dev/null 2>&1 || true
 echo "== $2" >> $OUT/files.txt; find $d -type f -printf '%P %s\n' >> $OUT/files.txt
 for f in $(find $d -name '*.json' -size -500k -o -name '*.md' -size -500k | head -6); do cp $f $OUT/$(basename $2)-$(basename $f); done
 tail -c 1500 $(find $d -name '*.log' | head -1) >> $OUT/files.txt 2>/dev/null
done
