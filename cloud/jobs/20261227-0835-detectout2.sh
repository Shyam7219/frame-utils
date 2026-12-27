n=eyelock-detect
find /tmp/o/$n -type f | head -20 > $OUT/files.txt
kg 2 kernels output KUSER2/$n -p /tmp/o/$n >/dev/null 2>&1 || true
find /tmp/o/$n -name '*.json' -size -2000k | head -5 > $OUT/files.txt
for f in $(find /tmp/o/$n -name '*.json' -size -2000k | head -5); do cp $f $OUT/$(basename $f); done
