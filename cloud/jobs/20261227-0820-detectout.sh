n=eyelock-detect; mkdir -p /tmp/o/$n
kg 2 kernels output KUSER2/$n -p /tmp/o/$n >/dev/null 2>&1 || true
ls /tmp/o/$n > $OUT/ls.txt
cp /tmp/o/$n/detect.json $OUT/ 2>/dev/null || true
