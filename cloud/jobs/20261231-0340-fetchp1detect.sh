mkdir -p /tmp/do
kg 2 kernels output KUSER2/eyelock-detect -p /tmp/do 2>&1 | tail -3
find /tmp/do -name 'detect*.json' -size -2000k -exec cp {} $OUT/ \;
ls $OUT
