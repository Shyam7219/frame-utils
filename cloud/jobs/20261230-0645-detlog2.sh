set +e
exec </dev/null
D=/tmp/odet; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-detect -p $D > $OUT/dl.txt 2>&1
L=$D/eyelock-detect.log
grep -oE '(Fatal Python error|File \\"[^"]{0,120}line [0-9]+ in [A-Za-z_<>]+|Current thread[^"]{0,60})' $L | head -30 > $OUT/stack.txt
grep -oE '"data":"[^"]{0,160}' $L | grep -vE 'scipy|Warning' | sed -n '1,400p' | tail -25 > $OUT/before.txt
exit 0
