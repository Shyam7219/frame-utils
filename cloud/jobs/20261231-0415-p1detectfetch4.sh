# robust fetch of p1 detect result (acc2); errexit-safe
set +e
D=$OUT/det; mkdir -p $D
kg 2 kernels status KUSER2/eyelock-detect 2>&1 | tail -1
kg 2 kernels output KUSER2/eyelock-detect -p $D 2>&1 | grep -v KGAT_ | tail -5
find $D -type f | head -20
cp $D/detect.json $OUT/ 2>/dev/null
tail -c 3500 $D/detect.json 2>/dev/null
tail -n 25 $D/*.log 2>/dev/null | cut -c1-200
exit 0
