set +e
exec </dev/null
mkdir -p $OUT/det
kg 2 kernels output KUSER2/eyelock-detect -p $OUT/det > $OUT/dl_det.txt 2>&1
for a in "1 KUSER1/eyelock-resynth-v11a" "4 KUSER4/eyelock-resynth-v11b"; do set -- $a; kg $1 kernels status $2 > $OUT/st_$1.txt 2>&1; done
find $OUT -size +2M -delete
exit 0
