set +e
exec </dev/null
mkdir -p $OUT/ue $OUT/det
kg 2 kernels output KUSER2/eyelock-unified-eval -p $OUT/ue > $OUT/dl_ue.txt 2>&1
kg 2 kernels output KUSER2/eyelock-detect -p $OUT/det > $OUT/dl_det.txt 2>&1
find $OUT -size +2M -delete
exit 0
