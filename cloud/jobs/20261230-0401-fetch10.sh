set +e
exec </dev/null
mkdir -p $OUT/trace $OUT/ue
kg 3 kernels output KUSER3/eyelock-pipeline-trace -p $OUT/trace > $OUT/dl_trace.txt 2>&1
kg 2 kernels output KUSER2/eyelock-unified-eval -p $OUT/ue > $OUT/dl_ue.txt 2>&1
find $OUT -size +2M -delete
exit 0
