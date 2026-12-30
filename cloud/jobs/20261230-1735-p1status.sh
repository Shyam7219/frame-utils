set +e
exec </dev/null
kg 2 kernels status KUSER2/eyelock-resynth-p1smoke > $OUT/status.txt 2>&1
exit 0
