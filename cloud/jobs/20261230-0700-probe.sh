set +e
exec </dev/null
for a in 1 3 4; do kg $a datasets list --mine > $OUT/ds$a.txt 2>&1; done
D=/tmp/o2v10a; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-resynth-v10a -p $D > $OUT/dl.txt 2>&1
find $D -name "*.pt" -exec ls -la {} \; > $OUT/pt.txt 2>&1
exit 0
