set +e
exec </dev/null
D=/tmp/detout; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-detect -p $D > $OUT/dl.txt 2>&1
ls -l $D >> $OUT/dl.txt
cp $D/*.json $OUT/ 2>/dev/null
exit 0
