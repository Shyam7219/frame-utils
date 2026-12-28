set +e
exec </dev/null
D=/tmp/init; rm -rf $D; mkdir -p $D
o=/tmp/ov6c; rm -rf $o; mkdir -p $o
kg 4 kernels output KUSER4/eyelock-flow-v6c -p $o >/dev/null 2>&1
cp $o/cfg0/flow_seed6_best.pt $D/v6c_best.pt 2>/dev/null
o=/tmp/ov3; rm -rf $o; mkdir -p $o
kg 4 kernels output KUSER4/eyelock-flow-cx3 -p $o >/dev/null 2>&1
f=$(find $o -name "*best.pt" | grep cfg0 | head -1); [ -z "$f" ] && f=$(find $o -name "*best.pt" | head -1)
cp "$f" $D/v3a_best.pt 2>/dev/null
echo "v3 src: $f" > $OUT/init_files.txt
ls -l $D >> $OUT/init_files.txt; find $o -name "*.pt" >> $OUT/init_files.txt
for a in 1 3 4; do
 echo "{\"title\":\"eyelock-flow-init\",\"id\":\"KUSER$a/eyelock-flow-init\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > $D/dataset-metadata.json
 kg $a datasets create -p $D >> $OUT/ds_create.txt 2>&1
done
for a in 1 3 4; do for i in 1 2 3 4 5 6; do sleep 20; kg $a datasets status KUSER$a/eyelock-flow-init > $OUT/ds_status$a.txt 2>&1; grep -qi ready $OUT/ds_status$a.txt && break; done; done
exit 0
