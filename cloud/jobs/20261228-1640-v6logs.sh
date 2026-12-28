set +e
exec </dev/null
# v6out flattened cfg0/cfg1 (cp into one dir) -> only one log per kernel was read. Re-fetch per cfg.
for p in "1 eyelock-flow-v6a" "3 eyelock-flow-v6b" "4 eyelock-flow-v6c"; do
  set -- $p; D=/tmp/L$1; rm -rf $D; mkdir -p $D
  kg $1 kernels output KUSER$1/$2 -p $D > /dev/null 2>&1
  for k in 0 1; do mkdir -p $OUT/$2/cfg$k; cp $D/cfg$k/*_log.json $OUT/$2/cfg$k/ 2>/dev/null; done
  find $D -name "*_log.json" >> $OUT/files.txt
done
exit 0
