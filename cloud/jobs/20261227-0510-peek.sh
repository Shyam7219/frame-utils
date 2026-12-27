for a in "1 KUSER1/eyelock-flow-cx3b" "3 KUSER3/eyelock-flow-cx3cd" "2 KUSER2/eyelock-detect"; do
  set -- $a; n=${2#*/}; mkdir -p $OUT/$n /tmp/o/$n
  kg $1 kernels status $2 || true
  kg $1 kernels output $2 -p /tmp/o/$n || true
  ls -la /tmp/o/$n | head -30
  find /tmp/o/$n -name '*.json' -size -2M -exec cp {} $OUT/$n/ \;
  find /tmp/o/$n -name '*.log' -exec sh -c 'tail -60 "$1" > '"$OUT/$n"'/$(basename "$1").tail' _ {} \;
done
