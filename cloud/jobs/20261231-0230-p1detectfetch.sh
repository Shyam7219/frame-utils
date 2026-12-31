# fetch detect output acc2
D=$OUT/det; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-detect -p $D
ls -R $D | head -30
tail -c 1500 $D/*.log 2>/dev/null | tail -20
