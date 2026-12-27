kg 2 datasets list --mine -s eyelock 2>&1 | cut -c1-80 > $OUT/ds2.txt
kg 2 kernels push -p proto/r13_flow/kaggle_acc2
sleep 30
kg 2 kernels status KUSER2/eyelock-flow-v5smoke
