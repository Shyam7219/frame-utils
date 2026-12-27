kg 1 kernels push -p proto/r13_flow/kaggle_acc1
kg 3 kernels push -p proto/r13_flow/kaggle_acc3
kg 4 kernels push -p proto/r13_flow/kaggle_acc4
sleep 20
kg 1 kernels status KUSER1/eyelock-flow-v4a
kg 3 kernels status KUSER3/eyelock-flow-v4b
kg 4 kernels status KUSER4/eyelock-flow-v4c
