set +e
exec </dev/null
cp proto/kaggle_eval/kernel_detect/detect.py proto/kaggle_eval/kernel_diag/detect.py
kg 2 kernels push -p proto/kaggle_eval/kernel_diag >> $OUT/push.txt 2>&1
kg 2 kernels status KUSER2/eyelock-diag >> $OUT/st.txt 2>&1
exit 0
