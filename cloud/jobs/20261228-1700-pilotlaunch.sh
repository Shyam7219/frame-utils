for d in dirl utmv ava celebagaze; do kg 2 kernels push -p train/pilot/kaggle/$d || echo "push $d failed"; done
kg 2 datasets list --mine 2>&1 | grep -i gazenet | head -3
