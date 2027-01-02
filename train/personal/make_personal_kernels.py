"""Build the personal CPU kernel dir train/personal/kaggle_build/{build_personal_kernel.py, kernel-metadata.json}.
Kernel script = train/pilot/pilot_common.py + train/personal/build_personal.py (one file). CPU only (enable_gpu false -> no GPU quota),
internet on (MediaPipe models), private. Owner placeholder KUSER<n>. Default account 2 (its output is attached to the acc2 fine-tune
kernel as kernel_sources, so no dataset publish step is needed).
  python train/personal/make_personal_kernels.py [ACC]
"""
import os, sys, json
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(H)); ACC = int(sys.argv[1]) if len(sys.argv) > 1 else 3   # acc3 CPU (has eyelock-shyam-personal; CPU = no GPU quota)
d = f"{H}/kaggle_build"; os.makedirs(d, exist_ok=True)
open(f"{d}/build_personal_kernel.py", "w").write(open(f"{R}/train/pilot/pilot_common.py").read() + "\n\n# ===== train/personal/build_personal.py =====\n" + open(f"{H}/build_personal.py").read())
json.dump({"id": f"KUSER{ACC}/eyelock-personal-build", "title": "eyelock-personal-build", "code_file": "build_personal_kernel.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
           "dataset_sources": [f"KUSER{ACC}/eyelock-gazenet", f"KUSER{ACC}/eyelock-shyam-personal"], "competition_sources": [], "kernel_sources": []},
          open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
