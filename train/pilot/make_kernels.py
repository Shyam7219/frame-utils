"""Build the pilot Kaggle CPU kernel dirs: train/pilot/kaggle/<ds>/{pilot_<ds>.py, kernel-metadata.json}.
Kernel script = pilot_common.py + build_<ds>.py (Kaggle script kernels are one file). CPU only (enable_gpu false -> no GPU quota),
internet on, private. Owner placeholder KUSER<n> (filled from secrets/local files by kg / orchestrator._real). Default account 2.
  python train/pilot/make_kernels.py [ACC]
"""
import os, sys, json
H = os.path.dirname(os.path.abspath(__file__)); ACC = int(sys.argv[1]) if len(sys.argv) > 1 else 2
DS = {"dirl": [], "utmv": [], "ava": [], "celebagaze": ["eyelock-celebagaze"]}
common = open(f"{H}/pilot_common.py").read()
for ds, extra in DS.items():
    d = f"{H}/kaggle/{ds}"; os.makedirs(d, exist_ok=True)
    open(f"{d}/pilot_{ds}.py", "w").write(common + "\n\n# ===== build_" + ds + ".py =====\n" + open(f"{H}/build_{ds}.py").read())
    json.dump({"id": f"KUSER{ACC}/eyelock-pilot-{ds}", "title": f"eyelock-pilot-{ds}", "code_file": f"pilot_{ds}.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [f"KUSER{ACC}/eyelock-gazenet"] + [f"KUSER{ACC}/{x}" for x in extra],
               "competition_sources": [], "kernel_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("wrote", d)
