"""TabletGaze pilot check - NO download: all 51 people were converted in Dec (train/kaggle_tabletgaze/tg_template.py, Kaggle CPU) and
cleaned (train/clean_tabletgaze.py). Light: reads clean_report.json + the npz label arrays (no images decoded).

Key fact for the gate: the raw converter labels (dot timing + ASSUMED tablet geometry) agree with our estimator only at corr ~0.5;
cleaning shifts each person by the median estimator offset and keeps frames within 6 deg of the ESTIMATOR -> the 'after' corr is
circular (labels were filtered by the same estimator). So TabletGaze FAILS the label gate as labelled data and may only enter as a
LOOKS-type (estimator-conditioned) source, exactly how the trainer already treats prefix 'tg' (LOOKS_ONLY default sj,sx,gi,tg).
  .venv/bin/python train/pilot/check_tabletgaze.py   -> logs/research_r14/pilot_tabletgaze.json
"""
import os, json, glob, numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rp = json.load(open(f"{R}/data_raw/tabletgaze_clean/clean_report.json")); ks = sorted(k for k in rp if k.startswith("tg"))
a = lambda f: np.array([rp[k][f] for k in ks], float); b = np.array([rp[k]["bias_deg"] for k in ks])
fr, near, rng = 0, 0, []
for f in sorted(glob.glob(f"{R}/data_raw/tabletgaze_clean/tabletgaze_*.npz")):
    z = np.load(f, allow_pickle=True)
    for k in z.files:
        if k.endswith("_y"):
            y = z[k]; fr += len(y); g = np.degrees(np.hypot(y[:, 0], y[:, 1])); near += int((g < 4).sum()); rng.append(np.degrees(np.ptp(y[:, :2], 0)))
rep = dict(dataset="TabletGaze", people=len(ks), raw_frames=int(a("n").sum()), kept_frames=int(a("kept").sum()), npz_frames=fr,
           raw_label_corr_median=round(float(np.median(a("corr_before"))), 3), raw_label_corr_p10_p90=np.percentile(a("corr_before"), [10, 90]).round(3).tolist(),
           people_raw_corr_ge_0_8=int((a("corr_before") >= 0.8).sum()), cleaned_corr_median_CIRCULAR=round(float(np.median(a("corr_after"))), 3),
           bias_deg_median=np.median(b, 0).round(2).tolist(), bias_deg_max_abs=np.abs(b).max(0).round(1).tolist(),
           near_camera_frames_lt4deg=near, per_person_gaze_range_deg_median=np.median(np.array(rng), 0).round(1).tolist() if rng else None,
           gate_pass_as_labelled=False, verdict="LOOKS-only (estimator-conditioned) source: 51 extra identities, no trustworthy labels",
           licence="not stated on the Rice page; IRB consent says released for research")
os.makedirs(f"{R}/logs/research_r14", exist_ok=True); json.dump(rep, open(f"{R}/logs/research_r14/pilot_tabletgaze.json", "w"), indent=1); print(json.dumps(rep, indent=1))
