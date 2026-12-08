"""Check the Part 4 results on any machine WITHOUT refitting (needs numpy, pandas, lightgbm).
Run from notebooks/:  python 04_check_from_artifacts.py
1) the saved LightGBM models applied to the saved test/holdout matrices reproduce the saved predictions;
2) the headline MAEs and range coverage are recomputed from the saved predictions."""
import json, numpy as np, pandas as pd, lightgbm as lgb
ART, RES = "../models/04_frozen", "../results"
c = json.load(open(f"{ART}/cqr_and_baselines.json"))["cqr_correction_log1p_days"]
for name, X, P in [("test", "X_test.npy", "04_test_predictions.csv.gz"), ("holdout", "X_holdout.npy", "04_holdout_predictions.csv.gz")]:
    X = np.load(f"{ART}/{X}"); p = pd.read_csv(f"{RES}/{P}")
    Z = np.column_stack([lgb.Booster(model_file=f"{ART}/lgb_q{q}.txt").predict(X) for q in ("10", "50", "90")])
    Zs = np.sort(Z, axis=1)
    point = np.clip(np.expm1(Z[:, 1]), 0, None); lo = np.clip(np.expm1(Zs[:, 0] - c), 0, None); hi = np.clip(np.expm1(Zs[:, 2] + c), 0, None)
    print(f"{name}: max |prediction difference| {np.abs(point - p['LightGBM median (point model)']).max():.2e} days; "
          f"range ends {max(np.abs(lo - p['range_low']).max(), np.abs(hi - p['range_high']).max()):.2e}")
    y = p["y"].to_numpy()
    for m in ["LightGBM median (point model)", "Similar permits (embedding)", "Group median", "Overall median"]:
        print(f"   MAE {m:32s} {np.abs(p[m] - y).mean():.3f}")
    print(f"   80% range coverage {100 * ((y >= p['range_low']) & (y <= p['range_high'])).mean():.2f}%")
