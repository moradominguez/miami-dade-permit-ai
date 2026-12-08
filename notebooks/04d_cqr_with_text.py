"""Part 4, pre-test check 2 (CV only; the test window is not touched).
Recompute the LightGBM q0.1/q0.9 models and the CQR-A correction WITH the TF-IDF/SVD text features, and report CV
coverage overall and by application type.  Run from notebooks/:  python 04d_cqr_with_text.py"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import capstone_eval_lib as L, capstone_models_lib as M, capstone_frozen as F

WORK = os.path.abspath(".."); DATA_DIR, RES = f"{WORK}/data", f"{WORK}/results"
DATA_NOV, ORIG_NB = "../../miamidade_permit_data_9070608812524464777.csv", "../../CapstoneUpdated.ipynb"
assert L.sha256(DATA_NOV).startswith("c4468b42")
log = M.make_logger(f"{RES}/part4_log.txt"); T0 = time.time(); log("04d CQR with text started (CV only)")
P = M.load_project(DATA_NOV, ORIG_NB, DATA_DIR, verbose=False)
G, WINDOWS = P["G"], P["WINDOWS"]
pool = F.add_text_columns(P["pool"])
NUM, CAT = M.final_feature_lists(G); PARAMS = M.load_lgb_params(RES)
LEVELS = (0.1, 0.5, 0.9)
types = pool["ApplicationTypeDescription"].astype(str).to_numpy()
QZ = {}
for k, a, b in M.fold_frames(pool, WINDOWS, "november"):
    t0 = time.time()
    fb = F.FeatureBuilder(NUM, CAT); Xa = fb.fit_transform(a); Xb = fb.transform(b)
    ya, yb = a["y_days"].to_numpy(float), b["y_days"].to_numpy(float)
    Z = np.column_stack([F.lgb_q(PARAMS, q).fit(Xa, np.log1p(ya)).predict(Xb) for q in LEVELS])
    QZ[k] = (b.index.to_numpy(), yb, Z)
    log(f"04d fold {k}: {Xa.shape[1]} columns, q0.5 MAE {np.abs(F.to_days(Z[:, 1]) - yb).mean():.6f} ({time.time() - t0:.0f}s)")

# gate: the q0.5 model must reproduce Part 3's seed-42 'LightGBM + both texts' folds exactly
R3 = pd.read_csv(f"{RES}/03_text_folds_by_seed.csv").query(
    "Regime == 'november' and Model == 'LightGBM' and Text == 'TF-IDF' and Arm == 'Structured + both texts' and Seed == 42").sort_values("Fold")
mine = np.array([np.abs(F.to_days(QZ[k][2][:, 1]) - QZ[k][1]).mean() for k in range(1, 6)])
gate = float(np.abs(mine - R3["MAE all"].to_numpy()).max())
log(f"04d gate vs Part 3 seed-42 folds: max |difference| {gate:.2e}"); assert gate < 1e-6

iq10, iq50, iq90 = 0, 1, 2
sc = lambda k: M.cqr_scores(QZ[k][1], QZ[k][2][:, iq10], QZ[k][2][:, iq90])
Q_final = M.cqr_quantile(np.concatenate([sc(k) for k in (2, 3, 4, 5)]), 0.8)       # frozen correction
Q_fwd = M.cqr_quantile(np.concatenate([sc(k) for k in (2, 3, 4)]), 0.8)            # forward check: folds 2-4 -> fold 5
cross = np.mean(np.concatenate([(np.diff(QZ[k][2], axis=1) < 0).any(axis=1) for k in range(1, 6)]))
cross_lohi = np.mean(np.concatenate([QZ[k][2][:, iq10] > QZ[k][2][:, iq90] for k in range(1, 6)]))
log(f"04d corrections: final (folds 2-5) {Q_final:.4f}; forward (folds 2-4) {Q_fwd:.4f}; Part 2 without text 0.0433")

def ranges(k, q):
    ib, yb, Z = QZ[k]; Zs = np.sort(Z, axis=1)                                     # sorted per permit (crossing)
    return ib, yb, F.to_days(Zs[:, iq10] - q), F.to_days(Zs[:, iq90] + q)

tabs = []
ib5, y5, lo5, hi5 = ranges(5, Q_fwd)
alter5 = M.is_alter(types[ib5])
t = M.coverage_table(y5, lo5, hi5, groups=types[ib5], top=12).assign(Check="Forward: correction from folds 2-4, applied to fold 5")
tabs.append(t)
tabs.append(M.coverage_table(y5[alter5], lo5[alter5], hi5[alter5]).assign(Group="ALTER types (all)", Check="Forward: correction from folds 2-4, applied to fold 5"))
_, _, lo5r, hi5r = ranges(5, 0.0)
tabs.append(M.coverage_table(y5, lo5r, hi5r).assign(Group="All (raw 0.1/0.9, no correction)", Check="Forward: correction from folds 2-4, applied to fold 5"))
late5 = (pool.loc[ib5, "PermitIssuedDate"] > L.JULY_LAST).to_numpy()
tabs.append(M.coverage_table(y5[late5], lo5[late5], hi5[late5]).assign(Group="Permits the July file missed", Check="Forward: correction from folds 2-4, applied to fold 5"))
ibs, ys, los, his = (np.concatenate(x) for x in zip(*[ranges(k, Q_final) for k in (2, 3, 4, 5)]))
tabs.append(M.coverage_table(ys, los, his, groups=types[ibs], top=12).assign(Check="Pooled folds 2-5, final correction (overall is in-sample by construction)"))
al = M.is_alter(types[ibs])
tabs.append(M.coverage_table(ys[al], los[al], his[al]).assign(Group="ALTER types (all)", Check="Pooled folds 2-5, final correction (overall is in-sample by construction)"))
for k in range(1, 6):
    ib, yb, lo, hi = ranges(k, Q_final)
    tabs.append(M.coverage_table(yb, lo, hi).assign(Group=f"Fold {k}", Check="Per fold, final correction (fold 1 not used for calibration)"))
COV = pd.concat(tabs, ignore_index=True)[["Check", "Group", "Permits", "Coverage (%)", "Median width (days)"]]
COV.to_csv(f"{RES}/04_cqr_text_cv_coverage.csv", index=False)
fwd = COV[COV.Check.str.startswith("Forward")]
NOT_TYPES = ["All", "ALTER types (all)", "All (raw 0.1/0.9, no correction)", "Permits the July file missed"]
spread12 = fwd[~fwd.Group.isin(NOT_TYPES)]["Coverage (%)"]
pool_t = COV[COV.Check.str.startswith("Pooled")]
spread_pool = pool_t[~pool_t.Group.isin(NOT_TYPES)]["Coverage (%)"]
S = {"correction_final_log": Q_final, "correction_forward_folds2to4_log": Q_fwd, "part2_correction_without_text_log": 0.04330765041692608,
     "fold5_forward_coverage_pct": float(fwd.query("Group == 'All'")["Coverage (%)"].iloc[0]),
     "fold5_forward_median_width_days": float(fwd.query("Group == 'All'")["Median width (days)"].iloc[0]),
     "fold5_forward_12type_range_pct": [float(spread12.min()), float(spread12.max())],
     "fold5_raw_coverage_pct": float(fwd.query("Group == 'All (raw 0.1/0.9, no correction)'")["Coverage (%)"].iloc[0]),
     "fold5_late_permits_coverage_pct": float(fwd.query("Group == 'Permits the July file missed'")["Coverage (%)"].iloc[0]),
     "fold5_late_permits_n": int(fwd.query("Group == 'Permits the July file missed'")["Permits"].iloc[0]),
     "pooled_2to5_12type_range_pct": [float(spread_pool.min()), float(spread_pool.max())],
     "rows_with_crossing_among_q10_q50_q90_pct": 100 * float(cross), "rows_q10_above_q90_pct": 100 * float(cross_lohi),
     "q50_gate_max_abs_diff_vs_part3": gate, "runtime_min": round((time.time() - T0) / 60, 1)}
L.write_json(f"{RES}/04_cqr_text_cv_summary.json", S)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(COV.round(2).to_string(index=False)); print(json.dumps(S, indent=1))
SRC = "notebooks/04d_cqr_with_text.py; results/04_cqr_text_cv_coverage.csv"
rows = [
    {"id": "P4.cqr.correction_final", "quantity": "CQR-A correction with text features (pooled OOF scores, folds 2-5, November labels)", "value": round(Q_final, 4),
     "unit": "log(1+days)", "source": SRC, "status": "measured (CV); frozen", "part": 4, "notes": "Part 2 without text: 0.0433"},
    {"id": "P4.cqr.fold5_forward", "quantity": "80% range coverage, fold-5 forward check (correction from folds 2-4), with text", "value": round(S["fold5_forward_coverage_pct"], 2),
     "unit": "%", "source": SRC, "status": "measured (CV forward check, no guarantee)", "part": 4,
     "notes": f"median width {S['fold5_forward_median_width_days']:.1f} d; 12 largest types {spread12.min():.1f}-{spread12.max():.1f}%; raw {S['fold5_raw_coverage_pct']:.1f}%; Part 2 without text 81.65%"},
    {"id": "P4.cqr.fold5_late", "quantity": "80% range coverage on fold-5 permits the July file missed, with text", "value": round(S["fold5_late_permits_coverage_pct"], 2),
     "unit": "%", "source": SRC, "status": "measured (CV forward check, no guarantee)", "part": 4, "notes": f"n = {S['fold5_late_permits_n']}"},
    {"id": "P4.cqr.crossing", "quantity": "Permits with any crossing among q0.1/q0.5/q0.9 (CV, before sorting)", "value": round(S["rows_with_crossing_among_q10_q50_q90_pct"], 2),
     "unit": "%", "source": SRC, "status": "measured (CV)", "part": 4, "notes": f"q0.1 > q0.9: {S['rows_q10_above_q90_pct']:.2f}%"},
]
L.ledger_upsert(f"{RES}/numbers_ledger.csv", rows)
log(f"04d done in {S['runtime_min']} min")
