"""Part 4, pre-test check 1c (CV only). How much do the two similar-permit baselines move when the neighbour search
is made deterministic?  python 04c_knn_baseline_change.py DET_DIR   (DET_DIR from 04b_knn_deterministic.py)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import capstone_eval_lib as L, capstone_models_lib as M

DET = sys.argv[1]
WORK = os.path.abspath(".."); DATA_DIR, RES = f"{WORK}/data", f"{WORK}/results"
DATA_NOV, ORIG_NB = "../../miamidade_permit_data_9070608812524464777.csv", "../../CapstoneUpdated.ipynb"
data_sha = L.sha256(DATA_NOV)
P = M.load_project(DATA_NOV, ORIG_NB, DATA_DIR, verbose=False)
G, WINDOWS = P["G"], P["WINDOWS"]
nov = M.attach_derived(P["nov"], DATA_DIR, data_sha)          # verified cache: original TF-IDF similar permits
KE_old = pd.read_pickle(f"{DATA_DIR}/03_knn_embedding.pkl")
KT_new = pd.read_pickle(f"{DET}/knn_det_tfidf.pkl"); KE_new = pd.read_pickle(f"{DET}/knn_det_embedding.pkl")
for K in (KE_old, KT_new, KE_new):
    assert (K["PermitNumber"].to_numpy() == nov["PermitNumber"].to_numpy()).all()
nov["b_tfidf_old"] = nov["knn_med_days"]; nov["b_emb_old"] = KE_old["knn_med_days"].to_numpy()
nov["b_tfidf_new"] = KT_new["knn_med_days"].to_numpy(); nov["b_emb_new"] = KE_new["knn_med_days"].to_numpy()
pool = nov[nov["ApplicationDate"] < pd.Timestamp(G["TEST_START"])].reset_index(drop=True)
chg = {f"{b} values changed (% of permits)": round(100 * float((~np.isclose(pool[f"b_{b}_old"], pool[f"b_{b}_new"], atol=1e-9)).mean()), 2)
       for b in ("tfidf", "emb")}
rows = []
for regime in ["november", "asof"]:
    for k, a, b in M.fold_frames(pool, WINDOWS, regime):
        y = b["y_days"].to_numpy(float); alt = M.is_alter(b["ApplicationTypeDescription"]); med = a["y_days"].median()
        for col in ["b_tfidf_old", "b_tfidf_new", "b_emb_old", "b_emb_new"]:
            p = b[col].fillna(med).to_numpy()
            rows.append({"Regime": regime, "Fold": k, "Baseline": col, "MAE all": np.abs(p - y).mean(),
                         "MAE ALTER": np.abs(p[alt] - y[alt]).mean()})
R = pd.DataFrame(rows)
MARGIN = 0.053   # 2 x LightGBM seed SD, Part 3 (PROGRESS.md)
out = []
for regime in ["november", "asof"]:
    for b, name in [("tfidf", "Similar permits (TF-IDF)"), ("emb", "Similar permits (sentence embedding)")]:
        for col in ["MAE all", "MAE ALTER"]:
            bo, bn = f"b_{b}_old", f"b_{b}_new"
            o = R.query("Regime == @regime and Baseline == @bo").sort_values("Fold")[col].to_numpy()
            n = R.query("Regime == @regime and Baseline == @bn").sort_values("Fold")[col].to_numpy()
            out.append({"Regime": regime, "Baseline": name, "Scope": "All permits" if col == "MAE all" else "ALTER",
                        "Old CV MAE": o.mean(), "Deterministic CV MAE": n.mean(), "Change": n.mean() - o.mean(),
                        "Fold changes": " ".join(f"{d:+.3f}" for d in n - o), "Max |fold change|": np.abs(n - o).max(),
                        "Within keep margin (0.053)": abs(n.mean() - o.mean()) <= MARGIN})
T = pd.DataFrame(out)
T.to_csv(f"{RES}/04_knn_determinism_baseline_change.csv", index=False)
pd.set_option("display.width", 250)
print(json.dumps(chg)); print(T.round(3).to_string(index=False))
json.dump(chg, open(f"{DET}/changed_share.json", "w"))
