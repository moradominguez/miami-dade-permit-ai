# %% [markdown]
# # Part 4: frozen models, single test run, explanations
#
# Runs ONCE (Nov 18, 2026), after the freeze in `results/04_frozen_setup.json` and Andres's "go".
# Scores the Oct–Dec 2025 test window (seen before: see the test-set history table) and the never-scored
# Jan–Mar 2026 holdout with the same frozen models, trained once on all training applications (Jul 28, 2024 – Sep 30, 2025,
# November labels). The July-label and within-208-days rows are evaluation subsets scored with the same
# November-trained models.
#
# `CAP_SMOKE=1` runs the identical code with fold 5 standing in for the test window and a slice of it for the
# holdout, writing to a scratch folder; it never loads the test or holdout applications. Used only to debug.

# %%
import os, sys, time, json, hashlib
DATA_NOV = os.path.abspath(os.environ.get("CAP_DATA_NOV", "../../miamidade_permit_data_9070608812524464777.csv"))
ORIG_NB = os.path.abspath(os.environ.get("CAP_ORIG_NB", "../../CapstoneUpdated.ipynb"))
WORK = os.path.abspath(os.environ.get("CAP_WORK", ".."))
sys.path.insert(0, os.path.join(WORK, "notebooks"))
import numpy as np, pandas as pd, joblib
import capstone_eval_lib as L, capstone_models_lib as M, capstone_frozen as F, capstone_part4_lib as P4, capstone_text_flags as TF
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
SMOKE = os.environ.get("CAP_SMOKE") == "1"
DATA_DIR, RES_IN = f"{WORK}/data", f"{WORK}/results"
if SMOKE:
    RES = FIG = ART = os.environ.get("CAP_SMOKE_DIR", "/tmp/p4smoke"); os.makedirs(RES, exist_ok=True)
else:
    RES, FIG, ART = f"{WORK}/results", f"{WORK}/figures", f"{WORK}/models/04_frozen"
os.makedirs(ART, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
log = M.make_logger(f"{RES}/part4_log.txt"); T0 = time.time()
log("04_test_and_shap started" + (" (SMOKE: fold 5 stands in for the test window)" if SMOKE else " (THE single test run)"))
data_sha = L.sha256(DATA_NOV); assert data_sha == "c4468b42bf9b10437ae8768b56ad1cf36a28588d6ec8c563e2e39c20bac61224"
FROZEN = json.load(open(f"{RES_IN}/04_frozen_setup.json"))
CQR_C = FROZEN["range_method"]["correction_c"]
assert abs(CQR_C - json.load(open(f"{RES_IN}/04_cqr_text_cv_summary.json"))["correction_final_log"]) < 1e-15
VERSIONS = L.versions(("numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "shap", "matplotlib")); print(VERSIONS)
assert VERSIONS["python"] == "3.13.18" or SMOKE, "refitting reproduces exactly only on Python 3.13.18"

# %% [markdown]
# ## 1. Data: training window, test window, Jan–Mar 2026 holdout

# %%
P = M.load_project(DATA_NOV, ORIG_NB, DATA_DIR, verbose=False)
G, hist, nov, WINDOWS = P["G"], P["hist"], P["nov"], P["WINDOWS"]
NUM, CAT = M.final_feature_lists(G); PARAMS = M.load_lgb_params(RES_IN); RFP = F.rf_params(RES_IN)
assert PARAMS == {k: v for k, v in FROZEN["point_model"]["params"].items() if k != "subsample_freq"}
assert NUM == FROZEN["features"]["numeric"] and CAT == FROZEN["features"]["categorical_one_hot"]
KT, KE = pd.read_pickle(f"{DATA_DIR}/04_knn_det_tfidf.pkl"), pd.read_pickle(f"{DATA_DIR}/04_knn_det_embedding.pkl")
assert (KT["PermitNumber"].to_numpy() == nov["PermitNumber"].to_numpy()).all() and (KE["PermitNumber"].to_numpy() == nov["PermitNumber"].to_numpy()).all()
assert P4.value_hash(KT) == 17836719071817030812 and P4.value_hash(KE) == 2138283702576626178
nov = nov.assign(knn_tfidf=KT["knn_med_days"].to_numpy(), knn_emb=KE["knn_med_days"].to_numpy())
TEST_START = pd.Timestamp(G["TEST_START"])
if not SMOKE:
    train = nov[nov["ApplicationDate"] < TEST_START].reset_index(drop=True)
    test = nov[nov["ApplicationDate"] >= TEST_START].reset_index(drop=True)
    base = G["add_track_record"](hist[hist["PermitIssuedDate"] >= pd.Timestamp(G["COHORT_START"])].copy(), "contractor_key", "contractor",
                                 history_start=G["COHORT_START"])
    chk = base.set_index("PermitNumber").loc[test["PermitNumber"], ["contractor_mean_log_days", "contractor_log_n_prior"]].to_numpy()
    assert np.allclose(chk, test[["contractor_mean_log_days", "contractor_log_n_prior"]].to_numpy()), "holdout features not built like the cohort's"
    hold = base[(base["ApplicationDate"] >= "2026-01-01") & (base["ApplicationDate"] <= "2026-03-31")]
    hold = hold.sort_values("ApplicationDate", kind="stable").reset_index(drop=True); del base
    HOLD_FOLLOWUP = (hist["PermitIssuedDate"].max() - pd.Timestamp("2026-03-31")).days
else:
    s5, e5 = WINDOWS[4]
    train = nov[nov["ApplicationDate"] < s5].reset_index(drop=True)
    test = nov[(nov["ApplicationDate"] >= s5) & (nov["ApplicationDate"] <= e5)].reset_index(drop=True)
    hold = test[test["ApplicationDate"] >= "2025-09-01"].drop(columns=["knn_tfidf", "knn_emb"]).reset_index(drop=True)
    HOLD_FOLLOWUP = None
hold["y_days"] = hold["approval_days"]
hold["y_statutory"] = (hold["business_days"] > G["STATUTORY_BUSINESS_DAYS"]).astype(int)
t0 = time.time()
KHt = P4.knn_features_det(hist, hold, verbose=False)
EMB = TF.EmbeddingLookup(f"{DATA_DIR}/03_texts_to_embed.csv.gz", f"{DATA_DIR}/03_text_embeddings_minilm.npy")
KHe = P4.knn_features_det(hist, hold, text_embed=P4.embedding_text_fn(EMB), verbose=False)
hold = hold.assign(knn_tfidf=KHt["knn_med_days"].to_numpy(), knn_emb=KHe["knn_med_days"].to_numpy()); del EMB
log(f"1. holdout similar permits in {time.time() - t0:.0f}s")
train, test, hold = (F.add_text_columns(d) for d in (train, test, hold))
for name, d in [("training", train), ("test", test), ("holdout", hold)]:
    print(f"{name:9s} {len(d):7,} permits, applications {d['ApplicationDate'].min():%Y-%m-%d} to {d['ApplicationDate'].max():%Y-%m-%d}, "
          f"issued by {d['PermitIssuedDate'].max():%Y-%m-%d}; ALTER {M.is_alter(d['ApplicationTypeDescription']).mean():.1%}")
if not SMOKE:
    assert len(train) == FROZEN["training_window"]["permits"] == 82_616
    assert (test["PermitIssuedDate"] <= L.JULY_LAST).sum() == 15_840
print("holdout minimum follow-up (days):", HOLD_FOLLOWUP)

# %% [markdown]
# ## 2. Train the frozen models once, save the fitted artifacts

# %%
t0 = time.time()
fb = F.FeatureBuilder(NUM, CAT)
Xtr = fb.fit_transform(train); ytr = np.log1p(train["y_days"].to_numpy(float))
nS = len(F.fields_of_prep(fb.prep))
QM = {q: F.lgb_q(PARAMS, q).fit(Xtr, ytr) for q in (0.1, 0.5, 0.9)}
log(f"2. LightGBM q0.1/q0.5/q0.9 fitted on {Xtr.shape} ({time.time() - t0:.0f}s)")
t0 = time.time(); RF = F.rf_reg(RFP).fit(Xtr[:, :nS], ytr); log(f"2. RF reference fitted ({time.time() - t0:.0f}s)")
t0 = time.time(); CLF = F.risk_clf(NUM, CAT).fit(train, train["y_statutory"]); log(f"2. RF classifier fitted ({time.time() - t0:.0f}s)")
OVERALL_MED = float(train["y_days"].median())
FIELDS = fb.field_of(); assert len(FIELDS) == Xtr.shape[1]

# saved artifacts (portable where possible: LightGBM text models, plain CSV/NPY for text vocabularies and SVD components)
for q, m in QM.items():
    m.booster_.save_model(f"{ART}/lgb_q{int(q * 100):02d}.txt")
joblib.dump(fb, f"{ART}/feature_builder.joblib", compress=3)
joblib.dump(CLF, f"{ART}/rf_classifier.joblib", compress=3)
for f, col in F.TEXT_COLS.items():
    v, s = fb.text[f]
    pd.DataFrame({"term": v.get_feature_names_out(), "idf": v.idf_}).to_csv(f"{ART}/tfidf_{col}_vocabulary.csv", index=False)
    np.save(f"{ART}/svd_{col}_components.npy", s.components_)
pd.Series(fb.feature_names()).to_csv(f"{ART}/feature_columns.csv", index=False, header=["column"])
pd.Series(FIELDS).to_csv(f"{ART}/feature_fields.csv", index=False, header=["field"])
L.write_json(f"{ART}/cqr_and_baselines.json", {"cqr_correction_log1p_days": CQR_C, "nominal_coverage": 0.8,
             "training_overall_median_days": OVERALL_MED,
             "group_median_days": {f"{k[0]}|{k[1]}": float(v) for k, v in train.groupby(["PermitType", "ApplicationTypeCode"])["y_days"].median().items()},
             "lightgbm_params": PARAMS, "rf_reference_params": RFP, "training_permits": len(train)})
print("RF reference not saved (size); its test predictions are saved.")

# %% [markdown]
# ## 3. Predict the test window and the holdout (once) and save the predictions

# %%
def predict(df):
    X = fb.transform(df)
    Z = np.column_stack([QM[q].predict(X) for q in (0.1, 0.5, 0.9)]); Zs = np.sort(Z, axis=1)
    out = pd.DataFrame({"PermitNumber": df["PermitNumber"].to_numpy(), "ApplicationDate": df["ApplicationDate"].to_numpy(),
                        "PermitIssuedDate": df["PermitIssuedDate"].to_numpy(), "ApplicationTypeDescription": df["ApplicationTypeDescription"].astype(str).to_numpy(),
                        "PermitType": df["PermitType"].to_numpy(), "alter": M.is_alter(df["ApplicationTypeDescription"]),
                        "y": df["y_days"].to_numpy(float), "y_long": df["y_statutory"].to_numpy(int),
                        "LightGBM median (point model)": F.to_days(Z[:, 1]),
                        "range_low": F.to_days(Zs[:, 0] - CQR_C), "range_high": F.to_days(Zs[:, 2] + CQR_C),
                        "RF reference": F.to_days(RF.predict(X[:, :nS])),
                        "Overall median": np.full(len(df), OVERALL_MED),
                        "Group median": G["group_median"](train, df),
                        "Similar permits (embedding)": df["knn_emb"].fillna(OVERALL_MED).to_numpy(),
                        "Similar permits (TF-IDF)": df["knn_tfidf"].fillna(OVERALL_MED).to_numpy(),
                        "p_long (RF classifier)": CLF.predict_proba(df)[:, 1],
                        "p_long (group rate baseline)": G["group_rate"](train, df, "y_statutory"),
                        "z10": Z[:, 0], "z50": Z[:, 1], "z90": Z[:, 2]})
    return out, X
PT, Xte = predict(test); PH, Xho = predict(hold)
PT.to_csv(f"{RES}/04_test_predictions.csv.gz", index=False); PH.to_csv(f"{RES}/04_holdout_predictions.csv.gz", index=False)
np.save(f"{ART}/X_test.npy", Xte); np.save(f"{ART}/X_holdout.npy", Xho)
log(f"3. predictions saved: test {len(PT):,}, holdout {len(PH):,}")
POINT, REF = "LightGBM median (point model)", "RF reference"
BASES = ["Overall median", "Group median", "Similar permits (embedding)", "Similar permits (TF-IDF)"]

# %% [markdown]
# ## 4. Point accuracy with 95% week-block CIs, every label rule, ALTER separately

# %%
RULES = {"test": {"November labels (primary)": lambda p: np.ones(len(p), bool),
                  "July labels (continuity)": lambda p: (pd.to_datetime(p["PermitIssuedDate"]) <= L.JULY_LAST).to_numpy(),
                  "Within 208 days (diagnostic)": lambda p: (p["y"] <= 208).to_numpy()},
         "holdout": {"November labels (primary)": lambda p: np.ones(len(p), bool),
                     "Within 208 days (diagnostic)": lambda p: (p["y"] <= 208).to_numpy()}}
SCOPES = {"All permits": lambda p: np.ones(len(p), bool), "ALTER permits": lambda p: p["alter"].to_numpy(),
          "Non-ALTER permits": lambda p: ~p["alter"].to_numpy()}
WIN = {"test": PT, "holdout": PH}
acc, gains = [], []
for w, PP in WIN.items():
    for rule, rf_ in RULES[w].items():
        for scope, sf in SCOPES.items():
            p = PP[rf_(PP) & sf(PP)]
            for m in [POINT, REF] + BASES:
                acc.append({"Window": w, "Labels": rule, "Scope": scope, "Model": m, **L.reg_metrics(p["y"], p[m])})
            long = pd.concat([pd.DataFrame({"Model": m, "Fold": 0, "ApplicationDate": p["ApplicationDate"].to_numpy(),
                                            "y": p["y"].to_numpy(), "pred": p[m].to_numpy()}) for m in [POINT, REF] + BASES], ignore_index=True)
            for b in BASES + [REF]:
                ms = [POINT] if b == REF else [POINT, REF]
                c = L.week_block_bootstrap(long, ms, b, B=2000, by_fold=False)
                for _, r in c.iterrows():
                    gains.append({"Window": w, "Labels": rule, "Scope": scope, "Against": b, **r.to_dict()})
ACC = pd.DataFrame(acc); GAIN = pd.DataFrame(gains)
MAECI = GAIN[GAIN["Quantity"].str.startswith("MAE: ")].drop_duplicates(["Window", "Labels", "Scope", "Quantity"])
MAECI = MAECI.assign(Model=MAECI["Quantity"].str[5:])[["Window", "Labels", "Scope", "Model", "CI low", "CI high", "Weeks"]]
ACC = ACC.merge(MAECI, on=["Window", "Labels", "Scope", "Model"], how="left").rename(columns={"CI low": "MAE CI low", "CI high": "MAE CI high"})
ACC.to_csv(f"{RES}/04_test_accuracy.csv", index=False); GAIN.to_csv(f"{RES}/04_test_gains_ci.csv", index=False)
show = ["Model", "Permits", "MAE", "MAE CI low", "MAE CI high", "Median AE", "R2", "Bias", "Within 30 days (%)"]
for w in WIN:
    for rule in RULES[w]:
        for scope in ["All permits", "ALTER permits"]:
            print(f"\n== {w} | {rule} | {scope}"); display(ACC.query("Window == @w and Labels == @rule and Scope == @scope")[show])
G1 = GAIN[GAIN["Quantity"].str.startswith(f"% MAE gain of {POINT}")]
display(G1.pivot_table(index=["Window", "Labels", "Scope"], columns="Against", values="Point", sort=False).round(2))
log("4. accuracy and gains saved")

# %% [markdown]
# ## 5. CV comparators: the frozen recipe under the test window's follow-up (309 days) and the holdout's (219 days)

# %%
pool = F.add_text_columns(nov[nov["ApplicationDate"] < TEST_START].reset_index(drop=True))
CVK = [4, 5] if SMOKE else [1, 2, 3, 4, 5]
cvr = []
for days in (309, 219):
    for k, (s, e) in enumerate(WINDOWS, 1):
        if k not in CVK:
            continue
        t0 = time.time()
        keep = (pool["PermitIssuedDate"] <= e + pd.Timedelta(days=days)).to_numpy()
        a = pool[keep & (pool["ApplicationDate"] < s).to_numpy()]
        b = pool[keep & ((pool["ApplicationDate"] >= s) & (pool["ApplicationDate"] <= e)).to_numpy()]
        f2 = F.FeatureBuilder(NUM, CAT); Xa = f2.fit_transform(a); Xb = f2.transform(b); ya = np.log1p(a["y_days"].to_numpy(float))
        yb = b["y_days"].to_numpy(float); al = M.is_alter(b["ApplicationTypeDescription"]); med = a["y_days"].median()
        nSa = len(F.fields_of_prep(f2.prep))
        preds = {POINT: F.to_days(F.lgb_q(PARAMS, 0.5).fit(Xa, ya).predict(Xb)),
                 REF: F.to_days(F.rf_reg(RFP).fit(Xa[:, :nSa], ya).predict(Xb[:, :nSa])),
                 "Overall median": np.full(len(b), med), "Group median": G["group_median"](a, b),
                 "Similar permits (embedding)": b["knn_emb"].fillna(med).to_numpy(), "Similar permits (TF-IDF)": b["knn_tfidf"].fillna(med).to_numpy()}
        for m, pr in preds.items():
            cvr.append({"Snapshot days": days, "Fold": k, "Model": m, "Permits": len(b), "MAE all": np.abs(pr - yb).mean(),
                        "MAE ALTER": np.abs(pr[al] - yb[al]).mean(), "MAE non-ALTER": np.abs(pr[~al] - yb[~al]).mean()})
        log(f"5. CV comparator {days} d, fold {k} ({time.time() - t0:.0f}s)")
CVR = pd.DataFrame(cvr); CVR.to_csv(f"{RES}/04_cv_comparator_by_fold.csv", index=False)
CVC = CVR.groupby(["Snapshot days", "Model"], sort=False)[["MAE all", "MAE ALTER", "MAE non-ALTER"]].mean().reset_index()
CVC.to_csv(f"{RES}/04_cv_comparator.csv", index=False); display(CVC)

# %% [markdown]
# ## 6. 80% ranges: coverage overall, by type, ALTER, and on the permits the July file missed

# %%
cov = []
def covrows(p, w, rule, groups=True):
    t = M.coverage_table(p["y"].to_numpy(), p["range_low"].to_numpy(), p["range_high"].to_numpy(),
                         groups=p["ApplicationTypeDescription"].to_numpy() if groups else None, top=12)
    return t.assign(Window=w, Labels=rule)
for w, PP in WIN.items():
    for rule, rf_ in RULES[w].items():
        p = PP[rf_(PP)]
        cov.append(covrows(p, w, rule, groups=rule.startswith("November")))
        for nm, mk in [("ALTER types (all)", p["alter"].to_numpy()), ("Non-ALTER types", ~p["alter"].to_numpy())]:
            cov.append(covrows(p[mk], w, rule, False).assign(Group=nm))
    if w == "test":
        late = PP[(pd.to_datetime(PP["PermitIssuedDate"]) > L.JULY_LAST).to_numpy()]
        cov.append(covrows(late, w, "November labels (primary)", False).assign(Group="Permits the July file missed"))
COV = pd.concat(cov, ignore_index=True)[["Window", "Labels", "Group", "Permits", "Coverage (%)", "Median width (days)"]]
COV.to_csv(f"{RES}/04_test_range_coverage.csv", index=False); display(COV)
log("6. coverage saved")

# %% [markdown]
# ## 7. Long-processing flag (> 30 business days; not the statutory clock)

# %%
rk = []
for w, PP in WIN.items():
    for rule, rf_ in RULES[w].items():
        if rule.startswith("Within"):
            continue
        for scope, sf in SCOPES.items():
            p = PP[rf_(PP) & sf(PP)]
            for m in ["p_long (RF classifier)", "p_long (group rate baseline)"]:
                y, pr = p["y_long"].to_numpy(), p[m].to_numpy()
                rk.append({"Window": w, "Labels": rule, "Scope": scope, "Model": m.split("(")[1][:-1], "Permits": len(p),
                           "Observed rate (%)": 100 * y.mean(), "Mean predicted (%)": 100 * pr.mean(),
                           "ROC AUC": roc_auc_score(y, pr), "PR AUC": average_precision_score(y, pr), "Brier": brier_score_loss(y, pr)})
RISK = pd.DataFrame(rk); RISK.to_csv(f"{RES}/04_test_risk.csv", index=False); display(RISK)
log("7. risk saved")

# %% [markdown]
# ## 8. Error burden by application type (test window, November labels)

# %%
ae = (PT[POINT] - PT["y"]).abs()
eb = PT.assign(ae=ae).groupby("ApplicationTypeDescription").agg(Permits=("y", "size"), MAE=("ae", "mean"), AE=("ae", "sum"))
small = eb["Permits"] / eb["Permits"].sum() < 0.01
eb = pd.concat([eb[~small], pd.DataFrame({"Permits": [eb.loc[small, "Permits"].sum()], "AE": [eb.loc[small, "AE"].sum()]}, index=["Other types (each < 1%)"])])
eb["MAE"] = eb["AE"] / eb["Permits"]
eb["Share of permits (%)"] = 100 * eb["Permits"] / eb["Permits"].sum(); eb["Share of absolute error (%)"] = 100 * eb["AE"] / eb["AE"].sum()
eb = eb.sort_values("Share of absolute error (%)", ascending=False)
alt_rows = PT["alter"].to_numpy()
eb.loc["ALTER types combined"] = [alt_rows.sum(), ae[alt_rows].mean(), ae[alt_rows].sum(), 100 * alt_rows.mean(), 100 * ae[alt_rows].sum() / ae.sum()]
EB = eb.reset_index(names="Application type")[["Application type", "Permits", "Share of permits (%)", "Share of absolute error (%)", "MAE"]]
EB.to_csv(f"{RES}/04_error_burden.csv", index=False); display(EB.round(2))

# %% [markdown]
# ## 9. Test-set history (every time Oct–Dec 2025 has been scored)

# %%
LED = pd.read_csv(f"{RES_IN}/numbers_ledger.csv")
H = LED[LED["id"].str.startswith("HIST.test")][["id", "quantity", "value", "unit", "source", "notes"]].copy()
H["When"] = np.where(H["id"].str.contains("oct"), "Oct 2026 notebook", "Nov 8, 2026 audit")
ab = lambda rule, m: ACC.query("Window == 'test' and Labels == @rule and Scope == 'All permits' and Model == @m")["MAE"].iloc[0]
this = [{"id": f"P4.test.{tag}.{key}", "quantity": f"Part 4 single run (Nov 18, 2026): {m}, {rule}", "value": ab(rule, m), "unit": "days",
         "When": "Nov 18, 2026 (Part 4, frozen)"} for rule, tag in [("November labels (primary)", "nov"), ("July labels (continuity)", "july"),
                                                                     ("Within 208 days (diagnostic)", "208")]
        for m, key in [(POINT, "point"), (REF, "rf_ref"), ("Group median", "group")]]
HIST = pd.concat([H, pd.DataFrame(this)], ignore_index=True)[["When", "id", "quantity", "value", "unit"]]
HIST.to_csv(f"{RES}/04_test_set_history.csv", index=False); display(HIST)

# %% [markdown]
# ## 10. SHAP explanations

# %%
import shap, matplotlib.pyplot as plt
t0 = time.time()
EX = shap.TreeExplainer(QM[0.5])
SV = EX.shap_values(Xte); base_val = float(np.ravel(EX.expected_value)[0])
assert np.allclose(SV.sum(1) + base_val, QM[0.5].predict(Xte, raw_score=True), atol=1e-4)
SVF = pd.DataFrame(SV, columns=FIELDS).T.groupby(level=0).sum().T          # per permit x field (log(1+days) scale)
SVF.to_csv(f"{RES}/04_shap_lgbm_by_field_test.csv.gz", index=False)
glob = pd.DataFrame({"All permits": SVF.abs().mean(), "ALTER permits": SVF[PT["alter"].to_numpy()].abs().mean(),
                     "Non-ALTER permits": SVF[~PT["alter"].to_numpy()].abs().mean()}).sort_values("All permits", ascending=False)
glob["Share of total (all, %)"] = 100 * glob["All permits"] / glob["All permits"].sum()
glob["Share of total (ALTER, %)"] = 100 * glob["ALTER permits"] / glob["ALTER permits"].sum()
glob["Share of total (non-ALTER, %)"] = 100 * glob["Non-ALTER permits"] / glob["Non-ALTER permits"].sum()
glob.index.name = "Field"; glob.to_csv(f"{RES}/04_shap_global_lgbm.csv"); display(glob.round(4))
log(f"10. LightGBM SHAP on {len(Xte):,} test permits ({time.time() - t0:.0f}s)")

# RF classifier: random sample of 1,000 test permits (rng 42) + the 3 examples
rng = np.random.default_rng(42)
ORDER = ["ALTER - INTERIOR", "RE-ROOF/REPAIR", "NEW"]
EXAMPLES = []
for ty in ORDER:
    cand = np.flatnonzero((test["ApplicationTypeDescription"].astype(str) == ty).to_numpy() & (test["T_comments"] != "").to_numpy())
    EXAMPLES.append(int(rng.choice(cand)))
print("example rows:", EXAMPLES, test.loc[EXAMPLES, "PermitNumber"].tolist())
smp = np.random.default_rng(42).choice(len(test), size=min(1000, len(test)), replace=False)
rows_c = np.unique(np.concatenate([smp, EXAMPLES]))
t0 = time.time()
prepC, rfC = CLF.named_steps["prep"], CLF.named_steps["model"]
XC = np.asarray(prepC.transform(test.iloc[rows_c]), np.float32)
EXC = shap.TreeExplainer(rfC)
SVC = EXC.shap_values(XC, check_additivity=False)
SVC = SVC[:, :, 1] if np.ndim(SVC) == 3 else SVC[1]
FC = np.array(F.fields_of_prep(prepC)); assert len(FC) == XC.shape[1]
SVCF = pd.DataFrame(SVC, columns=FC).T.groupby(level=0).sum().T; SVCF.index = rows_c
globc = pd.DataFrame({"Mean |SHAP| (probability)": SVCF.loc[smp].abs().mean()}).sort_values("Mean |SHAP| (probability)", ascending=False)
globc["Share of total (%)"] = 100 * globc.iloc[:, 0] / globc.iloc[:, 0].sum(); globc.index.name = "Field"
globc.to_csv(f"{RES}/04_shap_global_classifier.csv"); display(globc.round(4))
log(f"10. RF classifier SHAP on {len(rows_c):,} test permits ({time.time() - t0:.0f}s)")

# %%
lab = lambda f: F.FIELD_LABEL.get(f, f)
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
top = glob.head(12).iloc[::-1]
yy = np.arange(len(top))
axes[0].barh(yy + 0.2, top["Share of total (ALTER, %)"], height=0.38, color="0.2", label="ALTER permits")
axes[0].barh(yy - 0.2, top["Share of total (non-ALTER, %)"], height=0.38, color="0.65", label="Other permits")
axes[0].set_yticks(yy); axes[0].set_yticklabels([lab(f) for f in top.index], fontsize=8)
axes[0].set_xlabel("Share of total |SHAP| (%), point model"); axes[0].legend(frameon=False, fontsize=8, loc="lower right")
axes[0].set_title("Processing time (LightGBM median model)", fontsize=10, loc="left")
tc = globc.head(12).iloc[::-1]; yc = np.arange(len(tc))
axes[1].barh(yc, tc["Share of total (%)"], height=0.6, color="0.35")
axes[1].set_yticks(yc); axes[1].set_yticklabels([lab(f) for f in tc.index], fontsize=8)
axes[1].set_xlabel("Share of total |SHAP| (%), 1,000 test permits"); axes[1].set_title("Long-processing flag (RF classifier)", fontsize=10, loc="left")
for a in axes:
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="x", color="0.92"); a.set_axisbelow(True)
fig.text(0.99, 0.01, "Oct-Dec 2025 test permits; one-hot fields summed; text components grouped. Associations, not causes.", ha="right", fontsize=7, color="0.4")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{FIG}/fig04_shap_global.png", dpi=200); fig.savefig(f"{FIG}/fig04_shap_global.pdf"); plt.show()

# %%
ex_rows = []
fig, axes = plt.subplots(3, 1, figsize=(9.5, 11))
for ax, i, ty in zip(axes, EXAMPLES, ORDER):
    row = test.iloc[i]; s = SVF.iloc[i]; pr = PT.iloc[i]
    order = s.abs().sort_values(ascending=False).index
    shown, rest = list(order[:8]), s[order[8:]].sum()
    vals = [s[f] for f in shown] + [rest]; labels = [F.value_label(row, f) for f in shown] + [f"All other fields ({len(order) - 8})"]
    yv = np.arange(len(vals))[::-1]
    ax.barh(yv, vals, color=["0.2" if v > 0 else "0.65" for v in vals], height=0.6)
    ax.axvline(0, color="black", lw=0.8); ax.set_yticks(yv); ax.set_yticklabels([l[:70] for l in labels], fontsize=7.5)
    pc = float(SVCF.loc[i].sum() + np.ravel(EXC.expected_value)[1]) if i in SVCF.index else np.nan
    ax.set_title(f"{ty}: actual {pr['y']:.0f} days; predicted {pr[POINT]:.0f} days (80% range {pr['range_low']:.0f}-{pr['range_high']:.0f}); "
                 f"P(> 30 business days) {pr['p_long (RF classifier)']:.2f}", fontsize=8.5, loc="left")
    ax.set_xlabel("Contribution to log(1 + days) (dark: slower, light: faster)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    for f in shown:
        ex_rows.append({"Example": ty, "PermitNumber": row["PermitNumber"], "Field": f, "Label": F.value_label(row, f),
                        "SHAP log(1+days)": s[f], "SHAP risk probability": SVCF.loc[i, f] if f in SVCF.columns else np.nan})
    ex_rows.append({"Example": ty, "PermitNumber": row["PermitNumber"], "Field": "(summary)",
                    "Label": f"actual {pr['y']:.0f} d; predicted {pr[POINT]:.0f} d; range {pr['range_low']:.0f}-{pr['range_high']:.0f}; base {np.expm1(base_val):.1f} d; P(long) {pr['p_long (RF classifier)']:.3f}",
                    "SHAP log(1+days)": s.sum(), "SHAP risk probability": SVCF.loc[i].sum()})
fig.tight_layout(); fig.savefig(f"{FIG}/fig04_shap_examples.png", dpi=200); fig.savefig(f"{FIG}/fig04_shap_examples.pdf"); plt.show()
EXT = pd.DataFrame(ex_rows); EXT.to_csv(f"{RES}/04_shap_examples.csv", index=False); display(EXT)
print(f"model base value: {np.expm1(base_val):.1f} days (median of training log(1+days) path)")

# %% [markdown]
# ## 11. Figures for coverage and error burden

# %%
c = COV.query("Window == 'test' and Labels == 'November labels (primary)'")
ct = c[~c["Group"].isin(["All", "ALTER types (all)", "Non-ALTER types", "Permits the July file missed"])].sort_values("Coverage (%)")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
y = np.arange(len(ct))
ax[0].scatter(ct["Coverage (%)"], y, color="black", s=30); ax[0].axvline(80, color="0.4", ls="--", lw=1)
ax[0].text(80, -0.9, "80% target ", fontsize=7, color="0.4", ha="right")
allc = c.query("Group == 'All'")["Coverage (%)"].iloc[0]
ax[0].axvline(allc, color="0.75", lw=1); ax[0].text(allc, len(ct) - 0.3, f" all {allc:.1f}%", fontsize=7, color="0.4")
ax[0].set_yticks(y); ax[0].set_yticklabels([f"{g} (n={n:,})" for g, n in zip(ct["Group"], ct["Permits"])], fontsize=7.5)
ax[0].set_xlabel("80% range coverage, test window (%)"); ax[0].set_title("Ranges by application type", fontsize=10, loc="left")
e = EB[~EB["Application type"].eq("ALTER types combined")].head(10).iloc[::-1]; ye = np.arange(len(e))
ax[1].barh(ye + 0.2, e["Share of absolute error (%)"], height=0.38, color="0.2", label="Share of absolute error")
ax[1].barh(ye - 0.2, e["Share of permits (%)"], height=0.38, color="0.7", label="Share of permits")
ax[1].set_yticks(ye); ax[1].set_yticklabels(e["Application type"], fontsize=7.5); ax[1].legend(frameon=False, fontsize=8, loc="lower right")
ax[1].set_xlabel("% of test window"); ax[1].set_title("Error burden", fontsize=10, loc="left")
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="x", color="0.92"); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{FIG}/fig04_coverage_and_error_burden.png", dpi=200); fig.savefig(f"{FIG}/fig04_coverage_and_error_burden.pdf"); plt.show()

# %% [markdown]
# ## 12. Ledger (final numbers), manifest

# %%
SRC = "notebooks/04_test_and_shap.ipynb"
ST_T, ST_H = "final (test, scored once Nov 18, 2026)", "final (Jan-Mar 2026 holdout, scored once Nov 18, 2026)"
led = []
rtag = {"November labels (primary)": "nov", "July labels (continuity)": "july", "Within 208 days (diagnostic)": "208"}
stag = {"All permits": "all", "ALTER permits": "alter", "Non-ALTER permits": "nonalter"}
mtag = {POINT: "point", REF: "rf_ref", "Overall median": "overall_median", "Group median": "group_median",
        "Similar permits (embedding)": "similar_emb", "Similar permits (TF-IDF)": "similar_tfidf"}
for _, r in ACC.iterrows():
    st = ST_T if r["Window"] == "test" else ST_H
    led.append({"id": f"P4.{r['Window']}.{rtag[r['Labels']]}.{stag[r['Scope']]}.{mtag[r['Model']]}.mae", "quantity": f"MAE, {r['Model']}, {r['Window']}, {r['Labels']}, {r['Scope']}",
                "value": round(r["MAE"], 3), "unit": "days", "source": f"{SRC}; results/04_test_accuracy.csv", "status": st, "part": 4,
                "notes": f"95% week-block CI {r['MAE CI low']:.3f}-{r['MAE CI high']:.3f}; median AE {r['Median AE']:.2f}; R2 {r['R2']:.3f}; bias {r['Bias']:+.2f}; within 30 d {r['Within 30 days (%)']:.1f}%; n {int(r['Permits']):,}"})
for _, r in GAIN[GAIN["Quantity"].str.startswith("% MAE gain")].iterrows():
    m = POINT if POINT in r["Quantity"] else REF
    st = ST_T if r["Window"] == "test" else ST_H
    led.append({"id": f"P4.{r['Window']}.{rtag[r['Labels']]}.{stag[r['Scope']]}.gain.{mtag[m]}_vs_{mtag[r['Against']]}",
                "quantity": f"% MAE gain of {m} over {r['Against']}, {r['Window']}, {r['Labels']}, {r['Scope']}", "value": round(r["Point"], 2), "unit": "%",
                "source": f"{SRC}; results/04_test_gains_ci.csv", "status": st, "part": 4, "notes": f"95% week-block CI {r['CI low']:.2f} to {r['CI high']:.2f}; {int(r['Weeks'])} weeks; B 2000"})
for _, r in CVC.iterrows():
    led.append({"id": f"P4.cvcomp{int(r['Snapshot days'])}.{mtag[r['Model']]}", "quantity": f"CV MAE under a {int(r['Snapshot days'])}-day snapshot rule (frozen recipe), {r['Model']}",
                "value": round(r["MAE all"], 3), "unit": "days", "source": f"{SRC}; results/04_cv_comparator.csv", "status": "measured (CV comparator)", "part": 4,
                "notes": f"ALTER {r['MAE ALTER']:.3f}; non-ALTER {r['MAE non-ALTER']:.3f}; mean of folds {CVK}"})
for _, r in COV.iterrows():
    st = ST_T if r["Window"] == "test" else ST_H
    led.append({"id": f"P4.{r['Window']}.{rtag[r['Labels']]}.coverage.{r['Group']}".replace(" ", "_"), "quantity": f"80% range coverage, {r['Window']}, {r['Labels']}, {r['Group']}",
                "value": round(r["Coverage (%)"], 2), "unit": "%", "source": f"{SRC}; results/04_test_range_coverage.csv", "status": st + "; no guarantee", "part": 4,
                "notes": f"n {int(r['Permits']):,}; median width {r['Median width (days)']:.1f} d"})
for _, r in RISK.iterrows():
    st = ST_T if r["Window"] == "test" else ST_H
    for k in ["ROC AUC", "PR AUC", "Brier"]:
        led.append({"id": f"P4.{r['Window']}.{rtag[r['Labels']]}.{stag[r['Scope']]}.risk.{r['Model'].replace(' ', '_')}.{k.replace(' ', '_')}",
                    "quantity": f"Long-processing flag {k}, {r['Model']}, {r['Window']}, {r['Labels']}, {r['Scope']}", "value": round(r[k], 4), "unit": "",
                    "source": f"{SRC}; results/04_test_risk.csv", "status": st, "part": 4,
                    "notes": f"observed {r['Observed rate (%)']:.1f}%; mean predicted {r['Mean predicted (%)']:.1f}%; n {int(r['Permits']):,}"})
for _, r in EB.iterrows():
    led.append({"id": f"P4.test.burden.{r['Application type']}".replace(" ", "_"), "quantity": f"Error burden, test, November labels: share of absolute error, {r['Application type']}",
                "value": round(r["Share of absolute error (%)"], 2), "unit": "%", "source": f"{SRC}; results/04_error_burden.csv", "status": ST_T, "part": 4,
                "notes": f"share of permits {r['Share of permits (%)']:.2f}%; MAE {r['MAE']:.2f}; n {int(r['Permits']):,}"})
for f, r in glob.iterrows():
    led.append({"id": f"P4.test.shap.lgbm.{f}".replace(" ", "_"), "quantity": f"SHAP share of total |SHAP|, point model, test, {lab(f)}", "value": round(r["Share of total (all, %)"], 2),
                "unit": "%", "source": f"{SRC}; results/04_shap_global_lgbm.csv", "status": ST_T, "part": 4,
                "notes": f"ALTER {r['Share of total (ALTER, %)']:.2f}%; non-ALTER {r['Share of total (non-ALTER, %)']:.2f}%"})
for f, r in globc.iterrows():
    led.append({"id": f"P4.test.shap.clf.{f}".replace(" ", "_"), "quantity": f"SHAP share of total |SHAP|, RF classifier, 1,000 test permits, {lab(f)}", "value": round(r["Share of total (%)"], 2),
                "unit": "%", "source": f"{SRC}; results/04_shap_global_classifier.csv", "status": ST_T, "part": 4, "notes": ""})
# how much of the point model's gain over the overall median the similar-permit lookup already captures
def mae_of(w, rule, scope, m):
    return ACC.query("Window == @w and Labels == @rule and Scope == @scope and Model == @m")["MAE"].iloc[0]
for w in WIN:
    for scope in ["All permits", "ALTER permits", "Non-ALTER permits"]:
        o, k, pnt = (mae_of(w, "November labels (primary)", scope, m) for m in ["Overall median", "Similar permits (embedding)", POINT])
        led.append({"id": f"P4.{w}.nov.{stag[scope]}.share_of_gain_from_similar", "quantity": f"Share of the point model's MAE reduction from the overall median that the similar-permit (embedding) baseline already achieves, {w}, {scope}",
                    "value": round(100 * (o - k) / (o - pnt), 1), "unit": "%", "source": f"{SRC}; derived from results/04_test_accuracy.csv",
                    "status": (ST_T if w == "test" else ST_H) + "; derived", "part": 4, "notes": f"overall median {o:.3f}, similar permits {k:.3f}, point model {pnt:.3f}"})
led.append({"id": "P4.holdout.followup_days", "quantity": "Jan-Mar 2026 holdout: minimum follow-up", "value": HOLD_FOLLOWUP, "unit": "days", "source": SRC, "status": "measured", "part": 4, "notes": ""})
led.append({"id": "P4.holdout.permits", "quantity": "Jan-Mar 2026 holdout: issued permits scored", "value": len(PH), "unit": "permits", "source": SRC, "status": ST_H, "part": 4, "notes": ""})
led.append({"id": "P4.test.permits.nov", "quantity": "Test window permits, November labels", "value": len(PT), "unit": "permits", "source": SRC, "status": ST_T, "part": 4, "notes": ""})
LEDGER = f"{RES}/numbers_ledger.csv"
if SMOKE:
    import shutil; shutil.copy(f"{RES_IN}/numbers_ledger.csv", LEDGER)
L.ledger_upsert(LEDGER, led)
arts = {f: L.sha256(f"{ART}/{f}") for f in sorted(os.listdir(ART))}
L.write_json(f"{RES}/run_manifest_04.json", {"notebook": SRC, "smoke": SMOKE, "finished": pd.Timestamp.now(tz="America/New_York").isoformat(),
             "runtime_min": round((time.time() - T0) / 60, 1), "data_sha256": data_sha, "versions": VERSIONS, "frozen_setup": "results/04_frozen_setup.json",
             "test_set_scored": not SMOKE, "holdout_scored": not SMOKE, "test_permits": len(PT), "holdout_permits": len(PH),
             "example_permits": test.loc[EXAMPLES, "PermitNumber"].tolist(), "artifacts_sha256": arts,
             "note": "Refitting from scratch reproduces these numbers exactly only on Linux x86_64 / Python 3.13.18 with requirements.txt. "
                     "The saved artifacts (LightGBM text models, X_test/X_holdout matrices, predictions) allow checking on any machine."})
log(f"12. done in {(time.time() - T0) / 60:.1f} min; {len(led)} ledger rows")
