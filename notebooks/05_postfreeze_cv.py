"""Post-freeze exploration, CV ONLY (Nov 19, 2026). Run AFTER the single test run; not part of the headline results.
Never loads the test window (Oct-Dec 2025) or the Jan-Mar 2026 holdout into any fit or score: every frame comes from
fold_frames(pool, ...) with pool = applications before 2025-10-01. Same folds, seeds (42, 7, 2024) and keep rule.
    python 05_postfreeze_cv.py char|alter|knn|all"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import capstone_eval_lib as L, capstone_models_lib as M, capstone_frozen as F, capstone_part4_lib as P4
import capstone_postfreeze as PF, capstone_text_flags as TF

WORK = os.path.abspath(".."); DATA_DIR, RES = f"{WORK}/data", f"{WORK}/results"
DATA_NOV, ORIG_NB = os.path.abspath("../../miamidade_permit_data_9070608812524464777.csv"), os.path.abspath("../../CapstoneUpdated.ipynb")
WHAT = sys.argv[1] if len(sys.argv) > 1 else "all"
SEEDS = (42, 7, 2024); MARGIN = 0.053     # Part 3 keep margin (2 x seed SD of the frozen text setup)
log = M.make_logger(f"{RES}/part5_postfreeze_log.txt"); T0 = time.time()
log(f"05 post-freeze CV ({WHAT}) started; test window and holdout NOT used")
P = M.load_project(DATA_NOV, ORIG_NB, DATA_DIR, verbose=False)
G, WINDOWS, hist = P["G"], P["WINDOWS"], P["hist"]
pool = F.add_text_columns(P["pool"])
assert pool["ApplicationDate"].max() < pd.Timestamp(G["TEST_START"]), "pool must end before the test window"
NUM, CAT = M.final_feature_lists(G); PARAMS = M.load_lgb_params(RES)
REF = pd.read_csv(f"{RES}/03_text_folds_by_seed.csv").query("Model == 'LightGBM' and Text == 'TF-IDF' and Arm == 'Structured + both texts'")
ref = lambda regime, col: REF.query("Regime == @regime").pivot_table(index="Seed", columns="Fold", values=col)   # seeds x folds


def verdict(new_nov, ref_nov, new_asof, ref_asof, margin):
    """new/ref: seeds x folds arrays (or 1 x folds). Keep rule: better in >= 4 of 5 folds (seed means), mean better by more
    than the margin, and no loss beyond the margin on the snapshot-matched check."""
    dn = new_nov.mean(0) - ref_nov.mean(0); da = new_asof.mean(0) - ref_asof.mean(0)
    wins = int((dn < 0).sum()); keep = wins >= 4 and dn.mean() < -margin and da.mean() <= margin
    return {"Change (November)": dn.mean(), "Folds better": wins, "Fold changes": " ".join(f"{x:+.3f}" for x in dn),
            "Change (snapshot-matched)": da.mean(), "Margin": margin, "Passes keep rule": keep}


def text_blocks(a, b, which):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    spec = {"word_c": ("T_comments", dict(ngram_range=(1, 2))), "char_c": ("T_comments", dict(analyzer="char_wb", ngram_range=(2, 5))),
            "word_d": ("T_catdesc", dict(ngram_range=(1, 2)))}
    out_a, out_b = [], []
    for w in which:
        col, kw = spec[w]
        v = TfidfVectorizer(min_df=10, max_features=5000, sublinear_tf=True, **kw); Xa = v.fit_transform(a[col])
        s = TruncatedSVD(min(64, Xa.shape[1] - 1), random_state=42)
        out_a.append(s.fit_transform(Xa).astype(np.float32)); out_b.append(s.transform(v.transform(b[col])).astype(np.float32))
    return out_a, out_b


# ---------------------------------------------------------------- 1. character TF-IDF on the comments
if WHAT in ("char", "all"):
    rows = []
    ARMS = {"Word + char comments + category (added)": ["word_c", "char_c", "word_d"],
            "Char comments + category (instead of word)": ["char_c", "word_d"]}
    for regime in ["november", "asof"]:
        for k, a, b in M.fold_frames(pool, WINDOWS, regime):
            t0 = time.time()
            prep = M.make_tree_prep(NUM, CAT); Sa = np.asarray(prep.fit_transform(a), np.float32); Sb = np.asarray(prep.transform(b), np.float32)
            blocks = {}
            for w in ["word_c", "char_c", "word_d"]:
                (ba,), (bb,) = text_blocks(a, b, [w]); blocks[w] = (ba, bb)
            ya, yb = np.log1p(a["y_days"].to_numpy(float)), b["y_days"].to_numpy(float); al = M.is_alter(b["ApplicationTypeDescription"])
            for arm, which in ARMS.items():
                Xa = np.hstack([Sa] + [blocks[w][0] for w in which]); Xb = np.hstack([Sb] + [blocks[w][1] for w in which])
                for sd in SEEDS:
                    p = F.to_days(F.lgb_q(PARAMS, 0.5, seed=sd).fit(Xa, ya).predict(Xb))
                    rows.append({"Regime": regime, "Fold": k, "Seed": sd, "Arm": arm, "MAE all": np.abs(p - yb).mean(),
                                 "MAE ALTER": np.abs(p[al] - yb[al]).mean(), "MAE non-ALTER": np.abs(p[~al] - yb[~al]).mean()})
            if regime == "november" and k == 5:      # gate: the frozen setup rebuilt from these blocks must match Part 3
                Xa = np.hstack([Sa, blocks["word_c"][0], blocks["word_d"][0]]); Xb = np.hstack([Sb, blocks["word_c"][1], blocks["word_d"][1]])
                p = F.to_days(F.lgb_q(PARAMS, 0.5, seed=42).fit(Xa, ya).predict(Xb))
                g = abs(np.abs(p - yb).mean() - ref("november", "MAE all").loc[42, 5]); log(f"char: gate vs Part 3 fold 5 seed 42 |diff| {g:.2e}"); assert g < 1e-6
            log(f"char: {regime} fold {k} ({time.time() - t0:.0f}s)")
    R = pd.DataFrame(rows); R.to_csv(f"{RES}/05_postfreeze_char_tfidf_by_seed.csv", index=False)
    ref_alter_sd = ref("november", "MAE ALTER").mean(1).std(ddof=1)
    out = []
    for arm in ARMS:
        for scope, col, m in [("All permits", "MAE all", MARGIN), ("ALTER permits", "MAE ALTER", 2 * ref_alter_sd)]:
            nn = R.query("Arm == @arm and Regime == 'november'").pivot_table(index="Seed", columns="Fold", values=col)
            na = R.query("Arm == @arm and Regime == 'asof'").pivot_table(index="Seed", columns="Fold", values=col)
            out.append({"Arm": arm, "Scope": scope, "CV MAE (November)": nn.to_numpy().mean(),
                        "Frozen text setup": ref("november", col).to_numpy().mean(),
                        **verdict(nn.to_numpy(), ref("november", col).to_numpy(), na.to_numpy(), ref("asof", col).to_numpy(), m)})
    S = pd.DataFrame(out); S.to_csv(f"{RES}/05_postfreeze_char_tfidf_summary.csv", index=False); print(S.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. separate LightGBM for ALTER permits
if WHAT in ("alter", "all"):
    rows = []
    for regime in ["november", "asof"]:
        for k, a, b in M.fold_frames(pool, WINDOWS, regime):
            t0 = time.time()
            aa, bb = a[M.is_alter(a["ApplicationTypeDescription"])], b[M.is_alter(b["ApplicationTypeDescription"])]
            fb = F.FeatureBuilder(NUM, CAT); Xa = fb.fit_transform(aa); Xb = fb.transform(bb)
            ya, yb = np.log1p(aa["y_days"].to_numpy(float)), bb["y_days"].to_numpy(float)
            for sd in SEEDS:
                p = F.to_days(F.lgb_q(PARAMS, 0.5, seed=sd).fit(Xa, ya).predict(Xb))
                rows.append({"Regime": regime, "Fold": k, "Seed": sd, "ALTER training permits": len(aa), "ALTER validation permits": len(bb),
                             "MAE ALTER (ALTER-only model)": np.abs(p - yb).mean()})
            log(f"alter: {regime} fold {k} ({time.time() - t0:.0f}s)")
    R = pd.DataFrame(rows).merge(REF[["Regime", "Fold", "Seed", "MAE ALTER"]].rename(columns={"MAE ALTER": "MAE ALTER (global frozen setup)"}),
                                 on=["Regime", "Fold", "Seed"])
    R.to_csv(f"{RES}/05_postfreeze_alter_model_by_seed.csv", index=False)
    pv = lambda reg, col: R.query("Regime == @reg").pivot_table(index="Seed", columns="Fold", values=col).to_numpy()
    m = 2 * ref("november", "MAE ALTER").mean(1).std(ddof=1)
    S = pd.DataFrame([{"Comparison": "ALTER-only LightGBM vs global frozen setup, scored on the same ALTER validation permits",
                       "CV MAE ALTER, ALTER-only model": pv("november", "MAE ALTER (ALTER-only model)").mean(),
                       "CV MAE ALTER, global model": pv("november", "MAE ALTER (global frozen setup)").mean(),
                       **verdict(pv("november", "MAE ALTER (ALTER-only model)"), pv("november", "MAE ALTER (global frozen setup)"),
                                 pv("asof", "MAE ALTER (ALTER-only model)"), pv("asof", "MAE ALTER (global frozen setup)"), m)}])
    S.to_csv(f"{RES}/05_postfreeze_alter_model_summary.csv", index=False); print(S.round(3).T.to_string())

# ---------------------------------------------------------------- 3. richer similar-permit lookup (baseline only)
if WHAT in ("knn", "all"):
    t0 = time.time()
    if "FolioNumber" not in hist.columns:
        raw = pd.read_csv(DATA_NOV, usecols=["PermitNumber", "FolioNumber"], dtype={"FolioNumber": str})
        raw["PermitNumber"] = pd.to_numeric(raw["PermitNumber"], errors="coerce")
        hist = hist.merge(raw.drop_duplicates("PermitNumber"), on="PermitNumber", how="left")
    hist = hist.assign(jurisdiction_code=PF.folio_jurisdiction(hist["FolioNumber"]))
    jmap = hist.set_index("PermitNumber")["jurisdiction_code"]
    tgt = pool.assign(jurisdiction_code=pool["PermitNumber"].map(jmap).fillna("na").to_numpy())
    EMB = TF.EmbeddingLookup(f"{DATA_DIR}/03_texts_to_embed.csv.gz", f"{DATA_DIR}/03_text_embeddings_minilm.npy")
    KR = PF.knn_rich(hist, tgt, text_embed=P4.embedding_text_fn(EMB), verbose=False)
    log(f"knn: rich lookup for {len(tgt):,} training-window permits ({time.time() - t0:.0f}s); jurisdiction codes: {hist['jurisdiction_code'].nunique()}")
    KE = pd.read_pickle(f"{DATA_DIR}/04_knn_det_embedding.pkl").set_index("PermitNumber")["knn_med_days"]
    pool2 = pool.assign(b_rich=KR["knn_med_days"].to_numpy(), b_emb=pool["PermitNumber"].map(KE).to_numpy())
    rows = []
    for regime in ["november", "asof"]:
        for k, a, b in M.fold_frames(pool2, WINDOWS, regime):
            y = b["y_days"].to_numpy(float); al = M.is_alter(b["ApplicationTypeDescription"]); med = a["y_days"].median()
            for col, name in [("b_emb", "Similar permits, embedding (frozen baseline)"), ("b_rich", "Similar permits, rich (embedding + value + codes + jurisdiction)")]:
                p = b[col].fillna(med).to_numpy()
                rows.append({"Regime": regime, "Fold": k, "Baseline": name, "MAE all": np.abs(p - y).mean(), "MAE ALTER": np.abs(p[al] - y[al]).mean()})
    R = pd.DataFrame(rows); R.to_csv(f"{RES}/05_postfreeze_rich_knn_by_fold.csv", index=False)
    out = []
    for scope, col in [("All permits", "MAE all"), ("ALTER permits", "MAE ALTER")]:
        pv = lambda reg, nm: R.query("Regime == @reg and Baseline.str.startswith(@nm)", engine="python").sort_values("Fold")[col].to_numpy()[None, :]
        n_r, n_e = pv("november", "Similar permits, rich"), pv("november", "Similar permits, embedding")
        out.append({"Scope": scope, "Rich lookup CV MAE": n_r.mean(), "Frozen embedding baseline CV MAE": n_e.mean(),
                    **verdict(n_r, n_e, pv("asof", "Similar permits, rich"), pv("asof", "Similar permits, embedding"), MARGIN)})
    S = pd.DataFrame(out); S.to_csv(f"{RES}/05_postfreeze_rich_knn_summary.csv", index=False); print(S.round(3).to_string(index=False))
log(f"05 post-freeze CV ({WHAT}) done in {(time.time() - T0) / 60:.1f} min")
