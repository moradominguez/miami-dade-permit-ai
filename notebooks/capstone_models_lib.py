"""Part 2 helpers: project loading, leak-free extra features, quantile boosting, conformal ranges, risk.

Everything here is cross-validation only. Nothing scores the Oct-Dec 2025 test window.
"""
from __future__ import annotations

import json
import os
import tempfile
import time

import numpy as np
import pandas as pd

import capstone_eval_lib as L

QUANTILE_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)  # 19 levels, includes 0.1, 0.5, 0.9


# ------------------------------------------------------------------ loading (same code path as 01_evaluation)
_LAST_LOAD = {}


def load_project(data_nov, orig_nb, data_dir, verbose=True):
    """Rebuild the July cut, run the original notebook's setup cells unchanged, build the November-label cohort
    and the full prepared history (all 489,896 permits). Returns a dict of everything later steps need."""
    cut = os.path.join(data_dir, "july_cut.csv")
    if not os.path.exists(cut) or L.sha256(cut) != "70f925130e1945ac2f57dde81dabe6f696dd16698b175fba6973481e9f402197":
        L.make_july_cut(data_nov, cut)
    nb = json.load(open(orig_nb))
    src = {c.get("id"): "".join(c["source"]) for c in nb["cells"]}
    G = {"display": (print if verbose else (lambda *a, **k: None))}
    here = os.getcwd(); os.chdir(tempfile.mkdtemp(prefix="orig_outputs_"))
    try:
        for cid in ["61083483", "e8afd5dc"]:
            exec(src[cid], G)
        G["DATA_PATH"] = cut
        for cid in ["593e5541", "d056d173", "4a2a00f9", "d4a642c1", "c3926a7d"]:
            exec(src[cid], G)
        s = src["36884831"]; exec(s[: s.index('print(f"Target')], G)
        s = src["bd771500"]; exec(s[: s.index("rows, last_fold_resid")], G)
    finally:
        os.chdir(here)
    assert len(G["train"]) == 82_284 and len(G["cohort"]) == 98_124
    raw = pd.read_csv(data_nov, low_memory=False)
    hist = G["prepare"](raw); del raw                     # every permit in the November file, same preparation
    start = pd.Timestamp(G["COHORT_START"])
    nov = hist[hist["PermitIssuedDate"] >= start]
    nov = G["add_track_record"](nov, "contractor_key", "contractor", history_start=G["COHORT_START"])
    nov = nov[(nov["ApplicationDate"] >= start) & (nov["ApplicationDate"] <= pd.Timestamp(G["COHORT_END"]))]
    nov = nov.sort_values("ApplicationDate", kind="stable").reset_index(drop=True)
    nov["y_days"] = nov["approval_days"]
    nov["y_statutory"] = (nov["business_days"] > G["STATUTORY_BUSINESS_DAYS"]).astype(int)
    pool = nov[nov["ApplicationDate"] < pd.Timestamp(G["TEST_START"])].reset_index(drop=True)
    _LAST_LOAD["hist"] = hist                              # lets attach_derived() rebuild its cache if missing
    return {"G": G, "hist": hist, "nov": nov, "pool": pool, "train": G["train"], "FOLDS": G["FOLDS"],
            "WINDOWS": L.fold_windows(G["train"], G["FOLDS"])}


# ------------------------------------------------------------------ discipline / jurisdiction
def discipline(permit_type: pd.Series) -> pd.Series:
    """Trade, with the municipal 'M' prefix removed: MBLD->BLDG, MELE->ELEC, MMEC->MECH, MPLU->PLUM, MLPG->LPGX."""
    m = {"MBLD": "BLDG", "MELE": "ELEC", "MMEC": "MECH", "MPLU": "PLUM", "MLPG": "LPGX", "MMFP": "FIRE"}
    return permit_type.astype(str).replace(m)


def jurisdiction(permit_type: pd.Series) -> pd.Series:
    """Proxy: M-prefixed permit types are municipal; everything else is county."""
    return np.where(permit_type.astype(str).str.match(r"^M(BLD|ELE|MEC|PLU|LPG|MFP)$"), "Municipal", "County")


# ------------------------------------------------------------------ workload at filing time
def workload_features(hist: pd.DataFrame, target: pd.DataFrame, windows=(7, 30)) -> pd.DataFrame:
    """Counts in the `w` days BEFORE each target permit's filing date (filing day excluded), by discipline and by
    jurisdiction. Two kinds:
      filed_*  : permits FILED in the window (as listed in the file, i.e. ones that were eventually issued; at
                 filing time the county knows all filings, but this file only lists the issued ones, and it lists
                 fewer of them for recent windows - a mild look-ahead, kept only for comparison)
      issued_* : permits ISSUED in the window - fully observed at filing time, no look-ahead.
    No open-queue counts."""
    h = pd.DataFrame({"disc": discipline(hist["PermitType"]), "jur": jurisdiction(hist["PermitType"]),
                      "filed": hist["ApplicationDate"].values.astype("datetime64[D]"),
                      "issued": hist["PermitIssuedDate"].values.astype("datetime64[D]")})
    t = pd.DataFrame({"disc": discipline(target["PermitType"]), "jur": jurisdiction(target["PermitType"]),
                      "d": target["ApplicationDate"].values.astype("datetime64[D]")}, index=target.index)
    out = pd.DataFrame(index=target.index)
    for kind in ("filed", "issued"):
        for level in ("disc", "jur"):
            for g, tg in t.groupby(level):
                ev = np.sort(h.loc[h[level] == g, kind].to_numpy())
                d = tg["d"].to_numpy()
                for w in windows:
                    n = np.searchsorted(ev, d, side="left") - np.searchsorted(ev, d - np.timedelta64(w, "D"), side="left")
                    out.loc[tg.index, f"{kind}_{w}d_{level}"] = n
    return out.astype(float)


# ------------------------------------------------------------------ similar past permits (time-aware kNN)
def knn_features(hist: pd.DataFrame, target: pd.DataFrame, k=20, lookback_days=730, fit_before="2024-07-28",
                 n_svd=32, min_pool=5, verbose=True, text_embed=None):
    """For every target permit: the k most similar permits that were already ISSUED before the start of the
    target's filing week (so before its filing date), filed within `lookback_days`, in the same PermitType x
    ApplicationTypeCode group (falls back to PermitType alone if fewer than `min_pool` candidates).
    Similarity space (fitted only on permits issued before `fit_before`, i.e. before the cohort): TF-IDF of
    PermitText reduced to `n_svd` SVD components, plus standardized size/value fields.
    `text_embed`, if given, maps a frame to unit-length text vectors and replaces the TF-IDF/SVD text part.
    Returns knn_med_days (the baseline), knn_med_log, knn_p25_log, knn_p75_log, knn_mean_dist, knn_n."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    num = ["log_value", "value_missing", "log_sqft", "sqft_missing", "category_count", "has_master_permit"]
    pre = hist[hist["PermitIssuedDate"] < pd.Timestamp(fit_before)]
    if text_embed is None:
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=5000, sublinear_tf=True).fit(pre["PermitText"])
        svd = TruncatedSVD(n_svd, random_state=L.RANDOM_STATE).fit(tfidf.transform(pre["PermitText"]))
    sc = StandardScaler().fit(pre[num].fillna(pre[num].median()))
    med = pre[num].median()

    def embed(df):
        # text part: TF-IDF -> SVD (default), or a supplied frozen embedding (Part 3: sentence embeddings)
        a = text_embed(df) if text_embed is not None else svd.transform(tfidf.transform(df["PermitText"]))
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)          # unit text vector
        b = sc.transform(df[num].fillna(med)) * 0.35                                  # size/value, down-weighted
        return np.hstack([a, b]).astype(np.float32)

    # candidates: history rows that could ever be neighbours of a target row
    first = target["ApplicationDate"].min() - pd.Timedelta(days=lookback_days)
    H = hist[(hist["ApplicationDate"] >= first) & (hist["PermitIssuedDate"] < target["ApplicationDate"].max())].copy()
    H["_g"] = H["PermitType"].astype(str) + "|" + H["ApplicationTypeCode"].astype(str)
    HX = embed(H); Hy = H["approval_days"].to_numpy(float)
    Hiss = H["PermitIssuedDate"].values.astype("datetime64[D]"); Happ = H["ApplicationDate"].values.astype("datetime64[D]")
    Hg = H["_g"].to_numpy(); Hpt = H["PermitType"].astype(str).to_numpy()
    T = target.copy()
    T["_g"] = T["PermitType"].astype(str) + "|" + T["ApplicationTypeCode"].astype(str)
    TX = embed(T)
    week = T["ApplicationDate"].dt.to_period("W-SUN")
    res = np.full((len(T), 6), np.nan)
    tg, tpt = T["_g"].to_numpy(), T["PermitType"].astype(str).to_numpy()
    for wk, rows in pd.Series(np.arange(len(T))).groupby(week.to_numpy()):
        rows = rows.to_numpy()
        ws = np.datetime64(wk.start_time.date(), "D")                    # Monday of the filing week
        ok = (Hiss < ws) & (Happ >= ws - np.timedelta64(lookback_days, "D"))
        for g in np.unique(tg[rows]):
            q = rows[tg[rows] == g]
            cand = np.flatnonzero(ok & (Hg == g))
            if len(cand) < min_pool:
                cand = np.flatnonzero(ok & (Hpt == tpt[q[0]]))
            if len(cand) < min_pool:
                continue
            kk = min(k, len(cand))
            d2 = ((TX[q, None, :] - HX[None, cand, :]) ** 2).sum(-1) if len(cand) * len(q) < 2e5 else \
                (np.sum(TX[q] ** 2, 1)[:, None] + np.sum(HX[cand] ** 2, 1)[None, :] - 2 * TX[q] @ HX[cand].T)
            nn = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
            ys = Hy[cand][nn]
            dist = np.sqrt(np.maximum(np.take_along_axis(d2, nn, 1), 0))
            ly = np.log1p(ys)
            res[q] = np.column_stack([np.median(ys, 1), np.median(ly, 1), np.percentile(ly, 25, 1),
                                      np.percentile(ly, 75, 1), dist.mean(1), np.full(len(q), kk)])
    out = pd.DataFrame(res, index=target.index,
                       columns=["knn_med_days", "knn_med_log", "knn_p25_log", "knn_p75_log", "knn_mean_dist", "knn_n"])
    if verbose:
        print(f"kNN features for {len(T):,} permits from {len(H):,} candidates in {time.time() - t0:,.0f}s; "
              f"missing {out['knn_med_days'].isna().mean():.2%}")
    return out


# ------------------------------------------------------------------ fold data under a labelling regime
def fold_frames(pool, windows, regime):
    """Yield (k, train_frame, valid_frame) under one follow-up rule (see capstone_eval_lib)."""
    for k, (s, e) in enumerate(windows, 1):
        keep = L.regime_mask(pool, regime, e)
        a = pool[keep & (pool["ApplicationDate"] < s).to_numpy()]
        b = pool[keep & ((pool["ApplicationDate"] >= s) & (pool["ApplicationDate"] <= e)).to_numpy()]
        yield k, a, b


class PrepCache:
    """Fits the notebook's preprocessor once per (feature set, regime, fold) and caches the matrices, so tuning
    trials only pay for the model fit."""
    def __init__(self, make_prep, pool, windows):
        self.make_prep, self.pool, self.windows, self.cache = make_prep, pool, windows, {}

    def get(self, regime, numeric, categorical):
        key = (regime, tuple(numeric), tuple(categorical))
        if key not in self.cache:
            out = []
            for k, a, b in fold_frames(self.pool, self.windows, regime):
                prep = self.make_prep(numeric, categorical)
                Xa = prep.fit_transform(a); Xb = prep.transform(b)
                out.append((k, np.asarray(Xa, np.float32), np.asarray(Xb, np.float32),
                            a["y_days"].to_numpy(float), b["y_days"].to_numpy(float), a.index.to_numpy(), b.index.to_numpy()))
            self.cache[key] = out
        return self.cache[key]


# ------------------------------------------------------------------ conformal ranges (CQR on log1p days)
def cqr_scores(y, lo, hi):
    ly = np.log1p(y)
    return np.maximum(lo - ly, ly - hi)


def cqr_quantile(scores, coverage=0.8):
    s = np.sort(np.asarray(scores))
    n = len(s)
    return s[min(n - 1, int(np.ceil((n + 1) * coverage)) - 1)]


def coverage_table(y, lo_days, hi_days, groups=None, top=None):
    ok = (y >= lo_days) & (y <= hi_days)
    width = hi_days - lo_days
    rows = [{"Group": "All", "Permits": len(y), "Coverage (%)": 100 * ok.mean(), "Median width (days)": np.median(width)}]
    if groups is not None:
        g = pd.Series(groups)
        keep = g.value_counts().index[: top] if top else g.unique()
        for v in keep:
            m = (g == v).to_numpy()
            rows.append({"Group": v, "Permits": int(m.sum()), "Coverage (%)": 100 * ok[m].mean(),
                         "Median width (days)": np.median(width[m])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ risk from a quantile grid
def busday_threshold_days(app_dates, n=30, holidays=None):
    """Calendar days c such that (days > c) <=> (business days > n), using the notebook's busday_count rule."""
    a = pd.to_datetime(app_dates).values.astype("datetime64[D]")
    d = np.busday_offset(a, n, roll="forward", holidays=holidays)
    return (d - a).astype(int)


def risk_from_quantiles(qpred_log, levels, threshold_days):
    """P(days > threshold) from per-permit predicted quantiles of log1p(days) (rows sorted to remove crossing).
    Linear interpolation of the CDF between levels; outside the grid the tail mass is split evenly."""
    q = np.sort(qpred_log, axis=1)
    t = np.log1p(threshold_days)[:, None]
    lv = np.asarray(levels)
    below = (q <= t).sum(1)                         # number of predicted quantiles at or below the threshold
    F = np.empty(len(q))
    for i in range(len(q)):
        F[i] = np.interp(t[i, 0], q[i], lv, left=lv[0] / 2, right=1 - (1 - lv[-1]) / 2)
    return 1 - F


# ------------------------------------------------------------------ shared by Parts 3-4 (added Nov 17, after Part 2)
def make_tree_prep(numeric, categorical, codes="Category"):
    """The notebook's make_preprocessor(linear=False) with the column lists as arguments (dense output).
    02_models checked that it reproduces the original exactly for the October lists."""
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    parts = [("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), list(numeric)),
             ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                               ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20))]), list(categorical))]
    if codes:
        parts.append(("codes", CountVectorizer(binary=True, lowercase=False, token_pattern=r"\S+"), codes))
    return ColumnTransformer(parts, sparse_threshold=0.0)


def final_feature_lists(G):
    """Part 2 decision D4: the October features minus application_month."""
    return list(G["NUMERIC"]), [c for c in G["CATEGORICAL"] if c != "application_month"]


def load_lgb_params(res_dir):
    """Part 2 decision D5: best trimmed-sweep LightGBM settings (results/02_tuning_lightgbm.csv)."""
    d = pd.read_csv(os.path.join(res_dir, "02_tuning_lightgbm.csv"))
    b = d[d["state"] == "COMPLETE"].sort_values("value").iloc[0]
    cast = lambda v: int(v) if float(v).is_integer() else float(v)
    p = {c[7:]: cast(b[c]) for c in b.index if c.startswith("params_")}
    p["n_estimators"] = int(b["user_attrs_n_estimators"])
    return p


def lgb_quantile(params, alpha=0.5, seed=42):
    import lightgbm as lgb
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha, subsample_freq=1, n_jobs=2, verbose=-1,
                             random_state=seed, **params)


# Content hash of the verified 02_derived_features.pkl (built Nov 17 on Linux, Python 3.13.18, numpy 2.1.3, pandas 2.2.3,
# scikit-learn 1.6.1; it reproduces every Part 2/3 number). The pickle's bytes depend on the Python version, so the check uses
# the values. A rebuild on another platform (e.g. Python 3.10 on a Mac) gave different similar-permit values (17.7% of
# knn_med_days), so a mismatch stops the run unless CAP_ALLOW_UNVERIFIED_CACHE=1.
DERIVED_VALUE_HASH = 14872143648709967402


def frame_value_hash(df):
    return int(pd.util.hash_pandas_object(df, index=True).sum()) & 0xFFFFFFFFFFFFFFFF


def build_derived(hist, nov, data_dir, data_sha):
    """Build data/02_derived_features.pkl exactly as 02_models.ipynb section 2 does (workload + similar permits)."""
    import pickle, time
    t0 = time.time()
    D = pd.concat([workload_features(hist, nov), knn_features(hist, nov)], axis=1)
    D.insert(0, "PermitNumber", nov["PermitNumber"].to_numpy())
    pickle.dump({"data_sha": data_sha, "features": D}, open(os.path.join(data_dir, "02_derived_features.pkl"), "wb"))
    print(f"02_derived_features.pkl rebuilt in {time.time() - t0:,.0f}s")


def attach_derived(nov, data_dir, data_sha, hist=None):
    """Workload + similar-permit (TF-IDF) features computed in 02_models (data/02_derived_features.pkl).
    If the cache is missing or was built from another data file, it is rebuilt here (about 1 minute), using `hist`
    or, if not given, the history from the last load_project() call."""
    import pickle
    path = os.path.join(data_dir, "02_derived_features.pkl")
    if not os.path.exists(path) or pickle.load(open(path, "rb"))["data_sha"] != data_sha:
        hist = hist if hist is not None else _LAST_LOAD.get("hist")
        assert hist is not None, "02_derived_features.pkl missing: call load_project() first or pass hist="
        build_derived(hist, nov, data_dir, data_sha)
    d = pickle.load(open(path, "rb"))
    assert d["data_sha"] == data_sha
    h = frame_value_hash(d["features"])
    if h != DERIVED_VALUE_HASH:
        msg = (f"02_derived_features.pkl differs from the verified version (value hash {h}, expected {DERIVED_VALUE_HASH}). "
               "It was probably rebuilt on another platform, and results will not match PROGRESS.md. Restore the verified file "
               "(see README, 'Cache files') or set CAP_ALLOW_UNVERIFIED_CACHE=1 to continue anyway.")
        if os.environ.get("CAP_ALLOW_UNVERIFIED_CACHE") != "1":
            raise RuntimeError(msg)
        print("WARNING:", msg)
    D = d["features"]
    assert (D["PermitNumber"].to_numpy() == nov["PermitNumber"].to_numpy()).all()
    return pd.concat([nov, D.drop(columns="PermitNumber")], axis=1)


def is_alter(types):
    return pd.Series(types).astype(str).str.upper().str.startswith("ALTER").to_numpy()


def make_logger(path):
    def log(msg):
        line = f"{pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d %H:%M:%S}  {msg}"
        print(line)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log
