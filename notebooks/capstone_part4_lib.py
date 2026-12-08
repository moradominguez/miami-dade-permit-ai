"""Part 4 helpers (added Nov 18, 2026). Earlier modules are not changed.

knn_features_det: the similar-past-permit search of capstone_models_lib.knn_features made platform-independent.
Same neighbours rule (k=20 permits issued before the target's filing week, filed in the prior 730 days, same
PermitType x ApplicationTypeCode, fallback to PermitType), same similarity space definition, but every step that
depended on the CPU / BLAS / sort implementation is fixed:
  1. TF-IDF vocabulary: the 5,000 most frequent terms chosen by a stable sort on (document frequency desc, term),
     instead of TfidfVectorizer(max_features=5000), whose internal argsort is not stable when terms tie at the cutoff.
  2. SVD: TruncatedSVD(algorithm="arpack") (converged to the exact leading subspace; distances do not depend on the
     sign of components) instead of the randomized solver, which is not converged and amplifies rounding differences.
  3. Distances in float64, rounded to 1e-6, and ties at the k-th place broken by permit number (smallest first)
     instead of float32 distances and np.argpartition, whose choice among ties depends on the CPU's sort kernel.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import capstone_eval_lib as L

DIST_GRID = 1e-6


def stable_vocabulary(texts, ngram_range=(1, 2), min_df=10, max_features=5000):
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(ngram_range=ngram_range, min_df=min_df, binary=True).fit(texts)
    terms = cv.get_feature_names_out()
    df = np.asarray(cv.transform(texts).sum(0)).ravel()
    order = np.lexsort((terms, -df))[:max_features]          # by df desc, then term asc: fully determined
    return sorted(terms[order].tolist())


def knn_features_det(hist, target, k=20, lookback_days=730, fit_before="2024-07-28", n_svd=32, min_pool=5,
                     verbose=True, text_embed=None, diag=None):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    num = ["log_value", "value_missing", "log_sqft", "sqft_missing", "category_count", "has_master_permit"]
    pre = hist[hist["PermitIssuedDate"] < pd.Timestamp(fit_before)]
    if text_embed is None:
        vocab = stable_vocabulary(pre["PermitText"])
        tfidf = TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocab, sublinear_tf=True).fit(pre["PermitText"])
        svd = TruncatedSVD(n_svd, algorithm="arpack", random_state=L.RANDOM_STATE).fit(tfidf.transform(pre["PermitText"]))
    med = pre[num].median()
    sc = StandardScaler().fit(pre[num].fillna(med))

    def embed(df, chunk=20000):
        # float64 arithmetic, float32 storage (distances are recomputed in float64 block by block)
        out = []
        for i in range(0, len(df), chunk):
            d = df.iloc[i:i + chunk]
            a = np.asarray(text_embed(d), np.float64) if text_embed is not None else svd.transform(tfidf.transform(d["PermitText"]))
            a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
            b = sc.transform(d[num].fillna(med)) * 0.35
            out.append(np.hstack([a, b]).astype(np.float32))
        return np.vstack(out)

    first = target["ApplicationDate"].min() - pd.Timedelta(days=lookback_days)
    H = hist[(hist["ApplicationDate"] >= first) & (hist["PermitIssuedDate"] < target["ApplicationDate"].max())].copy()
    H["_g"] = H["PermitType"].astype(str) + "|" + H["ApplicationTypeCode"].astype(str)
    HX = embed(H); Hy = H["approval_days"].to_numpy(float)
    Hiss = H["PermitIssuedDate"].values.astype("datetime64[D]"); Happ = H["ApplicationDate"].values.astype("datetime64[D]")
    Hg = H["_g"].to_numpy(); Hpt = H["PermitType"].astype(str).to_numpy()
    Hrank = pd.Series(H["PermitNumber"].astype(str).to_numpy()).rank(method="first").to_numpy(np.int64)  # tie-break
    T = target.copy()
    T["_g"] = T["PermitType"].astype(str) + "|" + T["ApplicationTypeCode"].astype(str)
    TX = embed(T)
    week = T["ApplicationDate"].dt.to_period("W-SUN")
    res = np.full((len(T), 6), np.nan)
    tg, tpt = T["_g"].to_numpy(), T["PermitType"].astype(str).to_numpy()
    n_tie = n_tie_y = n_q = 0
    BIG = np.iinfo(np.int64).max
    for wk, rows in pd.Series(np.arange(len(T))).groupby(week.to_numpy()):
        rows = rows.to_numpy()
        ws = np.datetime64(wk.start_time.date(), "D")
        ok = (Hiss < ws) & (Happ >= ws - np.timedelta64(lookback_days, "D"))
        for g in np.unique(tg[rows]):
            q = rows[tg[rows] == g]
            cand = np.flatnonzero(ok & (Hg == g))
            if len(cand) < min_pool:
                cand = np.flatnonzero(ok & (Hpt == tpt[q[0]]))
            if len(cand) < min_pool:
                continue
            kk = min(k, len(cand))
            tq, hc = TX[q].astype(np.float64), HX[cand].astype(np.float64)
            d2 = np.sum(tq ** 2, 1)[:, None] + np.sum(hc ** 2, 1)[None, :] - 2 * tq @ hc.T
            d2i = np.rint(np.maximum(d2, 0) / DIST_GRID).astype(np.int64)
            kth = np.partition(d2i, kk - 1, axis=1)[:, kk - 1][:, None]
            r = Hrank[cand][None, :]
            key = np.where(d2i < kth, -1, np.where(d2i == kth, r, BIG))   # all strictly closer + ties by permit number
            nn = np.argpartition(key, kk - 1, axis=1)[:, :kk]
            if diag is not None and len(cand) > kk:                         # ties straddling the k-th place
                n_at = (d2i == kth).sum(1); n_lt = (d2i < kth).sum(1)
                straddle = (n_lt + n_at) > kk
                n_tie += int(straddle.sum()); n_q += len(q)
                ycand = Hy[cand]
                for i in np.flatnonzero(straddle):
                    n_tie_y += int(np.unique(ycand[d2i[i] == kth[i, 0]]).size > 1)
            elif diag is not None:
                n_q += len(q)
            ys = Hy[cand][nn]
            dist = np.sqrt(np.take_along_axis(d2i, nn, 1) * DIST_GRID)
            ly = np.log1p(ys)
            res[q] = np.column_stack([np.median(ys, 1), np.median(ly, 1), np.percentile(ly, 25, 1),
                                      np.percentile(ly, 75, 1), dist.mean(1), np.full(len(q), kk)])
    out = pd.DataFrame(res, index=target.index,
                       columns=["knn_med_days", "knn_med_log", "knn_p25_log", "knn_p75_log", "knn_mean_dist", "knn_n"])
    out = out.round(9)                       # removes last-bit float noise between platforms (seen: 1e-16 in log columns)
    out["knn_mean_dist"] = out["knn_mean_dist"].round(6)
    if diag is not None:
        diag.update({"queries": n_q, "tie_straddles_kth": n_tie, "tie_straddles_kth_with_different_days": n_tie_y})
    if verbose:
        print(f"deterministic kNN for {len(T):,} permits from {len(H):,} candidates in {time.time() - t0:,.0f}s; "
              f"missing {out['knn_med_days'].isna().mean():.2%}" + (f"; diag {diag}" if diag is not None else ""))
    return out


def value_hash(df):
    return int(pd.util.hash_pandas_object(df, index=True).sum()) & 0xFFFFFFFFFFFFFFFF


def embedding_text_fn(EMB):
    """Identical to 03_text.ipynb section 4 / 03_build_knn_embedding_cache.py."""
    def text_embed(df):
        v = np.hstack([EMB(df["DetailDescriptionComments"]), EMB(df["CategoryDescription"])]) / np.sqrt(2)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return text_embed
