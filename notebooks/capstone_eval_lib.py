"""Shared helpers for the November update (Parts 1-4).

Evaluation regimes. Each is ONE follow-up rule applied to BOTH the training labels and the validation labels
of every fold (and, in Part 4, of the test window):

  reported     July snapshot labels: permits issued by 2026-07-27. What the October write-up reports.
  november     November-download labels: permits issued by 2026-11-05. Fuller labels; every CV window then has
               at least 401 days of follow-up. The closest thing to "all permits" an issued-only file allows.
  asof         Snapshot-matched: for fold k, keep only permits issued by (last day of the validation window
               + 208 days). This copies the test window's own geometry (2025-12-31 + 208 d = 2026-07-27), so
               fold and test errors become comparable.
  complete208  Permits issued within 208 days of filing (the review's rule). Conditions on fast completion,
               so it measures a different, easier population. Diagnostic only.

Every metric in the project is conditional on the permit having been issued: withdrawn, denied, expired and
still-pending applications are not in the county's issued-permits file.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib import metadata

import numpy as np
import pandas as pd

RANDOM_STATE = 42
JULY_LAST = pd.Timestamp("2026-07-27")
HORIZON = 208
REGIMES = ("reported", "november", "asof", "complete208")
REGIME_LABEL = {
    "reported": "July labels (as reported)",
    "november": "November labels (fuller)",
    "asof": "Snapshot-matched (window end + 208 d)",
    "complete208": "Issued within 208 days (diagnostic)",
}


# ------------------------------------------------------------------ provenance
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def versions(pkgs=("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "matplotlib")):
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in pkgs:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def make_july_cut(src, dst):
    """Byte-for-byte copy of every record issued 2024-07-28 .. 2026-07-27 (same rule as the Nov 8 audit's
    make_july_cut.py). Returns (rows kept, rows total, sha256 of the cut)."""
    iss = pd.to_datetime(pd.read_csv(src, usecols=["PermitIssuedDate"], low_memory=False)["PermitIssuedDate"],
                         format="mixed", errors="coerce").dt.normalize()
    keep = ((iss >= "2024-07-28") & (iss <= JULY_LAST)).to_numpy()
    with open(src, "rb") as f:
        lines = f.read().split(b"\n")
    if lines[-1] == b"":
        lines = lines[:-1]
    header, body = lines[0], lines[1:]
    assert len(body) == len(keep), "one physical line per record is assumed"
    data = b"\n".join([header] + [l for l, k in zip(body, keep) if k]) + b"\n"
    with open(dst, "wb") as f:
        f.write(data)
    return int(keep.sum()), len(keep), hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ metrics
def reg_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ae = np.abs(e)
    ss = ((y - y.mean()) ** 2).sum()
    return {"Permits": len(y), "MAE": ae.mean(), "Median AE": np.median(ae), "RMSE": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ss if ss > 0 else np.nan, "Bias": e.mean(),
            "Within 7 days (%)": 100 * (ae <= 7).mean(), "Within 14 days (%)": 100 * (ae <= 14).mean(),
            "Within 30 days (%)": 100 * (ae <= 30).mean()}


# ------------------------------------------------------------------ regimes
def regime_mask(frame, regime, window_end):
    if regime == "reported":
        return (frame["PermitIssuedDate"] <= JULY_LAST).to_numpy()
    if regime == "november":
        return np.ones(len(frame), bool)
    if regime == "asof":
        return (frame["PermitIssuedDate"] <= window_end + pd.Timedelta(days=HORIZON)).to_numpy()
    if regime == "complete208":
        return (frame["y_days"] <= HORIZON).to_numpy()
    raise ValueError(regime)


def fold_windows(train, folds):
    """(start, end) application dates of each validation window, read from the notebook's own FOLDS."""
    out = []
    for _, va in folds:
        d = train["ApplicationDate"].iloc[va]
        out.append((d.min(), d.max()))
    return out


def fold_table(long, metric="MAE"):
    t = long.pivot_table(index=["Regime", "Model"], columns="Fold", values=metric, sort=False)
    t.columns = [f"Fold {c}" for c in t.columns]
    t["Mean of folds"] = t.mean(axis=1)
    t["Fold 1 - Fold 5"] = t["Fold 1"] - t["Fold 5"]
    f25 = t[[f"Fold {k}" for k in range(2, 6)]]
    t["Range, folds 2-5"] = f25.max(axis=1) - f25.min(axis=1)
    return t


# ------------------------------------------------------------------ week-block bootstrap
def week_block_bootstrap(pred, models, baseline, B=2000, seed=RANDOM_STATE, by_fold=True, level=0.95):
    """Percentile CIs from resampling whole application weeks (Monday-Sunday) with replacement.

    pred: long frame with columns Model, Fold (any constant if by_fold=False), ApplicationDate, y, pred; the same
          permits for every model. With by_fold=True weeks are resampled within each fold and the statistic is
          the mean of fold MAEs (the definition behind CV MAE 22.34). With by_fold=False (the Part 4 test window)
          the statistic is the pooled MAE.
    Returns one row per quantity: MAE of each model, and for each non-baseline model its MAE difference from the
    baseline and its % gain over it."""
    p = pred[pred["Model"].isin(list(models) + [baseline])].copy()
    if not by_fold:
        p["Fold"] = 0
    p["week"] = pd.to_datetime(p["ApplicationDate"]).dt.to_period("W-SUN").astype(str)
    p["ae"] = (p["pred"] - p["y"]).abs()
    sums = p.pivot_table(index=["Fold", "week"], columns="Model", values="ae", aggfunc="sum")
    n = p[p["Model"] == baseline].groupby(["Fold", "week"]).size().reindex(sums.index)
    check = p.groupby(["Model"]).size()
    assert check.nunique() == 1, f"models scored on different permits: {check.to_dict()}"
    folds = sums.index.get_level_values("Fold").to_numpy()
    groups = [np.flatnonzero(folds == k) for k in np.unique(folds)]
    S = {m: sums[m].to_numpy() for m in sums.columns}
    N = n.to_numpy(float)
    names = list(models) + [baseline]

    def stat(sets):
        return {m: np.mean([S[m][ix].sum() / N[ix].sum() for ix in sets]) for m in names}

    point = stat(groups)
    rng = np.random.default_rng(seed)
    draws = [stat([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(B)]
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    rows = []
    for m in names:
        v = np.array([d[m] for d in draws])
        rows.append({"Quantity": f"MAE: {m}", "Point": point[m], "CI low": np.percentile(v, lo),
                     "CI high": np.percentile(v, hi)})
    for m in models:
        diff = np.array([d[m] - d[baseline] for d in draws])
        gain = np.array([100 * (d[baseline] - d[m]) / d[baseline] for d in draws])
        rows.append({"Quantity": f"MAE difference: {m} minus {baseline}", "Point": point[m] - point[baseline],
                     "CI low": np.percentile(diff, lo), "CI high": np.percentile(diff, hi)})
        rows.append({"Quantity": f"% MAE gain of {m} over {baseline}",
                     "Point": 100 * (point[baseline] - point[m]) / point[baseline],
                     "CI low": np.percentile(gain, lo), "CI high": np.percentile(gain, hi)})
    out = pd.DataFrame(rows)
    out["B"], out["Weeks"] = B, len(N)
    return out


# ------------------------------------------------------------------ ledger
LEDGER_COLS = ["id", "quantity", "value", "unit", "source", "status", "part", "notes"]


def ledger_upsert(path, rows):
    new = pd.DataFrame(rows).reindex(columns=LEDGER_COLS)
    try:
        old = pd.read_csv(path)
        old = old[~old["id"].isin(new["id"])]
        new = pd.concat([old, new], ignore_index=True)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass
    new.to_csv(path, index=False)
    return new


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
