"""The frozen Part 4 setup as code (Nov 18, 2026). One place that builds every model the test run uses, so the
CV check (04d) and the single test run (04_test_and_shap) cannot drift apart.

Point model   LightGBM q0.5 on log(1+days), tuned settings from results/02_tuning_lightgbm.csv (D5), seed 42.
Features      October structured set minus application_month (D4), tree preprocessor, plus TF-IDF -> 64-dim SVD of the
              comments and of the category descriptions, each fitted on the training rows only (Part 3).
Range         LightGBM q0.1 / q0.9 with the same settings and features, widened by the CQR-A correction on log(1+days).
Reference     Tuned RF regressor (depth 21, max_features 0.264, leaf 2, 200 trees) on the structured features (D5).
Risk flag     RF classifier, October settings (200 trees, depth 20, leaf 5), structured features without application_month (D7).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import capstone_models_lib as M
import capstone_text_flags as TF

SEED = 42
N_SVD = 64
TEXT_COLS = {"c": "T_comments", "d": "T_catdesc"}


def add_text_columns(df):
    df = df.copy()
    df["T_comments"] = TF.clean_comments(df["DetailDescriptionComments"])
    df["T_catdesc"] = df["CategoryDescription"].fillna("").astype(str).str.upper()
    return df


def rf_params(res_dir):
    t = pd.read_csv(os.path.join(res_dir, "02_tuning_rf.csv"))
    b = t[t["state"] == "COMPLETE"].sort_values("value").iloc[0]
    return {"depth": int(b["params_max_depth"]), "max_features": float(b["params_max_features"]),
            "leaf": int(b["params_min_samples_leaf"])}


class FeatureBuilder:
    """Fit on training rows, transform any rows. Columns: tree-preprocessed structured block, then 64 SVD components of
    comments ('svd_c_00'..), then 64 of category descriptions ('svd_d_00'..)."""
    def __init__(self, NUM, CAT):
        self.NUM, self.CAT = NUM, CAT

    def fit(self, a):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.prep = M.make_tree_prep(self.NUM, self.CAT).fit(a)
        self.text = {}
        for f, col in TEXT_COLS.items():
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=5000, sublinear_tf=True)
            Xa = v.fit_transform(a[col])
            k = min(N_SVD, Xa.shape[1] - 1)
            s = TruncatedSVD(k, random_state=42).fit(Xa)
            self.text[f] = (v, s)
        return self

    def structured(self, b):
        return np.asarray(self.prep.transform(b), np.float32)

    def transform(self, b):
        blocks = [self.structured(b)]
        for f, col in TEXT_COLS.items():
            v, s = self.text[f]
            blocks.append(s.transform(v.transform(b[col])).astype(np.float32))
        return np.hstack(blocks)

    def fit_transform(self, a):
        """Exactly Part 3's build_blocks: fit_transform of the preprocessor, TF-IDF and SVD on the training rows."""
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.prep = M.make_tree_prep(self.NUM, self.CAT)
        blocks = [np.asarray(self.prep.fit_transform(a), np.float32)]
        self.text = {}
        for f, col in TEXT_COLS.items():
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=5000, sublinear_tf=True)
            Xa = v.fit_transform(a[col])
            k = min(N_SVD, Xa.shape[1] - 1)
            s = TruncatedSVD(k, random_state=42)
            blocks.append(s.fit_transform(Xa).astype(np.float32))
            self.text[f] = (v, s)
        return np.hstack(blocks)

    def feature_names(self):
        names = []
        for name, trans, cols in self.prep.transformers_:
            if name == "num":
                names += list(cols)
            elif name == "cat":
                names += list(trans.named_steps["onehot"].get_feature_names_out(cols))
            elif name == "codes":
                names += [f"Category_{t}" for t in trans.get_feature_names_out()]
        for f in TEXT_COLS:
            names += [f"svd_{f}_{i:02d}" for i in range(self.text[f][1].n_components)]
        return names

    def field_of(self):
        """Field of every column: one-hot columns summed per field, Category codes as one field, the 64 comment
        components as 'comment text' and the 64 category components as 'category text'."""
        f = fields_of_prep(self.prep)
        f += ["comment text"] * self.text["c"][1].n_components + ["category text"] * self.text["d"][1].n_components
        return np.array(f)


def fields_of_prep(prep):
    fields = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            fields += list(cols)
        elif name == "cat":
            for o in trans.named_steps["onehot"].get_feature_names_out(cols):
                fields.append(next(c for c in sorted(cols, key=len, reverse=True) if o.startswith(c + "_")))
        elif name == "codes":
            fields += ["Category codes"] * len(trans.get_feature_names_out())
    return fields


FIELD_LABEL = {   # readable names for the report
    "log_value": "Estimated value", "value_missing": "Value missing", "log_sqft": "Square footage", "sqft_missing": "Sq. ft. missing",
    "log_units": "Units", "StructureFloors": "Floors", "category_count": "Number of categories", "text_len": "Description length",
    "comments_missing": "Comment missing", "has_master_permit": "Has master permit",
    "contractor_mean_log_days": "Contractor's past processing time", "contractor_log_n_prior": "Contractor's past permits",
    "contractor_new": "New contractor", "PermitType": "Permit type (trade)", "ResidentialCommercial": "Residential / commercial",
    "ApplicationTypeCode": "Application type", "ProposedUseCode": "Proposed use", "PrimaryCategory": "Primary category",
    "application_dayofweek": "Filing weekday", "Category codes": "Category codes", "comment text": "Comment text", "category text": "Category text"}


def value_label(row, field):
    """'<field> = <the permit's actual value>' in original units."""
    lab = FIELD_LABEL.get(field, field)
    def num(v, fmt="{:,.0f}"):
        return "missing" if pd.isna(v) else fmt.format(v)
    v = {"log_value": lambda: "$" + num(row.get("EstimatedValue")), "log_sqft": lambda: num(row.get("SquareFootage")),
         "log_units": lambda: num(row.get("StructureUnits")), "StructureFloors": lambda: num(row.get("StructureFloors")),
         "contractor_mean_log_days": lambda: f"~{np.expm1(row['contractor_mean_log_days']):.0f} days typical",
         "contractor_log_n_prior": lambda: f"{np.expm1(row['contractor_log_n_prior']):.0f} earlier permits",
         "Category codes": lambda: str(row.get("Category", "")) or "none",
         "comment text": lambda: f'"{row.get("T_comments", "")}"' if row.get("T_comments", "") else "(empty)",
         "category text": lambda: f'"{str(row.get("CategoryDescription", "")).replace(chr(92) + ",", ",")[:40]}"'}.get(field)
    if v is not None:
        return f"{lab} = {v()}"
    val = row.get(field)
    if field in ("value_missing", "sqft_missing", "comments_missing", "has_master_permit", "contractor_new"):
        val = "yes" if val == 1 else "no"
    elif field == "application_dayofweek":
        val = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][int(val)] if str(val).isdigit() else val
    elif field == "text_len":
        val = f"{int(val)} characters"
    return f"{lab} = {val}"


def lgb_q(params, alpha, seed=SEED):
    return M.lgb_quantile(params, alpha=alpha, seed=seed)


def rf_reg(p, seed=SEED, n=200):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=n, max_depth=p["depth"], min_samples_leaf=p["leaf"],
                                 max_features=p["max_features"], n_jobs=-1, random_state=seed)


def risk_clf(NUM, CAT_no_month, seed=SEED):
    """02b_classifier_month.ipynb's clf(NO_MONTH, seed): the October forest_clf(20) without application_month."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    return Pipeline([("prep", M.make_tree_prep(NUM, CAT_no_month)),
                     ("model", RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=5, n_jobs=-1, random_state=seed))])


to_days = lambda z: np.clip(np.expm1(z), 0, None)
