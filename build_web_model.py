"""Convert the frozen artifacts into the files the browser page loads."""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

BUNDLE, FB, CSV, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.makedirs(OUT, exist_ok=True)

INT_KEYS = {"split_feature", "left_child", "right_child"}


def parse_lgb(path):
    trees, cur = [], None
    for raw in open(path):
        line = raw.strip()
        if line.startswith("Tree="):
            if cur:
                trees.append(cur)
            cur = {}
            continue
        if cur is None or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key in INT_KEYS:
            cur[key] = [int(v) for v in value.split()]
        elif key in ("threshold", "leaf_value"):
            cur[key] = [float(v) for v in value.split()]
    if cur:
        trees.append(cur)
    return trees


def compact(trees):
    """Flat parallel arrays — smaller than nested objects and faster to walk.

    Nothing is rounded. LightGBM uses thresholds as small as 1e-35, and rounding those to a fixed
    number of decimals collapses them to zero, which silently changes which branch a row takes.
    Python's float repr round-trips exactly, so full precision costs only file size.
    """
    return [{"f": t["split_feature"], "t": t["threshold"],
             "l": t["left_child"], "r": t["right_child"],
             "v": t["leaf_value"]} for t in trees]


models = {}
for tag in ("10", "50", "90"):
    trees = compact(parse_lgb(f"{BUNDLE}/lgb_q{tag}.txt"))
    models[f"q{tag}"] = trees
    print(f"lgb_q{tag}: {len(trees)} trees, {sum(len(t['v']) for t in trees):,} leaves")

json.dump(models, open(f"{OUT}/models.json", "w"), separators=(",", ":"))
print(f"models.json  {os.path.getsize(f'{OUT}/models.json')/1e6:.2f} MB")

# ---------------------------------------------------------------- feature pipeline
spec = json.load(open(f"{FB}/feature_pipeline.json"))
for field in spec["text"]:
    comp = np.load(f"{FB}/svd_{field}.npy")          # float32, as exported
    # store transposed so a term lookup is one contiguous row; full precision, for the same
    # reason as the thresholds — these values feed splits whose thresholds are tiny
    spec["text"][field]["components_T"] = [[float(v) for v in row] for row in comp.T]
spec.pop("clean_comments_source", None)
spec.pop("add_text_columns_source", None)
json.dump(spec, open(f"{OUT}/pipeline.json", "w"), separators=(",", ":"))
print(f"pipeline.json  {os.path.getsize(f'{OUT}/pipeline.json')/1e6:.2f} MB")

# ---------------------------------------------------------------- readable labels
cols = ["ApplicationTypeCode", "ApplicationTypeDescription", "ProposedUseCode",
        "ProposedUseDescription", "PermitType", "ResidentialCommercial"]
cat_cols = [f"Category{i}" for i in range(1, 11)]
desc_cols = [f"CategoryDescription{i}" for i in range(1, 11)]
df = pd.read_csv(CSV, usecols=cols + cat_cols + desc_cols, low_memory=False,
                 dtype={c: str for c in cat_cols + ["ApplicationTypeCode", "ProposedUseCode"]})

def pairs(code_col, desc_col, frame=None):
    d = (frame if frame is not None else df)[[code_col, desc_col]].dropna()
    d = d[d[code_col].astype(str).str.strip() != ""]
    top = (d.groupby([code_col, desc_col]).size().reset_index(name="n")
             .sort_values("n", ascending=False).drop_duplicates(code_col))
    return {str(r[code_col]).strip(): str(r[desc_col]).strip() for _, r in top.iterrows()}

labels = {"ApplicationTypeCode": pairs("ApplicationTypeCode", "ApplicationTypeDescription"),
          "ProposedUseCode": pairs("ProposedUseCode", "ProposedUseDescription")}

code_desc = {}
for c, d in zip(cat_cols, desc_cols):
    code_desc.update(pairs(c, d))
labels["Category"] = code_desc

labels["PermitType"] = {k: k for k in sorted(df["PermitType"].dropna().astype(str).unique())}
labels["ResidentialCommercial"] = {"R": "Residential", "C": "Commercial"}

json.dump(labels, open(f"{OUT}/labels.json", "w"), separators=(",", ":"))
print(f"labels.json  {os.path.getsize(f'{OUT}/labels.json')/1e6:.3f} MB")
for k, v in labels.items():
    print(f"   {k:24s} {len(v):4d} labels   e.g. {list(v.items())[:2]}")
