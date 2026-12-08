"""Post-freeze exploration helpers (Nov 19, 2026). CV only; nothing here touches the test window, the Jan-Mar 2026
holdout, the frozen model or its artifacts.

knn_rich: the deterministic similar-permit lookup of capstone_part4_lib.knn_features_det with a richer similarity:
  description embedding (unit vector, weight 1) + estimated value (log_value and value_missing, standardized, x0.35, as in
  the current lookup) + category codes (binary bag, row-normalized, x0.5) + jurisdiction (municipality code = first two
  digits of FolioNumber, one-hot, x0.5).  Same neighbour rule (k = 20, issued before the filing week, filed within 730
  days, same PermitType x ApplicationTypeCode with fallback), same tie-break by permit number. Weights fixed before any
  result was seen.
"""
import inspect
import textwrap

import numpy as np
import pandas as pd

import capstone_part4_lib as P4


def folio_jurisdiction(folio):
    s = folio.astype(str).str.replace(r"\D", "", regex=True).str[:2]
    return s.where(s.str.len() == 2, "na")


_src = inspect.getsource(P4.knn_features_det)
_src = _src.replace("def knn_features_det(", "def knn_rich(", 1)
_src = _src.replace('num = ["log_value", "value_missing", "log_sqft", "sqft_missing", "category_count", "has_master_permit"]',
                    'num = ["log_value", "value_missing"]')
_old_fit = "    sc = StandardScaler().fit(pre[num].fillna(med))\n"
assert _old_fit in _src
_src = _src.replace(_old_fit, _old_fit
    + '    from sklearn.feature_extraction.text import CountVectorizer\n'
    + '    cv_codes = CountVectorizer(binary=True, lowercase=False, token_pattern=r"\\S+").fit(pre["Category"].fillna("").astype(str))\n'
    + '    jur_levels = np.array(sorted(pre["jurisdiction_code"].unique()))\n')
_old_emb = "            out.append(np.hstack([a, b]).astype(np.float32))"
assert _old_emb in _src
_src = _src.replace(_old_emb,
    '            c = cv_codes.transform(d["Category"].fillna("").astype(str)).toarray().astype(np.float64)\n'
    '            c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9) * 0.5\n'
    '            j = (d["jurisdiction_code"].to_numpy()[:, None] == jur_levels[None, :]).astype(np.float64) * 0.5\n'
    '            out.append(np.hstack([a, b, c, j]).astype(np.float32))')
_ns = dict(P4.__dict__)
exec(compile(_src, "<knn_rich>", "exec"), _ns)
knn_rich = _ns["knn_rich"]
