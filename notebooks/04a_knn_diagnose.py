"""Part 4, pre-test check 1a (CV only, test set not touched).
Rebuild 02_derived_features.pkl with the ORIGINAL code on the Parts 1-3 platform, check the verified value hash,
and diagnose why the Mac/Python 3.10 rebuild differed: ties and near-ties at the k-th neighbour boundary.
Run from notebooks/:  python 04a_knn_diagnose.py"""
import os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import capstone_eval_lib as L, capstone_models_lib as M

WORK = os.path.abspath(".."); DATA_DIR, RES = f"{WORK}/data", f"{WORK}/results"
DATA_NOV, ORIG_NB = "../../miamidade_permit_data_9070608812524464777.csv", "../../CapstoneUpdated.ipynb"
data_sha = L.sha256(DATA_NOV); assert data_sha.startswith("c4468b42")
t0 = time.time()
P = M.load_project(DATA_NOV, ORIG_NB, DATA_DIR, verbose=False)
hist, nov = P["hist"], P["nov"]
print(f"loaded in {time.time()-t0:.0f}s; nov {len(nov):,}")

# 1. original code, this platform
path = f"{DATA_DIR}/02_derived_features.pkl"
if not os.path.exists(path):
    M.build_derived(hist, nov, DATA_DIR, data_sha)
D = pickle.load(open(path, "rb"))["features"]
h = M.frame_value_hash(D)
print("value hash", h, "verified", M.DERIVED_VALUE_HASH, "MATCH" if h == M.DERIVED_VALUE_HASH else "DIFFERENT")
print("file sha256", L.sha256(path))

# 2. compare with the Mac rebuild
mac = pickle.load(open(f"{DATA_DIR}/_to_delete/02_derived_features_MAC_REBUILD_NOT_VERIFIED.pkl", "rb"))["features"]
cols = ["knn_med_days", "knn_med_log", "knn_p25_log", "knn_p75_log", "knn_mean_dist"]
diff = {c: float((~np.isclose(D[c].to_numpy(), mac[c].to_numpy(), rtol=0, atol=1e-9, equal_nan=True)).mean()) for c in cols}
wl = [c for c in D.columns if c.endswith(("_disc", "_jur"))]
print("share of permits differing, Mac vs Linux:", {k: round(100*v, 2) for k, v in diff.items()},
      "| workload columns identical:", bool((D[wl].to_numpy() == mac[wl].to_numpy()).all()))
dmed = ~np.isclose(D["knn_med_days"].to_numpy(), mac["knn_med_days"].to_numpy(), atol=1e-9, equal_nan=True)
ddist = ~np.isclose(D["knn_mean_dist"].to_numpy(), mac["knn_mean_dist"].to_numpy(), rtol=1e-4, atol=1e-6, equal_nan=True)
print(f"knn_med_days differs {dmed.mean():.2%}; mean distance differs by >1e-4 relative {ddist.mean():.2%} "
      f"(same distances but different neighbours => tie choice)")
np.save("/tmp/mac_med_differs.npy", dmed)
pd.DataFrame({"PermitNumber": nov["PermitNumber"], "differs": dmed}).to_csv("/tmp/mac_differs.csv", index=False)
print(f"done in {time.time()-t0:.0f}s")
