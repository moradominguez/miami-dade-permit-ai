"""Build data/03_knn_embedding.pkl exactly as 03_text.ipynb section 4 does, in a fresh process.
Use this if the cache is missing: building it inside a full 03_text kernel ran out of memory on an 8 GB machine (Nov 17).
Run from the notebooks folder:  python 03_build_knn_embedding_cache.py   (about 5 minutes on 2 CPUs)"""
import os, sys, time
WORK = os.path.abspath(os.environ.get("CAP_WORK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
os.chdir(f"{WORK}/notebooks"); sys.path.insert(0, f"{WORK}/notebooks")
import numpy as np, pandas as pd
import capstone_eval_lib as L, capstone_models_lib as M, capstone_text_flags as TF
DATA_NOV = os.environ.get("CAP_DATA_NOV", "../../miamidade_permit_data_9070608812524464777.csv"); ORIG_NB = os.environ.get("CAP_ORIG_NB", "../../CapstoneUpdated.ipynb"); DATA_DIR = f"{WORK}/data"
data_sha = L.sha256(DATA_NOV); assert data_sha == "c4468b42bf9b10437ae8768b56ad1cf36a28588d6ec8c563e2e39c20bac61224"
P = M.load_project(DATA_NOV, ORIG_NB, DATA_DIR, verbose=False)
hist = P["hist"]; nov = M.attach_derived(P["nov"], DATA_DIR, data_sha)
EMB = TF.EmbeddingLookup(f"{DATA_DIR}/03_texts_to_embed.csv.gz", f"{DATA_DIR}/03_text_embeddings_minilm.npy")
def text_embed(df):  # identical to 03_text.ipynb section 4
    v = np.hstack([EMB(df["DetailDescriptionComments"]), EMB(df["CategoryDescription"])]) / np.sqrt(2)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
KE = M.knn_features(hist, nov, text_embed=text_embed)
KE.insert(0, "PermitNumber", nov["PermitNumber"].to_numpy()); KE.to_pickle(f"{DATA_DIR}/03_knn_embedding.pkl")
print("saved", KE.shape)
print('value hash', M.frame_value_hash(KE), '(verified Nov 17 copy: 6240056269340673609)')
