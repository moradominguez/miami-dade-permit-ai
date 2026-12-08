"""Part 4, pre-test check 1b (CV inputs only; the test set is not scored).
Builds the deterministic similar-permit features (TF-IDF and sentence-embedding versions) and dumps the pieces needed
to compare platforms. Run from notebooks/ on each platform:
    python 04b_knn_deterministic.py OUT_DIR
Writes OUT_DIR/knn_det_tfidf.pkl, knn_det_embedding.pkl, components.npz and summary.json."""
import os, sys, json, time, hashlib, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import capstone_eval_lib as L, capstone_models_lib as M, capstone_text_flags as TF, capstone_part4_lib as P4

OUT = os.path.abspath(sys.argv[1]); os.makedirs(OUT, exist_ok=True)
WORK = os.path.abspath(os.environ.get("CAP_WORK", "..")); DATA_DIR = f"{WORK}/data"
DATA_NOV = os.environ.get("CAP_DATA_NOV", "../../miamidade_permit_data_9070608812524464777.csv")
ORIG_NB = os.environ.get("CAP_ORIG_NB", "../../CapstoneUpdated.ipynb")
assert L.sha256(DATA_NOV).startswith("c4468b42")
t0 = time.time()
P = M.load_project(DATA_NOV, ORIG_NB, DATA_DIR, verbose=False)
hist, nov = P["hist"], P["nov"]
S = {"python": sys.version.split()[0], "machine": platform.machine(), "versions": L.versions(("numpy", "pandas", "scikit-learn", "scipy"))}

# components of the ORIGINAL similarity space (to locate the platform dependence)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
pre = hist[hist["PermitIssuedDate"] < pd.Timestamp("2024-07-28")]
tf_orig = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=5000, sublinear_tf=True).fit(pre["PermitText"])
voc_orig = sorted(tf_orig.vocabulary_)
voc_det = P4.stable_vocabulary(pre["PermitText"])
S["vocab_original_sha"] = hashlib.sha256("\n".join(voc_orig).encode()).hexdigest()[:16]
S["vocab_stable_sha"] = hashlib.sha256("\n".join(voc_det).encode()).hexdigest()[:16]
S["vocab_original_vs_stable_differ"] = len(set(voc_orig) ^ set(voc_det))
Xp = tf_orig.transform(pre["PermitText"])
sample = nov.iloc[np.linspace(0, len(nov) - 1, 3000).astype(int)]
Xs = tf_orig.transform(sample["PermitText"])
z_rand = TruncatedSVD(32, random_state=L.RANDOM_STATE).fit(Xp).transform(Xs)
z_arp = TruncatedSVD(32, algorithm="arpack", random_state=L.RANDOM_STATE).fit(Xp).transform(Xs)
del Xp, Xs, tf_orig, pre
import gc; gc.collect()
np.savez(f"{OUT}/components.npz", z_rand=z_rand, z_arp=z_arp, vocab_orig=np.array(voc_orig), vocab_det=np.array(voc_det))
print(f"components saved ({time.time()-t0:.0f}s)", {k: S[k] for k in S if k.startswith("vocab")})

# deterministic similar-permit features
dg = {}
K = P4.knn_features_det(hist, nov, diag=dg); K.insert(0, "PermitNumber", nov["PermitNumber"].to_numpy())
K.to_pickle(f"{OUT}/knn_det_tfidf.pkl"); S["tfidf_value_hash"] = P4.value_hash(K); S["tfidf_ties"] = dict(dg)
del K
EMB = TF.EmbeddingLookup(f"{DATA_DIR}/03_texts_to_embed.csv.gz", f"{DATA_DIR}/03_text_embeddings_minilm.npy")
dg = {}
KE = P4.knn_features_det(hist, nov, text_embed=P4.embedding_text_fn(EMB), diag=dg)
KE.insert(0, "PermitNumber", nov["PermitNumber"].to_numpy())
KE.to_pickle(f"{OUT}/knn_det_embedding.pkl"); S["embedding_value_hash"] = P4.value_hash(KE); S["embedding_ties"] = dict(dg)
S["runtime_s"] = round(time.time() - t0)
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=2)
print(json.dumps(S, indent=2))
