"""Regex keyword flags for permit comments (Part 3) and the labelled-sample design used to check them."""
import numpy as np
import pandas as pd

SPECIFIED = {   # the four flags as written in the brief
    "AFTER_THE_FACT": r"AFTER[\s\-]*THE[\s\-]*FACT",
    "REVISION": r"\bREVISION",
    "STRUCTURAL": r"STRUCTURAL",
    "DEMO": r"\bDEMO",
}
BROADENED = {   # after reading the data: the county writes after-the-fact work as "legalize"/"ATF"
    "AFTER_THE_FACT": r"AFTER[\s\-]*THE[\s\-]*FACT|\bATF\b|LEGALI[ZS]",
    "REVISION": r"\bREVIS|\bREV\b",
    "STRUCTURAL": r"STRUCT|\bBEAMS?\b|\bCOLUMNS?\b|\bSLAB\b|FOOTING|JOIST|TRUSS|LINTEL",
    "DEMO": r"\bDEMO|DEMOLI",
}
NEAR = {        # broad cues used only to draw informative near-misses for labelling
    "AFTER_THE_FACT": r"FACT|\bATF\b|WITHOUT (A )?PERMIT|LEGALI[ZS]|UNPERMITTED|VIOLATION|EXISTING",
    "REVISION": r"REVIS|\bREV\b|AMEND|CHANGE OF|MODIF",
    "STRUCTURAL": r"STRUCT|BEAM|COLUMN|SLAB|FOOTING|JOIST|TRUSS|LINTEL|RETROFIT|WALL",
    "DEMO": r"DEMO|REMOV|TEAR|WRECK|RAZE",
}


def clean_comments(s):
    return (s.fillna("").astype(str).str.replace(r"\\,", ",", regex=True).str.replace(r"\s+", " ", regex=True)
            .str.strip().str.upper())


def flags(comments, patterns):
    c = clean_comments(comments)
    return pd.DataFrame({f"flag_{k.lower()}": c.str.contains(p, regex=True).astype(int).to_numpy() for k, p in patterns.items()},
                        index=comments.index)


def draw_label_sample(pool, seed=42, per=25, n_random=20):
    """Per flag: up to `per` specified-regex hits and `per` near-misses (broad cue, no specified hit); plus random
    comments. Every sampled comment is later labelled on all four concepts."""
    c = clean_comments(pool["DetailDescriptionComments"])
    rng = np.random.default_rng(seed)
    taken, rows = set(), []
    def take(idx, k, stratum):
        idx = [i for i in idx if i not in taken]
        for i in rng.choice(idx, size=min(k, len(idx)), replace=False):
            taken.add(int(i)); rows.append({"row": int(i), "stratum": stratum})
    for f in SPECIFIED:
        hit = c.str.contains(SPECIFIED[f], regex=True).to_numpy()
        near = c.str.contains(NEAR[f], regex=True).to_numpy() & ~hit
        n_hit = min(per, int(hit.sum()))
        take(np.flatnonzero(hit), n_hit, f"{f}: specified hit")
        take(np.flatnonzero(near), 2 * per - n_hit, f"{f}: near miss")
    take(np.flatnonzero((c != "").to_numpy()), n_random, "random")
    S = pd.DataFrame(rows)
    S["PermitNumber"] = pool["PermitNumber"].to_numpy()[S["row"]]
    S["comment"] = c.to_numpy()[S["row"]]
    S.insert(0, "i", range(len(S)))
    return S


def export_clean(s):
    """Exactly the cleaning used to export data/03_texts_to_embed.csv.gz (case kept); the key for embedding lookup."""
    return (s.fillna("").astype(str).str.replace(r"\\,", ",", regex=True).str.replace(r"\s+", " ", regex=True).str.strip())


class EmbeddingLookup:
    """Frozen sentence embeddings (all-MiniLM-L6-v2, computed once in Colab) looked up by exact cleaned text.
    Empty text -> zero vector."""
    def __init__(self, texts_csv, npy):
        import numpy as np
        t = pd.read_csv(texts_csv, keep_default_na=False)["text"].astype(str)
        self.E = np.load(npy).astype("float32")
        assert len(t) == len(self.E), (len(t), self.E.shape)
        self.index = pd.Series(np.arange(len(t)), index=t.to_numpy())
        self.dim = self.E.shape[1]

    def __call__(self, raw):
        import numpy as np
        key = export_clean(raw)
        pos = self.index.reindex(key.to_numpy()).to_numpy()
        out = np.zeros((len(key), self.dim), "float32")
        ok = ~pd.isna(pos)
        out[ok] = self.E[pos[ok].astype(int)]
        miss = int(((key != "") & ~ok).sum())
        if miss:
            raise KeyError(f"{miss} non-empty texts have no embedding")
        return out
