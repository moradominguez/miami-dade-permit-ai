"""Part 3 decision: does a sentence-embedding arm beat the same arm with TF-IDF?
Rule fixed in PROGRESS.md before the embedding run: use embeddings instead of TF-IDF only if the embedding arm is better
by more than the margin (2 x seed SD of LightGBM structured-only CV MAE, as in 03_text section 1) in at least 4 of 5 folds
(November labels, mean of the 3 LightGBM seeds per fold). Reads results/03_text_folds_by_seed.csv (written by 03_text.ipynb).
Run from the notebooks folder:  python 03b_embedding_vs_tfidf.py"""
import os
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
R = pd.read_csv(f"{RES}/03_text_folds_by_seed.csv")
FM = R.groupby(["Regime", "Model", "Text", "Arm", "Fold"])[["MAE all", "MAE ALTER"]].mean().reset_index()
sd = R.query("Regime == 'november' and Model == 'LightGBM' and Arm == 'Structured only'").groupby("Seed")["MAE all"].mean().std(ddof=1)
MARGIN = 2 * sd

rows = []
for model in ["LightGBM", "Ridge"]:
    arms = FM.query("Model == @model and Text == 'Sentence embedding'")["Arm"].unique()
    for arm in arms:
        r = {"Model": model, "Arm": arm, "Margin (days)": MARGIN}
        for regime, tag in [("november", "Nov"), ("asof", "Snap")]:
            for col, sc in [("MAE all", "all"), ("MAE ALTER", "ALTER")]:
                e = FM.query("Regime == @regime and Model == @model and Text == 'Sentence embedding' and Arm == @arm").sort_values("Fold")[col].to_numpy()
                t = FM.query("Regime == @regime and Model == @model and Text == 'TF-IDF' and Arm == @arm").sort_values("Fold")[col].to_numpy()
                d = e - t
                r[f"{tag} {sc}: TF-IDF MAE"] = t.mean()
                r[f"{tag} {sc}: embedding MAE"] = e.mean()
                r[f"{tag} {sc}: change (embedding - TF-IDF)"] = d.mean()
                r[f"{tag} {sc}: folds embedding better"] = int((d < 0).sum())
                r[f"{tag} {sc}: folds better by > margin"] = int((d < -MARGIN).sum())
                if tag == "Nov" and sc == "all":
                    r.update({f"Nov all fold {k + 1} change": v for k, v in enumerate(d)})
        r["Use embedding instead of TF-IDF (rule)"] = r["Nov all: folds better by > margin"] >= 4
        rows.append(r)

OUT = pd.DataFrame(rows)
OUT.to_csv(f"{RES}/03b_embedding_vs_tfidf.csv", index=False)

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capstone_eval_lib as L
led = [{"id": f"P3b.emb_vs_tfidf.{r['Model']}.{r['Arm']}".replace(" ", "_"),
        "quantity": f"Sentence embedding minus TF-IDF, CV MAE change, {r['Model']}, {r['Arm']} (November labels)",
        "value": round(float(r["Nov all: change (embedding - TF-IDF)"]), 3), "unit": "days",
        "source": "notebooks/03b_embedding_vs_tfidf.py; results/03b_embedding_vs_tfidf.csv", "status": "measured (CV)", "part": 3,
        "notes": (f"TF-IDF {r['Nov all: TF-IDF MAE']:.3f} vs embedding {r['Nov all: embedding MAE']:.3f}; folds better {r['Nov all: folds embedding better']}/5, "
                  f"by > margin {MARGIN:.3f}: {r['Nov all: folds better by > margin']}/5; ALTER {r['Nov ALTER: change (embedding - TF-IDF)']:+.3f}; "
                  f"snapshot-matched {r['Snap all: change (embedding - TF-IDF)']:+.3f}; use embedding (rule >= 4/5 by > margin): {r['Use embedding instead of TF-IDF (rule)']}")}
       for _, r in OUT.iterrows()]
L.ledger_upsert(f"{RES}/numbers_ledger.csv", led)
print(f"margin {MARGIN:.4f} days (seed SD {sd:.4f})")
print(OUT[["Model", "Arm", "Nov all: TF-IDF MAE", "Nov all: embedding MAE", "Nov all: change (embedding - TF-IDF)",
           "Nov all: folds embedding better", "Nov all: folds better by > margin", "Nov ALTER: change (embedding - TF-IDF)",
           "Snap all: change (embedding - TF-IDF)", "Use embedding instead of TF-IDF (rule)"]].round(3).to_string())
