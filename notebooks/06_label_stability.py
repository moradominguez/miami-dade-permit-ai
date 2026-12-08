"""
Label stability across three observation windows of the same Miami-Dade export.

  JUL cut  issue dates <= 2026-07-27  (the August download, 139,595 rows)
  NOV cut  issue dates <= 2026-11-05  (the November download -- reproduced from the latest file)
  LATEST   issue dates <= 2026-11-18  (the current download, 492,295 rows)

Question: as the observation window extends, which permits enter the cohort, and how much does
the label distribution move? Permits that enter late are by construction the slow ones, so this
measures right-censoring directly instead of asserting it.

Both the JUL file and the LATEST file are read from disk; the NOV cut is produced by filtering
LATEST on issue date, which is exactly how rf_text_exp.py reproduced the November labels.
"""
import sys
import numpy as np
import pandas as pd

JUL_PATH, LATEST_PATH = sys.argv[1], sys.argv[2]
USE = ["PermitIssuedDate", "ApplicationDate", "PermitNumber", "ApplicationTypeDescription"]

def read(path):
    d = pd.read_csv(path, usecols=USE, low_memory=False)
    # the project's own convention: normalize both sides before subtracting (the August fix)
    d["iss"] = pd.to_datetime(d["PermitIssuedDate"], format="mixed", errors="coerce").dt.normalize()
    d["app"] = pd.to_datetime(d["ApplicationDate"], format="mixed", errors="coerce").dt.normalize()
    d["days"] = (d["iss"] - d["app"]).dt.days
    d["PermitNumber"] = d["PermitNumber"].astype(str)
    return d

jul = read(JUL_PATH)
latest = read(LATEST_PATH)
nov = latest[latest["iss"] <= pd.Timestamp("2026-11-05")].copy()

SNAPS = [("JUL  (<=2026-07-27)", jul), ("NOV  (<=2026-11-05)", nov), ("LATEST (<=2026-11-18)", latest)]

# ---------------------------------------------------------------- 1. do shared labels ever move?
print("=" * 78)
print("1. LABEL INTEGRITY -- permits present in both the July file and the latest file")
print("=" * 78)
m = jul[["PermitNumber", "app", "iss", "days"]].merge(
    latest[["PermitNumber", "app", "iss", "days"]], on="PermitNumber", suffixes=("_jul", "_new"))
print(f"permits in both files            : {len(m):,}")
print(f"application date changed         : {(m['app_jul'] != m['app_new']).sum():,}")
print(f"issue date changed               : {(m['iss_jul'] != m['iss_new']).sum():,}")
print(f"approval_days changed            : {(m['days_jul'] != m['days_new']).sum():,}")
if (m["days_jul"] != m["days_new"]).any():
    d = m[m["days_jul"] != m["days_new"]]
    print(f"  of those, mean shift           : {(d['days_new'] - d['days_jul']).mean():+.2f} days")
    print(d.head(10).to_string(index=False))
print("\n-> a count of 0 means the county does not revise dates retroactively; every difference\n"
      "   between snapshots is a permit ENTERING the cohort, never a label being rewritten.")

# ---------------------------------------------------------------- 2. cohort growth and label shift
def cohort_table(lo, hi, name):
    print("\n" + "=" * 78)
    print(f"2. COHORT: applications {lo} .. {hi}   ({name})")
    print("=" * 78)
    rows = []
    sets = {}
    for lbl, d in SNAPS:
        c = d[d["app"].between(lo, hi) & d["iss"].notna()]
        sets[lbl] = set(c["PermitNumber"])
        y = c["days"].to_numpy(float)
        rows.append({"snapshot": lbl, "n": len(c), "mean": y.mean(), "median": np.median(y),
                     "p90": np.percentile(y, 90), "p99": np.percentile(y, 99), "max": y.max(),
                     "share>30d": (y > 30).mean(), "share>180d": (y > 180).mean()})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    base_lbl, base = SNAPS[0][0], sets[SNAPS[0][0]]
    final_lbl, final = SNAPS[-1][0], sets[SNAPS[-1][0]]
    added = final - base
    print(f"\npermits added between {base_lbl.split()[0]} and {final_lbl.split()[0]}: "
          f"{len(added):,} (+{len(added)/len(base):.2%})")
    print(f"permits lost (should be 0)                : {len(base - final):,}")

    fin = SNAPS[-1][1]
    fin_c = fin[fin["app"].between(lo, hi) & fin["iss"].notna()]
    add = fin_c[fin_c["PermitNumber"].isin(added)]["days"].to_numpy(float)
    keep = fin_c[fin_c["PermitNumber"].isin(base)]["days"].to_numpy(float)
    if len(add):
        print(f"\nlabel of the LATE-ARRIVING permits vs the ones already there:")
        print(f"  already present ({len(keep):,}) : mean {keep.mean():7.2f}  median {np.median(keep):6.1f}  "
              f"p90 {np.percentile(keep,90):6.1f}")
        print(f"  arrived late    ({len(add):,}) : mean {add.mean():7.2f}  median {np.median(add):6.1f}  "
              f"p90 {np.percentile(add,90):6.1f}")
        print(f"  the late arrivals are {add.mean()/keep.mean():.1f}x slower on the mean, "
              f"{np.median(add)/np.median(keep):.1f}x on the median")
        print(f"  share of late arrivals over 180 days: {(add>180).mean():.1%} "
              f"(vs {(keep>180).mean():.1%} for the rest)")
    return t

t_test = cohort_table("2025-10-01", "2025-12-31", "the scored test window")
t_hold = cohort_table("2026-01-01", "2026-03-31", "the never-scored holdout")
t_train = cohort_table("2024-07-28", "2025-09-30", "the training pool")

# ---------------------------------------------------------------- 3. how far back does it bite?
print("\n" + "=" * 78)
print("3. TRUNCATION BY APPLICATION QUARTER -- cohort growth from JUL to LATEST")
print("=" * 78)
j = jul[jul["iss"].notna()].copy()
l = latest[latest["iss"].notna()].copy()
j["q"] = j["app"].dt.to_period("Q")
l["q"] = l["app"].dt.to_period("Q")
cj = j[j["app"] >= "2024-07-28"].groupby("q").agg(n_jul=("days", "size"), mean_jul=("days", "mean"))
cl = l[(l["app"] >= "2024-07-28") & (l["app"] <= "2026-07-27")].groupby("q").agg(
    n_new=("days", "size"), mean_new=("days", "mean"))
cmp = cj.join(cl, how="inner")
cmp["added"] = cmp["n_new"] - cmp["n_jul"]
cmp["pct_added"] = cmp["added"] / cmp["n_jul"]
cmp["mean_shift"] = cmp["mean_new"] - cmp["mean_jul"]
print(cmp.to_string(float_format=lambda v: f"{v:,.3f}"))
print("\n-> growth is near zero for old quarters and rises sharply for recent ones: that gradient\n"
      "   IS the censoring. A fold validating on a recent window is scored against a cohort that\n"
      "   is still missing its slowest members.")

out = "/home/claude/exp/truncation_three_snapshots.csv"
import os
os.makedirs("/home/claude/exp", exist_ok=True)
cmp.to_csv(out)
pd.concat([t_test.assign(cohort="test_2025Q4"), t_hold.assign(cohort="holdout_2026Q1"),
           t_train.assign(cohort="train_pool")]).to_csv("/home/claude/exp/label_stability_cohorts.csv", index=False)
print(f"\nwrote {out}")
print("wrote /home/claude/exp/label_stability_cohorts.csv")
