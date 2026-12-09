"""E7 table: contrast the v5 cold split with the strict cluster70 split.

Reads (after the server runs):
  _analysis/server/cluster70_metrics.csv   -- sweep at alpha=1 on cluster_cold_70
  _analysis/server/cluster70_profile.csv   -- profile response_only (+ESM) on the same splits
  _analysis/server/cluster_diag_cold7.csv  -- split diagnostics
  _analysis/server/metrics/...v5...        -- v5 reference
  _analysis/server/profile_m2or_long.csv   -- v5 profile reference
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

S = os.path.join("_analysis", "server")
C70 = os.path.join(S, "cluster70_metrics.csv")
P70 = os.path.join(S, "cluster70_profile.csv")
D70 = os.path.join(S, "cluster_diag_cold7.csv")
V5 = os.path.join(S, "metrics", "metrics_m2or_inductive_molecule_v5_q99greedy_chemberta_nodedial.csv")
P5 = os.path.join(S, "profile_m2or_long.csv")


def per_fold(df, metric="AUROC", seed_col="seed"):
    return df.groupby("fold")[metric].mean().sort_index()


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = d.mean() / se if se > 0 else np.nan
    return d.mean(), 2 * stats.t.sf(abs(t), len(d) - 1), stats.t.ppf(0.975, len(d) - 1) * se


def methods_from_sweep(path):
    s = pd.read_csv(path)
    s = s[(s.status == "ok") & (s.arm.isin(["boost_full", "gate"]))]
    out = {"XGBoost-base": per_fold(s[s.arm == "boost_full"])}
    for combo, name in [("cls+mol", "OlfaGraph reduced"), ("cls+prot+mol", "OlfaGraph full")]:
        q = s[(s.arm == "gate") & (np.isclose(s.alpha, 1.0)) & (s.combo == combo)]
        out[name] = per_fold(q)
    return out, s


def methods_from_profile(path, regime):
    p = pd.read_csv(path)
    p = p[p.regime == regime]
    out = {}
    for v, name in [("profile_all_nomask", "profile response_only"),
                    ("profile_all_nomask_esm", "profile response_only+ESM")]:
        q = p[p.variant == v]
        if not q.empty:
            out[name] = per_fold(q)
    return out


def table(sweep_path, profile_path, regime, label, diag_row=None):
    sm, s = methods_from_sweep(sweep_path)
    pm = methods_from_profile(profile_path, regime) if os.path.exists(profile_path) else {}
    allm = {**sm, **pm}
    base = allm["XGBoost-base"]
    graph = allm.get("OlfaGraph full")
    print(f"\n===== {label} =====")
    if diag_row is not None:
        print(f"  test: {diag_row['n_test_mols']:.0f} mol, {diag_row['n_test_rows']:.0f} rows, "
              f"prevalence {diag_row['test_pos_rate']:.3f}, median maxT {diag_row['median_max_tanimoto']:.2f}, "
              f"max maxT {diag_row['max_tanimoto_test_train']:.2f}")
    hdr = f"{'method':26s} {'AUROC':>7s} {'d/base':>8s} {'p':>6s} {'d/graph':>8s} {'p':>6s} {'AUPRC':>7s} {'MCC':>7s} {'F1':>7s}"
    print(hdr)
    rows = []
    for name, v in allm.items():
        if name not in sm:
            # profile rows: read metrics from the profile file directly
            pass
        d1, p1, _ = paired(v.values, base.values)
        if graph is not None and name != "OlfaGraph full":
            d2, p2, _ = paired(v.values, graph.values)
        else:
            d2, p2 = 0.0, np.nan
        # AUPRC/MCC/F1: only for sweep rows; profile CSV has them per seed, average per fold
        rows.append((name, v.mean(), d1, p1, d2, p2))
        print(f"{name:26s} {v.mean():7.4f} {d1:+8.4f} {p1:6.3f} {d2:+8.4f} {p2:6.3f}")
    return rows


if __name__ == "__main__":
    diag = pd.read_csv(D70)
    d70 = diag.groupby("seed").mean(numeric_only=True).mean()
    d70["n_test_mols"] = diag["n_test_mols"].mean()
    d70["n_test_rows"] = diag["n_test_rows"].mean()
    d70["test_pos_rate"] = diag["test_pos_rate"].mean()
    d70["median_max_tanimoto"] = diag["median_max_tanimoto"].mean()
    d70["max_tanimoto_test_train"] = diag["max_tanimoto_test_train"].max()

    print("cluster70 split diagnostics (mean over 5 splits):")
    print(diag[["seed", "n_test_mols", "n_test_rows", "n_test_pos", "test_pos_rate",
                "n_val_mols", "n_train_mols", "median_max_tanimoto", "max_tanimoto_test_train"]]
          .round(3).to_string(index=False))

    table(V5, P5, "cold", "M2OR cold, v5 (reference)")
    table(C70, P70, "cluster70", "M2OR cold, cluster70 (strict, maxT<0.7)", d70)
