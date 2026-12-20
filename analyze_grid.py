#!/usr/bin/env python3
"""analyze_grid.py -- Phase 3 analysis and the pre-registered decision rule.

Reads the finalist grid CSV(s) written by reseed_hp_finalists.py and produces
the tables listed in HP_COMPARISON_PLAN.md section 8, plus an explicit
evaluation of the decision rule from that section:

    1. same sign of (EUC - MSE) at *every* config      -> no interaction
    2. median paired difference > pooled seed sigma
    3. effect > pre-registered minimum meaningful difference (--mmd)

If (1) fails the verdict is "config-dependent": report both rows, claim no
winner.

Usage (project root):
    python analyze_grid.py
    python analyze_grid.py models/hp_tuning/grid_benchmark.csv models/hp_tuning/grid_disch.csv
    python analyze_grid.py --mmd 0.01 --md models/hp_tuning/grid_report.md

Conventions
    * diff = euclidean - mse, oriented so that POSITIVE means the Euclidean arm
      is better; RMSE/MSE/MAE are sign-flipped automatically.
    * cells are keyed by (tuned arm, trial number), never by the `config`
      column: reseed_hp_finalists.py numbers configs 1..n per invocation, so
      `config` collides across studies.
    * with n=5 seeds the two-sided Wilcoxon floor is p = 2/2**5 = 0.0625, so no
      single row can reach p<0.05 however large the effect. The p-values are
      read against that floor, not against 0.05.
    * scipy is optional: without it the Wilcoxon column is "-" and only the
      exact sign test is reported.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from math import comb

import numpy as np
import pandas as pd

DEFAULT_CSVS = [
    os.path.join("models", "hp_tuning", "grid_benchmark.csv"),
    os.path.join("models", "hp_tuning", "grid_disch.csv"),
]

# 95% two-sided t quantiles, df -> t
T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
    14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
    20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}

LOWER_IS_BETTER = ("RMSE", "MSE", "MAE")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def base_metric(metric: str) -> str:
    return re.split(r"[_ ]", metric.strip())[0].upper()


def t975(df: int) -> float:
    return T975.get(df, 1.96)


def sign_of(metric: str) -> float:
    """+1 if larger is better, -1 if smaller is better."""
    return -1.0 if base_metric(metric) in LOWER_IS_BETTER else 1.0


def num(x, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:.{nd}f}"


def snum(x, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:+.{nd}f}"


def render(header, rows, indent: str = "") -> str:
    """Fixed-width, left-aligned table (keeps headers and values aligned)."""
    rows = [[str(c) for c in r] for r in rows]
    header = [str(h) for h in header]
    widths = [max(len(str(c)) for c in col) for col in zip(*([header] + rows))]
    out = [indent + "  ".join(c.ljust(w) for c, w in zip(header, widths)),
           indent + "  ".join("-" * w for w in widths)]
    out += [indent + "  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    return "\n".join(out)


def label_cells(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tuned"] = np.where(out["study"].astype(str).str.endswith("_euclidean"),
                            "euclidean", "mse")
    out["cell"] = np.where(out["tuned"] == "euclidean", "C_EUC", "C_MSE")
    out["cell"] = out["cell"] + " (t" + out["trial_number"].astype(str) + ")"
    out["scenario"] = out["scenario"].astype(str)
    return out


def oriented(df: pd.DataFrame, metric: str) -> pd.Series:
    return df[metric].astype(float) * sign_of(metric)


def wilcoxon_p(diffs) -> float:
    d = np.asarray(diffs, float)
    d = d[~np.isnan(d)]
    if len(d) < 2 or np.allclose(d, 0.0):
        return float("nan")
    try:
        from scipy.stats import wilcoxon
        with np.errstate(all="ignore"):
            return float(wilcoxon(d, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def sign_test_p(diffs) -> float:
    """Exact two-sided binomial sign test."""
    d = np.asarray(diffs, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0:
        return float("nan")
    k = max(int(np.sum(d > 0)), n - int(np.sum(d > 0)))
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k, n + 1)) / 2.0 ** n)


def describe(diffs) -> dict:
    d = np.asarray(diffs, float)
    d = d[~np.isnan(d)]
    n = len(d)
    row = dict(n=n, mean=np.nan, sd=np.nan, se=np.nan, ci_lo=np.nan,
               ci_hi=np.nan, median=np.nan, wins="-", sign_p=np.nan,
               wilcox_p=np.nan)
    if n == 0:
        return row
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    half = t975(n - 1) * se if n > 1 else np.nan
    row.update(mean=mean, sd=sd, se=se, ci_lo=mean - half, ci_hi=mean + half,
               median=float(np.median(d)), wins=f"{int(np.sum(d > 0))}/{n}",
               sign_p=sign_test_p(d), wilcox_p=wilcoxon_p(d))
    return row


def pooled_sigma(df: pd.DataFrame, metric: str) -> float:
    """Pooled within-cell seed SD (df-weighted), on the oriented scale."""
    d = df.assign(_y=oriented(df, metric))
    ss, dfree = 0.0, 0
    for _, g in d.groupby(["study", "trial_number", "loss"], sort=False):
        v = g["_y"].dropna().to_numpy()
        if len(v) > 1:
            ss += float(np.sum((v - v.mean()) ** 2))
            dfree += len(v) - 1
    return float(np.sqrt(ss / dfree)) if dfree > 0 else float("nan")


def paired_diffs(df: pd.DataFrame, metric: str):
    """Wide (cell, seed) frame of oriented values -> diff EUC - MSE."""
    d = df.assign(_y=oriented(df, metric))
    wide = d.pivot_table(index=["cell", "seed"], columns="loss", values="_y")
    if not {"mse", "euclidean"} <= set(wide.columns):
        return None
    return wide["euclidean"] - wide["mse"]


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
def section_cells(df, metric, report):
    d = df.assign(_y=oriented(df, metric))
    rep = []
    for cell in d["cell"].unique():
        g = d[d["cell"] == cell]
        rec = [cell]
        for loss in ("mse", "euclidean"):
            v = g.loc[g["loss"] == loss, "_y"].dropna()
            rec += [str(len(v)), num(v.mean()), num(v.std(ddof=1)) if len(v) > 1 else "-"]
        rep.append(rec)
    report.append(f"\n=== 2x2 cells: {metric} (mean +/- sd over seeds) ===")
    report.append(render(["cell", "n_mse", "mse_mean", "mse_sd",
                          "n_euc", "euc_mean", "euc_sd"], rep))


def section_marginals(df, metric, report):
    d = df.assign(_y=oriented(df, metric))
    loss_m = d.groupby("loss")["_y"].agg(["mean", "std", "count"])
    cell_m = d.groupby("cell")["_y"].agg(["mean", "std", "count"])
    report.append(f"\n=== marginal means: {metric} ===")
    report.append("by loss (pooled over configs and seeds):")
    report.append(render(["loss", "mean", "sd", "n"],
                         [[i, num(r["mean"]), num(r["std"]), int(r["count"])]
                          for i, r in loss_m.iterrows()]))
    report.append("by config (pooled over losses and seeds):")
    report.append(render(["cell", "mean", "sd", "n"],
                         [[i, num(r["mean"]), num(r["std"]), int(r["count"])]
                          for i, r in cell_m.iterrows()]))
    if {"mse", "euclidean"} <= set(loss_m.index):
        delta = loss_m.loc["euclidean", "mean"] - loss_m.loc["mse", "mean"]
        report.append(f"loss main effect (EUC - MSE), pooled: {snum(delta)}")


def section_q2(df, metric, report):
    """Diagonal (as deployed) vs off-diagonal: plan section 7, Q2."""
    d = df.assign(_y=oriented(df, metric))
    cm = [c for c in d["cell"].unique() if c.startswith("C_MSE")]
    ce = [c for c in d["cell"].unique() if c.startswith("C_EUC")]
    if not cm or not ce:
        return

    def m(cell, loss):
        v = d.loc[(d["cell"] == cell) & (d["loss"] == loss), "_y"].dropna()
        return float(v.mean()) if len(v) else float("nan")

    cm, ce = cm[0], ce[0]
    dm, de = m(cm, "mse"), m(ce, "euclidean")      # diagonal = as deployed
    xm, xe = m(cm, "euclidean"), m(ce, "mse")      # off-diagonal = crossed
    report.append(f"\n=== as deployed (diagonal) vs crossed loss: {metric} ===")
    report.append(render(
        ["pair", "cell / loss", "mean", "delta"],
        [["diagonal", f"{cm} / mse", num(dm), ""],
         ["diagonal", f"{ce} / euclidean", num(de), snum(de - dm)],
         ["off-diag", f"{cm} / euclidean", num(xm), ""],
         ["off-diag", f"{ce} / mse", num(xe), snum(xe - xm)]]))
    report.append(f"Q2 (as deployed) diagonal delta = {snum(de - dm)}")
    report.append("both deltas are confounded with config selection: each config "
                  "was tuned under the loss it is scored with")
    report.append("the causal estimate is the row-wise contrast below (Q1), not "
                  "this number")


def section_paired(df, metric, report):
    diff = paired_diffs(df, metric)
    if diff is None:
        report.append(f"\n!! cannot build a paired contrast for {metric} "
                      f"(need both losses)")
        return pd.DataFrame()

    rows = []
    for cell in diff.index.get_level_values(0).unique():
        rows.append({"cell": cell, **describe(diff.loc[cell].to_numpy())})
    per_seed = diff.groupby(level="seed").mean()
    rows.append({"cell": "pooled (mean of configs)", **describe(per_seed.to_numpy())})
    out = pd.DataFrame(rows)

    report.append(f"\n=== within-config paired contrast: {metric}, EUC - MSE ===")
    report.append("positive = Euclidean arm better (RMSE/MSE/MAE are flipped)")
    report.append(render(
        ["cell", "n", "mean_diff", "sd", "95% CI", "median", "EUC>MSE",
         "sign_p", "wilcox_p"],
        [[r["cell"], r["n"], snum(r["mean"]), num(r["sd"]),
          f"[{snum(r['ci_lo'])}, {snum(r['ci_hi'])}]", snum(r["median"]),
          r["wins"], num(r["sign_p"]), num(r["wilcox_p"])] for _, r in out.iterrows()]))
    if len(per_seed) < 6:
        report.append(f"note: n={len(per_seed)} paired seeds -> smallest attainable "
                      f"two-sided Wilcoxon p is {2 / 2 ** len(per_seed):.4f}; "
                      f"p<0.05 is unreachable by construction.")
    return out


def section_decision(df, metric, mmd, paired, report):
    report.append(f"\n=== decision rule on {metric} (plan section 8) ===")
    if paired is None or paired.empty:
        report.append("skipped: no paired contrast available")
        return

    rows = paired[~paired["cell"].str.startswith("pooled")]
    pooled = paired[paired["cell"].str.startswith("pooled")].iloc[0]
    sigma = pooled_sigma(df, metric)

    # Condition 1 is checked under BOTH summary statistics. The plan does not
    # say which one, and with n=5 the mean is not robust to one odd seed, so
    # the conservative reading (both must agree) is used for the verdict.
    def one_sign(col):
        s = {np.sign(v) for v in rows[col] if not np.isnan(v)}
        return (len(s) == 1 and 0.0 not in s), s

    cond1_med, signs_med = one_sign("median")
    cond1_mean, signs_mean = one_sign("mean")
    cond1 = cond1_med and cond1_mean
    cond2 = bool(abs(pooled["median"]) > sigma) if not np.isnan(sigma) else False
    cond3 = bool(abs(pooled["median"]) > mmd)

    report.append(f"  pooled seed sigma (within-cell) : {num(sigma)}")
    report.append(f"  pooled median paired difference : {snum(pooled['median'])}")
    report.append(f"  pooled mean   paired difference : {snum(pooled['mean'])}")
    report.append("  per-config differences          : "
                  + ", ".join(f"{c}: median={snum(m)}, mean={snum(u)}"
                              for c, m, u in zip(rows["cell"], rows["median"],
                                                 rows["mean"])))
    report.append(f"  [1] same sign at all configs    : "
                  f"{'PASS' if cond1 else 'FAIL'}  "
                  f"(median {'+' if signs_med == {1} else '-' if signs_med == {-1} else 'mixed'}"
                  f", mean {'+' if signs_mean == {1} else '-' if signs_mean == {-1} else 'mixed'})")
    report.append(f"  [2] |median diff| > sigma       : "
                  f"{'PASS' if cond2 else 'FAIL'}  "
                  f"({num(abs(pooled['median']))} vs {num(sigma)})")
    report.append(f"  [3] |median diff| > MMD         : "
                  f"{'PASS' if cond3 else 'FAIL'}  "
                  f"({num(abs(pooled['median']))} vs {mmd:g})")

    if not cond1 and cond1_med != cond1_mean:
        report.append("  VERDICT: NO WINNER - and note that sign agreement itself is")
        report.append("           not robust: the means and the medians disagree, so")
        report.append("           'no interaction' cannot be established either. Report")
        report.append("           both rows with the per-seed differences.")
    elif not cond1:
        report.append("  VERDICT: CONFIG-DEPENDENT - the loss effect changes sign")
        report.append("           between configs. Report both rows, claim no "
                      "winner.")
        report.append("           The pooled row's tight CI is NOT a valid "
                      "inference here: averaging")
        report.append("           cancels the interaction, which is exactly the "
                      "effect in question.")
    elif cond1 and cond2 and cond3:
        report.append("  VERDICT: EUCLIDEAN BETTER (all three conditions hold).")
    else:
        failed = [i for i, c in zip((1, 2, 3), (cond1, cond2, cond3)) if not c]
        report.append(f"  VERDICT: NO DETECTABLE DIFFERENCE (condition(s) "
                      f"{', '.join(map(str, failed))} not met).")
    report.append("  Reminder: never compare study.best_value across loss arms "
                  "(different scales).")


def per_target_cols(df, base):
    pat = re.compile(rf"^{re.escape(base)}_[A-Za-z0-9]+_(nit|disch)$")
    return [c for c in df.columns if pat.fullmatch(c)]


def section_per_target(df, base, report):
    cols = per_target_cols(df, base)
    if not cols:
        return
    report.append(f"\n=== per-target {base} by cell (mean over seeds) ===")
    table = df.groupby("cell")[cols].mean().round(4)
    table["target_median"] = table.median(axis=1).round(4)
    table["values_used"] = (df.groupby("cell")[cols].count().sum(axis=1))
    report.append(table.to_string())
    nan_cols = [c for c in cols if df[c].isna().any()]
    if nan_cols:
        report.append(f"NaN present in: {', '.join(nan_cols)} "
                      f"(dropped by _nanmean -> verify the target list)")
    else:
        report.append("no NaN in any per-target column (all targets scored)")

    wide = df.pivot_table(index=["cell", "seed"], columns="loss",
                          values=cols, aggfunc="first")
    rep = []
    for c in cols:
        try:
            diff = wide[(c, "euclidean")] - wide[(c, "mse")]
        except KeyError:
            continue
        d = diff.dropna().to_numpy()
        if len(d) == 0:
            continue
        rep.append([c, len(d), snum(float(np.mean(d))), snum(float(np.median(d))),
                    f"{int(np.sum(d > 0))}/{len(d)}"])
    if rep:
        report.append(f"per-target contrast (EUC - MSE), over all cells and seeds:")
        report.append(render(["target", "n", "mean_diff", "median_diff",
                              "EUC>MSE"], rep))


def section_training(df, report):
    report.append("\n=== training length (epochs_used) by cell x loss ===")
    t = (df.groupby(["cell", "loss"])["epochs_used"]
           .agg(["mean", "std", "min", "max"]).round(2))
    report.append(t.to_string())
    report.append("(each arm early-stops on its own val metric -> unequal "
                  "effective training; report it)")


def section_winners_curse(df, report):
    report.append("\n=== winner's curse: study value vs fresh-seed val loss ===")
    report.append("(fresh runs use the same loss the study was tuned under; the "
                  "two objective scales are not comparable)")
    g = df.copy()
    g["tuned_loss"] = np.where(g["study"].astype(str).str.endswith("_euclidean"),
                                "euclidean", "mse")
    # The study value is on the tuning arm's own objective scale, so the fresh
    # comparison must use the runs trained with that same loss.  Averaging in
    # the other loss would mix MSE-like and Euclidean-like scales inside a cell.
    g = g[g["loss"] == g["tuned_loss"]]
    t = (g.groupby("cell")
           .agg(study_value=("study_value", "first"),
                fresh_val_loss=("val_loss_best", "mean"),
                fresh_sd=("val_loss_best", "std"))
           .reset_index())
    t["offset"] = t["fresh_val_loss"] - t["study_value"]
    t["ratio"] = t["fresh_val_loss"] / t["study_value"]
    rep = [[r["cell"], num(r["study_value"]), num(r["fresh_val_loss"]),
            num(r["fresh_sd"]), snum(r["offset"]), num(r["ratio"], 2)]
           for _, r in t.iterrows()]
    report.append(render(["cell", "study_value", "fresh_val_loss", "fresh_sd",
                          "offset", "ratio"], rep))
    report.append("(study_value = single-seed tuning objective; the fresh "
                  "columns are the honest numbers)")


def section_datacheck(df, metric, report):
    report.append("\n=== data check ===")
    key = ["study", "trial_number", "loss", "seed"]
    dups = int(df.duplicated(key).sum())
    report.append(f"rows: {len(df)} | seeds: {[int(s) for s in sorted(df['seed'].unique())]} "
                  f"| duplicate (study,trial,loss,seed) rows: {dups}")
    if dups:
        report.append("!! DUPLICATES: a cell was appended twice. The tables below "
                      "silently average them - deduplicate the CSV before "
                      "quoting numbers.")
    counts = (df.groupby(["cell", "loss"])["seed"].nunique()
                .unstack(fill_value=0))
    report.append("distinct seeds per cell x loss:")
    report.append(render(["cell"] + list(counts.columns),
                         [[i] + [int(v) for v in r]
                          for i, r in counts.iterrows()]))
    n_nan = int(df[metric].isna().sum()) if metric in df.columns else -1
    report.append(f"NaN in {metric}: {n_nan}")


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def analyse_frame(df: pd.DataFrame, scenario: str, metric: str, mmd: float,
                  report: list[str]) -> None:
    report.append("\n" + "=" * 78)
    report.append(f"##### scenario: {scenario}   ({len(df)} rows, "
                  f"{df['seed'].nunique()} seeds)")
    report.append("=" * 78)

    if metric not in df.columns:
        alt = base_metric(metric) if base_metric(metric) in df.columns else None
        report.append(f"!! column {metric!r} missing")
        if alt:
            report.append(f"   falling back to {alt!r}")
            metric = alt
    missing = [m for m in (metric, "epochs_used", "val_loss_best") if m not in df.columns]
    if missing:
        report.append(f"!! missing required column(s): {missing}")
        report.append("   available: " + ", ".join(c for c in df.columns
                                                   if not c.startswith("hp_")))
        return

    section_datacheck(df, metric, report)
    section_cells(df, metric, report)
    section_q2(df, metric, report)
    section_marginals(df, metric, report)
    paired = section_paired(df, metric, report)
    section_decision(df, metric, mmd, paired, report)

    if "KGE" in df.columns and metric != "KGE":
        same = np.allclose(df[metric].to_numpy(float), df["KGE"].to_numpy(float),
                           equal_nan=True)
        if same:
            report.append("\n(secondary endpoint KGE == primary here: every "
                          "target is nitrate, so the block is omitted)")
        else:
            report.append("\n--- secondary endpoint: KGE (all targets) ---")
            section_cells(df, "KGE", report)
            section_paired(df, "KGE", report)

    section_per_target(df, base_metric(metric), report)
    if base_metric(metric) != "NSE" and "NSE" in df.columns:
        section_per_target(df, "NSE", report)

    section_training(df, report)
    section_winners_curse(df, report)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Analyse the Phase 3 finalist grid and evaluate the "
                    "pre-registered decision rule.")
    ap.add_argument("csvs", nargs="*",
                    help="grid CSV(s); default: models/hp_tuning/grid_{benchmark,disch}.csv")
    ap.add_argument("--metric", default="KGE_nit",
                    help="primary endpoint (default KGE_nit; falls back to KGE)")
    ap.add_argument("--mmd", type=float, default=0.01,
                    help="pre-registered minimum meaningful difference in "
                         "endpoint units (default 0.01)")
    ap.add_argument("--md", default=None, help="also write the report here")
    args = ap.parse_args(argv)

    paths = [p for p in (args.csvs or DEFAULT_CSVS) if os.path.exists(p)]
    if not paths:
        print("error: none of the grid CSVs exist. Run the grid first, or pass "
              "paths explicitly:\n  python analyze_grid.py <csv> [<csv> ...]",
              file=sys.stderr)
        return 2

    report = [f"grid analysis: {', '.join(paths)}",
              f"primary endpoint: {args.metric} | MMD: {args.mmd:g}", ""]

    for path in paths:
        raw = pd.read_csv(path)
        if raw.empty:
            report.append(f"\n##### {path}: empty, skipped")
            continue
        df = label_cells(raw)
        scenarios = df["scenario"].unique()
        for scen in scenarios:
            sub = df if len(scenarios) == 1 else df[df["scenario"] == scen]
            analyse_frame(sub, str(scen), args.metric, args.mmd, report)
        if len(scenarios) > 1:
            report.append(f"\n!! {os.path.basename(path)} mixes scenarios "
                          f"{list(scenarios)} - analysed separately")

    text = "\n".join(report)
    print(text)
    if args.md:
        os.makedirs(os.path.dirname(args.md) or ".", exist_ok=True)
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write("```\n" + text + "\n```\n")
        print(f"\nreport written to {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
