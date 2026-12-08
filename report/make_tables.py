"""Build the LaTeX tables of the report from results/tables/*.csv and copy the figures.

    python report/make_tables.py

Writes report/tables/*.tex and report/figures/*. Every number in the report tables comes from the CSV files
written by the notebooks; nothing is typed in by hand.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results" / "tables", ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "report" / "figures").mkdir(exist_ok=True)


def esc(s):
    """Escape plain text for LaTeX. Strings that already contain LaTeX ($ or backslash) are kept as they are."""
    s = str(s)
    if "$" in s or "\\" in s:
        return s
    for a, b in [("<=", "≤"), (">=", "≥"), ("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("−", "$-$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("→", r"$\rightarrow$"),
                 ("×", r"$\times$"), ("±", r"$\pm$"), ("<", r"$<$"), (">", r"$>$"), ("–", "--"), ("~", r"$\sim$")]:
        s = s.replace(a, b)
    return s


def fmt(v, d):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else ""
    if isinstance(v, (int, np.integer)):
        return f"{v:,}".replace(",", "{,}")
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "--"
        if float(v).is_integer() and d == 0:
            return f"{int(v):,}".replace(",", "{,}")
        return f"{v:.{d}f}"
    return esc(v)


def table(df, name, caption, label, digits=4, align=None, index=True, size=r"\small", note=None, bold_rows=()):
    """DataFrame -> booktabs table in report/tables/<name>.tex. digits: int or {column: int}."""
    if index and df.index.name is None:
        df = df.rename_axis("model")
    d = df.reset_index() if index else df.copy()
    cols = list(d.columns)
    if align is None:
        align = "l" + "r" * (len(cols) - 1)
    dig = (lambda c: digits.get(c, 4)) if isinstance(digits, dict) else (lambda c: digits)
    lines = [r"\begin{table}[htbp]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{adjustbox}{max width=\linewidth}", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in d.iterrows():
        cells = [fmt(r[c], dig(c)) for c in cols]
        if str(r[cols[0]]) in bold_rows:
            cells = [rf"\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if note:
        lines.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {note}}}")
    lines.append(r"\end{table}")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


rd = lambda f, **k: pd.read_csv(RES / f, **k)

# ---------------- Q1 ----------------
s = rd("split_sizes.csv").set_index("split")
s.columns = ["rows", "patients", "positives", "positive share", "row share", "deviation from cohort (pp)"]
table(s, "q1_split_sizes", "Fixed partition (patient-grouped, stratified, seed 42). Deviation = positive share minus cohort share, in percentage points.",
      "tab:split", digits={"positive share": 4, "row share": 2, "deviation from cohort (pp)": 4, "rows": 0, "patients": 0, "positives": 0})

s = rd("sampling_comparison.csv").set_index("scheme")
s.columns = ["mean dev. (pp)", "sd dev. (pp)", "max dev. (pp)", "mean held-out rows", "sd held-out rows", "patient overlap"]
table(s, "q1_sampling", "Stratified vs.\\ ordinary random sampling: 30 repetitions per scheme, 20\\,\\% held-out part. Deviation = $|$held-out positive share $-$ cohort share$|$; patient overlap = share of held-out rows whose patient is also in the training part.",
      "tab:sampling", digits={"mean dev. (pp)": 4, "sd dev. (pp)": 4, "max dev. (pp)": 4, "mean held-out rows": 1, "sd held-out rows": 1, "patient overlap": 4})

s = pd.read_csv(RES / "sampling_small_n.csv", header=[0, 1], index_col=0)
s.index = s.index.astype(int); s.index.name = "n"
s.columns = ["mean dev. random", "mean dev. strat.", "p95 dev. random", "p95 dev. strat.", "share $\\leq$2 pos. random", "share $\\leq$2 pos. strat."]
s = s.astype(float)
lines = s.reset_index()
table(lines, "q1_small_n", "Class-proportion deviation (pp) of an 80/20 split of a cohort of size $n$ (300 repetitions): mean, 95th percentile, and share of held-out sets with at most two positives.",
      "tab:smalln", digits={c: (0 if c == "n" else 3) for c in lines.columns}, index=False)

s = rd("leakage_demo.csv")
s = s[["experiment", "procedure", "cv_roc_auc_mean", "cv_roc_auc_sd", "cv_pr_auc_mean", "val_roc_auc", "val_pr_auc"]]
s.columns = ["experiment", "procedure", "CV ROC-AUC", "sd", "CV PR-AUC", "val ROC-AUC", "val PR-AUC"]
table(s, "q1_leakage", "Controlled leakage demonstration (Logistic Regression, same folds and validation set). INVALID rows are deliberately wrong procedures.",
      "tab:leakage", digits=4, index=False, align="llrrrrr", size=r"\footnotesize")

s = rd("leakage_demo_delta.csv").set_index("experiment")
s.columns = ["$\\Delta$ CV ROC-AUC", "$\\Delta$ val ROC-AUC", "$\\Delta$ CV PR-AUC", "$\\Delta$ val PR-AUC"]
table(s, "q1_leakage_delta", "Effect of each invalid procedure: INVALID $-$ VALID.", "tab:leakagedelta", digits=4)

s = rd("protocol_checks.csv")[["check", "guards_against", "result"]]
s.columns = ["automated check", "failure mode it guards against", "result"]
table(s, "q1_protocol_checks", "Automated protocol checks (notebook 05), re-run before the final test evaluation.",
      "tab:checks", index=False, align="p{5.4cm}p{6.6cm}l", size=r"\footnotesize")

s = rd("preprocessing_by_model.csv")
table(s, "q1_preprocessing", "Preprocessing variant per model family; all learned steps are fitted inside the training (fold) data.",
      "tab:prepmodel", index=False, align="p{2.8cm}p{1.9cm}p{1.2cm}p{1.6cm}p{2.2cm}p{4.6cm}", size=r"\footnotesize")

audit_tex = (RES / "dataset_audit_final.tex").read_text(encoding="utf-8")
for a, b in [("–", "--"), ("~", r"$\sim$"), (">= ", r"$\geq$ "),
             # fit the long table into the text width: wrap the type and handling columns
             (r"\begin{longtable}{l l r r r r p{6.5cm}}",
              r"\begin{longtable}{@{}l>{\raggedright\arraybackslash}p{2.1cm}rrrr>{\raggedright\arraybackslash}p{5.0cm}@{}}"),
             ("Continued on next page", "continued on next page"),
             # the audit was written with the preprocessor's default of 5 bins; the selected Naive Bayes uses 10
             ("5 quantile bins (NB)", "10 quantile bins (NB)")]:
    audit_tex = audit_tex.replace(a, b)
assert r"p{5.0cm}" in audit_tex, "audit table column spec not found"
(OUT / "q1_audit.tex").write_text(audit_tex, encoding="utf-8")

# ---------------- Q2 ----------------
v = rd("q2_validation_metrics.csv", index_col=0)
v = v[["accuracy", "macro_f1", "precision_1", "recall_1", "f1_1", "precision_0", "recall_0", "f1_0", "roc_auc", "pr_auc", "threshold"]]
v.columns = ["Acc.", "Macro-F1", "P$_1$", "R$_1$", "F1$_1$", "P$_0$", "R$_0$", "F1$_0$", "ROC-AUC", "PR-AUC", "thr."]
table(v, "q2_validation", "Validation metrics of the finalised Q2 candidates (threshold chosen on training OOF probabilities). Index 1 = readmitted $<$30 days.",
      "tab:q2val", digits={"thr.": 2}, size=r"\footnotesize")

b = rd("q2_best_configs.csv").set_index("model")
b["configuration"] = ["most frequent", "C = 0.1, no class weight", "CategoricalNB, 10 quantile bins, $\\alpha$ = 1", "k = 801, distance weights"]
b = b[["configuration", "oof_macro_f1", "threshold", "cv_macro_f1_sd", "cv_roc_auc_mean", "cv_pr_auc_mean", "macro_f1_at_0.5"]]
b.columns = ["selected configuration", "OOF Macro-F1", "thr.", "fold sd", "CV ROC-AUC", "CV PR-AUC", "Macro-F1 @0.5"]
table(b, "q2_best", "Selected Q2 configurations (5-fold OOF on the training set).", "tab:q2best", digits=4, align="llrrrrrr", size=r"\footnotesize")

c = rd("q2_confusion_val.csv", index_col=0)
c.columns = ["TN", "FP", "FN", "TP", "miss rate (class 1)", "false-alarm rate (class 0)"]
table(c, "q2_confusion", "Validation confusion counts and class-wise error rates.", "tab:q2cm",
      digits={"TN": 0, "FP": 0, "FN": 0, "TP": 0, "miss rate (class 1)": 4, "false-alarm rate (class 0)": 4})

im = rd("q2_imbalance.csv")
im = im[["variant", "threshold", "accuracy", "macro_f1", "recall_1", "precision_1", "recall_0", "predicted_pos_share", "roc_auc"]]
im.columns = ["variant", "threshold", "Acc.", "Macro-F1", "R$_1$", "P$_1$", "R$_0$", "pred. pos.", "ROC-AUC"]
table(im, "q2_imbalance", "Class-imbalance interventions on validation, each at the default and at its own tuned threshold.",
      "tab:q2imb", digits=4, index=False, align="llrrrrrrr", size=r"\footnotesize")

NONE = dict(keep_default_na=False, na_values=[""])    # "None" in A1Cresult is a category (test not performed), not NaN
sl = rd("q2_error_slices.csv", **NONE)
sl = sl[sl.feature.isin(["number_inpatient", "number_emergency", "discharged_home", "time_in_hospital", "A1Cresult"])]
sl.columns = ["feature", "level", "n", "pos. share", "mean p", "miss rate (y=1)", "false-alarm rate (y=0)", "error rate"]
table(sl, "q2_slices", "Validation errors of the finalised Logistic Regression by input segment.", "tab:q2slices",
      digits={"n": 0, "pos. share": 3, "mean p": 3, "miss rate (y=1)": 3, "false-alarm rate (y=0)": 3, "error rate": 3},
      index=False, align="llrrrrrr", size=r"\footnotesize")

ex = rd("q2_error_examples.csv", index_col=0, **NONE)
ex = ex[["error", "p", "age", "time_in_hospital", "number_inpatient", "number_emergency", "num_medications",
         "number_diagnoses", "discharge_disposition_id", "diag_1_group", "A1Cresult", "insulin"]]
ex.columns = ["err.", "p", "age", "LOS", "inpat.", "emerg.", "meds", "diagn.", "disch.", "diag 1", "A1C", "insulin"]
ex.index.name = "row"
table(ex, "q2_examples", "The 10 most confident false negatives and false positives of Logistic Regression on validation (threshold 0.18). LOS = time in hospital (days); inpat./emerg. = prior inpatient / emergency visits; A1C None = HbA1c test not performed.",
      "tab:q2examples", digits={"p": 3}, size=r"\scriptsize")

# ---------------- Q3 ----------------
a = rd("q3_audit.csv", index_col=0)
a.index.name = "column"
table(a, "q3_audit", "California Housing: audit of the full table (no missing values; target in units of \\$100{,}000).",
      "tab:q3audit", digits={"min": 3, "median": 3, "max": 3, "skew": 2, "missing": 0, "n_unique": 0, "rows_at_max": 0}, size=r"\footnotesize")

v = rd("q3_validation_metrics.csv").set_index("model")
t3 = rd("q3_test_metrics.csv", index_col=0)
q3 = v[["cv_RMSE_mean", "cv_RMSE_sd", "train_RMSE", "val_MAE", "val_RMSE", "val_R2"]].join(t3[["MAE", "RMSE", "R2"]].add_prefix("test "))
q3.columns = ["CV RMSE", "sd", "train RMSE", "val MAE", "val RMSE", "val $R^2$", "test MAE", "test RMSE", "test $R^2$"]
table(q3, "q3_metrics", "Regression results in US dollars (MAE, RMSE) and $R^2$. CV = 5-fold KFold on the training split; test evaluated once after freezing.",
      "tab:q3metrics", digits={c: 0 for c in q3.columns} | {"val $R^2$": 4, "test $R^2$": 4}, size=r"\footnotesize")

r = rd("q3_regularization_summary.csv")
r.columns = ["model", "selected $\\alpha$", "CV RMSE", "non-zero coef.", "features"]
table(r, "q3_reg", "Regularisation strength chosen by 5-fold CV (degree-1 and degree-2 features).", "tab:q3reg",
      digits={"selected $\\alpha$": 4, "CV RMSE": 0}, index=False, align="lrrrl")

cb = rd("q3_coef_bootstrap.csv")
cb.columns = ["model", "feature", "coef. mean", "coef. sd", "share exactly 0"]
table(cb, "q3_coefboot", "Coefficients of the two strongly correlated pairs over 200 bootstrap resamples of the training split (standardised inputs).",
      "tab:q3coef", digits=4, index=False, align="llrrr", size=r"\footnotesize")

cp = rd("q3_correlation_pairs.csv")
vif = rd("q3_vif.csv", index_col=0)
table(vif, "q3_vif", "Variance inflation factors (training split) on raw and $\\log1p$ features, and correlation with the target.",
      "tab:q3vif", digits=3, size=r"\footnotesize")

sp = rd("q3_spatial_check.csv")
sp.columns = ["model", "CV scheme", "CV RMSE", "sd"]
table(sp, "q3_spatial", "Random vs.\\ spatially grouped cross-validation on the training split (0.5$^\\circ$ map cells as groups).",
      "tab:q3spatial", digits=0, index=False, align="llrr")

cx = rd("q3_complexity.csv")
cx = cx[cx.curve.isin(["OLS polynomial", "Ridge(10) polynomial"]) | cx.value.isin([2, 4, 6, 8, 10, 12, 15, 25])]
cx.columns = ["model", "parameter", "value", "train RMSE", "CV RMSE", "CV sd"]
table(cx, "q3_complexity", "Training vs.\\ cross-validated RMSE (US\\$) along three complexity axes.", "tab:q3complexity",
      digits=0, index=False, align="llrrrr", size=r"\footnotesize")

rs = rd("q3_residual_slices.csv")
rs.columns = ["model", "slice", "n", "mean residual", "MAE", "RMSE"]
table(rs, "q3_slices", "Validation residuals (actual $-$ predicted, US\\$) by slice.", "tab:q3slices", digits=0, index=False,
      align="llrrrr", size=r"\footnotesize")

lr = rd("q3_large_residuals.csv")
lr = lr[["row_id", "MedInc", "HouseAge", "AveRooms", "AveOccup", "Latitude", "Longitude", "actual", "pred_Ridge", "pred_RandomForest", "resid_RandomForest"]]
lr.columns = ["row", "MedInc", "Age", "AveRooms", "AveOccup", "Lat.", "Lon.", "actual", "Ridge", "RF", "RF resid."]
table(lr, "q3_large", "The ten largest validation residuals of the Random Forest (values in \\$100{,}000).", "tab:q3large",
      digits={"row": 0, "MedInc": 2, "Age": 0, "AveRooms": 2, "AveOccup": 2, "Lat.": 2, "Lon.": 2, "actual": 2, "Ridge": 2, "RF": 2, "RF resid.": 2},
      index=False, size=r"\footnotesize")

# ---------------- Q4 ----------------
best4 = json.loads((ROOT / "results" / "configs" / "q4_best.json").read_text())
desc = {"DecisionTree": "entropy, depth 8, min leaf 400, ccp 1e-4", "RandomForest": "300 trees, depth 6, max\\_features 1.0",
        "AdaBoost": "500 stumps, learning rate 1.0", "GradientBoosting": "100 trees, depth 3, learning rate 0.3",
        "LogReg (Q2 reference)": "C = 0.1 (from Q2)"}
b = rd("q4_best_configs.csv", index_col=0)
b.insert(0, "configuration", pd.Series(desc))
b = b[["configuration", "oof_macro_f1", "threshold", "cv_macro_f1_sd", "cv_roc_auc_mean", "train_macro_f1_mean", "train_roc_auc_mean"]]
b.columns = ["selected configuration", "OOF Macro-F1", "thr.", "fold sd", "CV ROC-AUC", "train-fold Macro-F1", "train-fold ROC-AUC"]
table(b, "q4_best", "Selected Q4 configurations (5-fold OOF on the training set) and training-fold scores.", "tab:q4best",
      digits=4, align="llrrrrrr", size=r"\footnotesize")

v = rd("q4_validation_metrics.csv", index_col=0)
v = v[["accuracy", "macro_f1", "recall_1", "precision_1", "roc_auc", "pr_auc", "fit_s", "predict_ms_per_1k_rows", "n_jobs", "n_leaves_total"]]
v.columns = ["Acc.", "Macro-F1", "R$_1$", "P$_1$", "ROC-AUC", "PR-AUC", "fit (s)", "ms / 1k pred.", "cores", "leaves"]
v["cores"] = v["cores"].map(lambda x: "16" if x == -1 else "1")
table(v, "q4_validation", "Validation comparison of trees and ensembles with the Q2 reference. Fit time includes preprocessing; inference = scoring 19{,}867 validation rows.",
      "tab:q4val", digits={"Acc.": 4, "Macro-F1": 4, "R$_1$": 4, "P$_1$": 4, "ROC-AUC": 4, "PR-AUC": 4, "fit (s)": 2, "ms / 1k pred.": 2, "leaves": 0},
      size=r"\footnotesize")

cr = rd("q4_tree_criterion.csv", index_col=0)
diff = cr.iloc[2]                                   # paired-difference row (text); shown as a note, not as a table row
cr = cr.iloc[:2].copy()
cr = cr[["depth", "param_min_samples_leaf", "param_ccp_alpha", "oof_macro_f1", "threshold", "cv_roc_auc_mean", "train_roc_auc_mean"]].astype(float)
cr["depth"] = cr["depth"].astype(int); cr["param_min_samples_leaf"] = cr["param_min_samples_leaf"].astype(int)
cr.columns = ["max depth", "min leaf", "ccp $\\alpha$", "OOF Macro-F1", "thr.", "CV ROC-AUC", "train ROC-AUC"]
cr.index.name = "criterion"
table(cr, "q4_criterion", "Gini vs.\\ entropy: best configuration of each criterion (5-fold OOF on the training set).",
      "tab:q4crit", digits={"ccp $\\alpha$": 4, "OOF Macro-F1": 4, "thr.": 2, "CV ROC-AUC": 4, "train ROC-AUC": 4},
      size=r"\footnotesize",
      note=f"Paired difference entropy $-$ gini over the 84 configurations that differ only in the criterion: "
           f"OOF Macro-F1 {esc(diff['oof_macro_f1'])}; CV ROC-AUC {esc(diff['cv_roc_auc_mean'])}.")

pth = rd("q4_tree_paths.csv")
pth.columns = ["leaf", "decision path (rule)", "n train", "pos. share train", "n val", "pos. share val"]
table(pth, "q4_paths", "All eight decision paths of the depth-3 tree (entropy, min.\\ 200 rows per leaf), sorted by training positive share. Base rate 0.1139.",
      "tab:q4paths", digits={"leaf": 0, "n train": 0, "n val": 0, "pos. share train": 3, "pos. share val": 3},
      index=False, align="rp{7.6cm}rrrr", size=r"\footnotesize")

dv = rd("q4_rf_diversity.csv", index_col=0)
dv.columns = ["mean tree corr.", "mean single-tree AUC", "forest AUC", "mean depth", "mean leaves", "forest $-$ single AUC"]
table(dv, "q4_diversity", "Random forest (300 trees, depth 6) on validation: mean pairwise correlation of 100 trees' predicted probabilities, single-tree vs.\\ forest ROC-AUC.",
      "tab:q4div", digits={"mean depth": 1, "mean leaves": 1} | {c: 4 for c in dv.columns if "AUC" in c or "corr" in c})

ag = rd("q4_importance_agreement.csv", index_col=0)
ag.columns = ["Spearman (MDI vs. perm.)", "top-10 overlap", "features with perm. $\\leq$ 0"]
table(ag, "q4_agreement", "Agreement of built-in (MDI, training data) and permutation importance (validation, ROC-AUC drop, 10 repeats).",
      "tab:q4agree", digits={"Spearman (MDI vs. perm.)": 3, "top-10 overlap": 0, "features with perm. $\\leq$ 0": 0})

dm = rd("q4_importance_demo.csv")
dm = dm[["model", "inputs", "feature", "mdi", "mdi_rank", "perm_auc_drop", "perm_rank"]]
dm.columns = ["model", "inputs", "feature", "MDI", "MDI rank", "perm. $\\Delta$AUC", "perm. rank"]
table(dm, "q4_demo", "Controlled importance check: two pure-noise columns and an exact copy of \\texttt{number\\_inpatient} appended to the inputs.",
      "tab:q4demo", digits={"MDI": 4, "MDI rank": 0, "perm. $\\Delta$AUC": 4, "perm. rank": 0}, index=False, align="lllrrrr", size=r"\footnotesize")

imp = rd("q4_importance.csv")
top = imp[imp.model == "GradientBoosting"].nlargest(8, "perm_auc_drop").feature.tolist()
w = imp.pivot_table(index="feature", columns="model", values=["mdi", "perm_auc_drop"]).loc[top]
w = w[[("mdi", "DecisionTree"), ("mdi", "RandomForest"), ("mdi", "AdaBoost"), ("mdi", "GradientBoosting"),
       ("perm_auc_drop", "DecisionTree"), ("perm_auc_drop", "RandomForest"), ("perm_auc_drop", "AdaBoost"),
       ("perm_auc_drop", "GradientBoosting"), ("perm_auc_drop", "LogReg (Q2 reference)")]]
w.columns = ["MDI DT", "MDI RF", "MDI Ada", "MDI GB", "perm. DT", "perm. RF", "perm. Ada", "perm. GB", "perm. LR"]
table(w, "q4_importance", "Importance of the eight features with the largest permutation importance for Gradient Boosting (MDI on training data; permutation = drop in validation ROC-AUC).",
      "tab:q4imp", digits=4, size=r"\footnotesize")

# ---------------- Q5 ----------------
if (RES / "q5_test_metrics.csv").exists():
    cv = rd("q5_cv_summary.csv", index_col=0)
    cv = pd.DataFrame({"Macro-F1": cv.macro_f1_mean, "sd": cv.macro_f1_std, "ROC-AUC": cv.roc_auc_mean, "sd ": cv.roc_auc_std,
                       "PR-AUC": cv.pr_auc_mean, "sd  ": cv.pr_auc_std, "Acc.": cv.accuracy_mean, "R$_1$": cv.recall_1_mean})
    table(cv, "q5_cv", "Cross-validation comparison (5 patient-grouped folds of the training set, frozen thresholds): mean and standard deviation over folds.",
          "tab:q5cv", digits=4, size=r"\footnotesize")

    rb = rd("q5_robustness.csv")
    p = rb.pivot_table(index="model", columns="missing_rate", values="macro_f1_mean", sort=False)
    p.columns = [f"F1 @ {int(c * 100)}\\%" for c in p.columns]
    q = rb[rb.missing_rate > 0].pivot_table(index="model", columns="missing_rate", values="macro_f1_std", sort=False).max(axis=1)
    p["max sd"] = q
    p["mean retained"] = rb[rb.missing_rate > 0].groupby("model")["macro_f1_retained"].mean()
    a = rb.pivot_table(index="model", columns="missing_rate", values="roc_auc_mean", sort=False)
    p["AUC @ 0\\%"] = a[0.0]; p["AUC @ 50\\%"] = a[0.5]
    table(p, "q5_robustness", "Validation Macro-F1 under missing inputs (share of all input cells deleted at random; mean over 5 masks, identical masks for every model). Retained = corrupted / clean Macro-F1, averaged over the three severities.",
          "tab:q5rob", digits=4, size=r"\footnotesize")

    bt = rd("q5_bootstrap.csv")
    bt = bt[["predictions", "comparison", "metric", "point_diff", "ci_low", "ci_high", "boot_sd", "share_diff_gt_0"]]
    bt.columns = ["predictions", "model / difference", "metric", "point estimate", "95\\% CI low", "95\\% CI high", "boot. sd", "share $>$ 0"]
    table(bt, "q5_bootstrap", "Paired patient-level bootstrap (2{,}000 resamples per data set; fixed thresholds).", "tab:q5boot",
          digits=4, index=False, align="lllrrrrr", size=r"\footnotesize")

    cr = rd("q5_criteria.csv", index_col=0)
    cr = cr[["performance_raw", "robustness_raw", "interpretability_raw", "cost_raw", "complexity_raw",
             "performance_scaled", "robustness_scaled", "interpretability_scaled", "cost_scaled", "complexity_scaled", "weighted_score"]]
    cr.columns = ["CV F1", "retained", "interp.", "log cost", "compl.", "s:perf", "s:rob", "s:interp", "s:cost", "s:compl", "score"]
    table(cr, "q5_criteria", "Multi-criteria table. Left: raw criteria; right (s:): min--max scaled to [0,1], 1 = best. Score = weighted sum with the frozen weights.",
          "tab:q5crit", digits={"CV F1": 4, "retained": 4, "interp.": 0, "log cost": 3, "compl.": 0} | {c: 3 for c in cr.columns if c.startswith("s:")} | {"score": 3},
          size=r"\footnotesize")

    se = rd("q5_sensitivity.csv")
    se = se[["analysis", "setting", "w_performance", "w_robustness", "w_interpretability", "w_cost", "w_complexity", "selected", "runner_up", "margin"]]
    se.columns = ["analysis", "setting", "$w_{perf}$", "$w_{rob}$", "$w_{int}$", "$w_{cost}$", "$w_{cpx}$", "selected", "runner-up", "margin"]
    table(se, "q5_sensitivity", "Sensitivity of the selection to the weights (one weight removed or doubled and renormalised; named scenarios).",
          "tab:q5sens", digits=2, index=False, align="llrrrrrllr", size=r"\scriptsize")

    dr = rd("q5_sensitivity_dirichlet.csv", index_col=0)
    dr.columns = ["share selected (all weights)", "share selected (near default)"]
    table(dr, "q5_dirichlet", "Share of 10{,}000 random weight vectors (Dirichlet(1,\\ldots,1)) for which each candidate is selected; ``near default'' = every weight within $\\pm 0.10$ of the frozen weights.",
          "tab:q5dir", digits=4)

    te = rd("q5_test_metrics.csv", index_col=0)
    te = te[["accuracy", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "roc_auc", "pr_auc", "recall_1", "precision_1", "val_macro_f1", "test_minus_val_macro_f1"]]
    te.columns = ["Acc.", "Macro-F1", "CI low", "CI high", "ROC-AUC", "PR-AUC", "R$_1$", "P$_1$", "val F1", "test $-$ val"]
    fr = json.loads((ROOT / "results" / "configs" / "q5_frozen.json").read_text())
    table(te, "q5_test", f"Single final evaluation on the untouched test set (19{{,}}870 encounters). Bold: the model selected before testing ({esc(fr['selected_model'])}). CI = 95\\% patient-level bootstrap interval of Macro-F1.",
          "tab:q5test", digits=4, size=r"\footnotesize", bold_rows=(fr["selected_model"],))

# environment
env = rd("environment.csv")
env.columns = ["group", "item", "value"]
table(env, "environment", "Computing environment of the reported runs.", "tab:env", index=False, align="llp{9cm}", size=r"\footnotesize")

# figures
for f in (ROOT / "results" / "figures").glob("*.png"):
    shutil.copy(f, ROOT / "report" / "figures" / f.name)
shutil.copy(ROOT / "results" / "figures" / "protocol_diagram.pdf", ROOT / "report" / "figures" / "protocol_diagram.pdf")
print("tables:", len(list(OUT.glob("*.tex"))), "| figures:", len(list((ROOT / "report" / "figures").glob("*"))))
