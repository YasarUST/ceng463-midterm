"""Redraw the report figures at print size from the saved result files.

    python report/make_figures.py        (run after report/make_tables.py)

The notebooks draw their figures for the screen (wide canvases, small fonts); scaled down to the page width their
text becomes unreadable. This script draws the same content again with the canvas size equal to the printed size,
so that 9 pt in matplotlib is about 9 pt on paper. Every plotted value is read from results/tables, results/configs
or results/predictions. Three figures need quantities that were not saved (the depth-3 tree, the Ridge/Lasso
coefficient paths and the Q3 validation predictions); they are refitted here with the frozen settings, and the
script asserts that the refitted models reproduce the saved numbers. No test data are used except the saved test
confusion counts of Question 5. Output: report/figures/*.
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prep  # noqa: E402

TAB, CFG, PRED = ROOT / "results" / "tables", ROOT / "results" / "configs", ROOT / "results" / "predictions"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SEED = prep.SEED
W = 6.9                                   # inches; \linewidth of the report is ~6.5 in -> scale ~0.94
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8, "figure.dpi": 100, "savefig.dpi": 220,
                     "axes.grid": True, "grid.alpha": 0.3})
NAMES = ["LogReg", "NaiveBayes", "kNN", "DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting"]
rd = lambda f, **k: pd.read_csv(TAB / f, **k)


def save(fig, name, pdf=False):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
    if pdf:
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: refitted {a} differs from saved {b}"


# =============================================== Q1 ===============================================
cls = rd("class_distribution.csv", index_col=0)
fig, ax = plt.subplots(figsize=(2.9, 2.5))
ax.bar(["0: no early\nreadmission", "1: readmitted\n<30 days"], cls["count"], color=["#7f8c8d", "#c0392b"])
for i, (c, s) in enumerate(zip(cls["count"], cls["share"])):
    ax.text(i, c, f"{s:.1%}", ha="center", va="bottom")
ax.set_ylabel("encounters"); ax.set_title("Binary target distribution"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, cls["count"].max() * 1.12)
save(fig, "class_distribution")

raw = pd.read_csv(prep.DATA, na_values="?", keep_default_na=False, low_memory=False)
HIDDEN = {"admission_type_id": [5, 6, 8], "discharge_disposition_id": [18, 25, 26],
          "admission_source_id": [9, 15, 17, 20, 21]}
miss = raw.isna().mean() * 100
for c, codes in HIDDEN.items():
    miss[c] += raw[c].isin(codes).mean() * 100
miss = miss[miss > 0].sort_values()
fig, ax = plt.subplots(figsize=(3.8, 2.5))
ax.barh(miss.index, miss.values, color="#2c3e50")
ax.set_xlabel("% of rows"); ax.set_title("Missing values (explicit + hidden)"); ax.tick_params(axis="y", labelsize=7.5)
ax.grid(axis="y", visible=False)
save(fig, "missing_values")

sim = rd("sampling_simulation_raw.csv")
order = list(dict.fromkeys(sim.scheme))
fig, ax = plt.subplots(figsize=(3.3, 2.7))
ax.boxplot([sim.loc[sim.scheme == s, "dev_pp"] for s in order], tick_labels=[s.replace("_", "\n") for s in order])
ax.set_ylabel("|held-out − cohort positive share| (pp)"); ax.set_title(f"20 % held-out set, {sim.rep.nunique()} repetitions")
save(fig, "sampling_deviation_boxplot")

sm = pd.read_csv(TAB / "sampling_small_n.csv", header=[0, 1], index_col=0).astype(float)
sm.index = sm.index.astype(int)
fig, ax = plt.subplots(figsize=(3.3, 2.7))
for s, c in [("random", "#c0392b"), ("stratified", "#2c3e50")]:
    ax.plot(sm.index, sm[("mean_dev_pp", s)], "o-", color=c, label=f"{s}, mean")
    ax.plot(sm.index, sm[("p95_dev_pp", s)], "o--", color=c, alpha=0.6, label=f"{s}, 95th pct")
ax.set_xscale("log"); ax.set_xlabel("cohort size n (held-out = 0.2 n)"); ax.set_ylabel("deviation (pp)")
ax.set_xticks(sm.index, [f"{n:,}" for n in sm.index]); ax.minorticks_off()
ax.set_title("Deviation vs. sample size"); ax.legend(fontsize=7.5)
save(fig, "sampling_small_n")

res = rd("leakage_demo.csv")
exps = list(dict.fromkeys(res.experiment))
x, w = np.arange(len(exps)), 0.38
fig, axes = plt.subplots(1, 2, figsize=(W, 3.1), sharey=True)
for ax, (col, sd, title) in zip(axes, [("cv_roc_auc_mean", "cv_roc_auc_sd", "5-fold CV on training set (mean ± sd)"),
                                       ("val_roc_auc", None, "Validation set")]):
    for j, (proc, color) in enumerate([("VALID", "#2c3e50"), ("INVALID", "#c0392b")]):
        r = res[res.procedure == proc].set_index("experiment").loc[exps]
        ax.bar(x + (j - 0.5) * w, r[col], w, yerr=None if sd is None else r[sd], capsize=2, color=color,
               label=proc + (" (deliberately wrong)" if proc == "INVALID" else ""))
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xticks(x, ["1 prep.\nall rows", "2 select.\nICD", "3 select.\nnoise", "4 future\nfeature"], fontsize=7.5)
    ax.set_title(title); ax.set_ylim(0.45, 0.8); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("ROC-AUC"); axes[0].legend(loc="upper left", fontsize=7.5)
save(fig, "leakage_demo")

# protocol diagram (same content as notebook 05, laid out for the page width)
sz = rd("split_sizes.csv").set_index("split")
n_raw, n_coh = len(raw), int(sz.loc["all", "rows"])


def box(ax, x, y, w, h, text, fc="#ecf0f1", ec="#2c3e50", bold=False, fs=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color="#2c3e50", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, ls=ls, shrinkA=0, shrinkB=0))


fig = plt.figure(figsize=(6.6, 7.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 6.6); ax.set_ylim(0, 7.4); ax.axis("off")
box(ax, 3.3, 7.05, 4.6, 0.45, f"Raw file: diabetic_data.csv  ·  {n_raw:,} encounters, 50 columns", bold=True)
box(ax, 3.3, 6.3, 6.3, 0.72, f"Cohort rule: remove expired / hospice discharges (−{n_raw - n_coh:,})\n"
                             "Stateless cleaning prep.clean(): drop IDs / label / weight, NULL codes → NaN,\n"
                             f"age → index, ICD-9 → 9 groups   ({n_coh:,} rows)")
arrow(ax, 3.3, 6.82, 3.3, 6.66)
box(ax, 3.3, 5.5, 6.3, 0.58, "Split ONCE: StratifiedGroupKFold (group = patient, stratify = target, seed 42)\n"
                             "60 / 20 / 20, saved to results/splits/split_assignment.csv", fc="#d6eaf8")
arrow(ax, 3.3, 5.94, 3.3, 5.79)
X3 = {"train": (1.1, "#d5f5e3"), "val": (3.3, "#fdebd0"), "test": (5.5, "#f5b7b1")}
for s, (xx, fc) in X3.items():
    box(ax, xx, 4.62, 2.0, 0.55, f"{s.upper()}\n{int(sz.loc[s, 'rows']):,} rows · {sz.loc[s, 'positive_share'] * 100:.2f}% pos.",
        fc=fc, bold=True)
    arrow(ax, xx, 5.21, xx, 4.9)
box(ax, 1.1, 3.15, 2.05, 2.05, "Development (Q2–Q4)\nPipeline = learned\npreprocessing + model,\nfitted on training rows\n\n"
                               "5-fold StratifiedGroupKFold\n→ tuning (Q2b, Q4b–d)\n→ fold mean ± sd (Q5a)")
box(ax, 3.3, 3.15, 2.05, 2.05, "Validation use\nmodel comparison (Q2c, Q4e)\nerror analysis (Q2e)\nrobustness (Q5b)\n"
                               "bootstrap (Q5c)\npermutation importance\n(Q4e)\n\nno refitting on these labels")
box(ax, 5.5, 3.15, 2.05, 2.05, "TEST SET\nlocked during\ndevelopment\n\nnot loaded for\nfitting, tuning\nor selection",
    fc="#fadbd8", ec="#c0392b")
for xx in (1.1, 3.3):
    arrow(ax, xx, 4.34, xx, 4.18)
arrow(ax, 5.5, 4.34, 5.5, 4.18, color="#c0392b", ls="--")
arrow(ax, 2.13, 3.15, 2.27, 3.15)
box(ax, 2.2, 1.55, 4.25, 0.62, "FREEZE (Q5d–e): hyperparameters, candidate list,\nselection rule; candidates refitted on training data",
    fc="#d6eaf8")
arrow(ax, 1.1, 2.12, 1.1, 1.87); arrow(ax, 3.3, 2.12, 3.3, 1.87)
box(ax, 5.5, 1.55, 2.05, 0.62, "ONE final evaluation\nof all frozen\ncandidates (Q5e)", fc="#f5b7b1", ec="#c0392b", bold=True)
arrow(ax, 5.5, 2.12, 5.5, 1.87, color="#c0392b"); arrow(ax, 4.33, 1.55, 4.47, 1.55, color="#c0392b")
box(ax, 5.5, 0.72, 2.05, 0.5, "Report test metrics\nno changes afterwards")
arrow(ax, 5.5, 1.24, 5.5, 0.98)
ax.text(0.08, 0.3, "Blue = decisions made once · green / orange = used during development\nred = held out until the end",
        fontsize=7.5, color="#555", va="center")
save(fig, "protocol_diagram", pdf=True)

# =============================================== Q2 ===============================================
tun = rd("q2_tuning.csv")
fig, axes = plt.subplots(1, 3, figsize=(W, 2.9), sharey=True)
t = tun[tun.model == "LogReg"]
for cw, d in t.groupby(t["param_class_weight"].fillna("None")):
    axes[0].errorbar(d["param_C"], d["cv_macro_f1_mean"], d["cv_macro_f1_sd"], marker="o", ms=3, capsize=2, label=f"class_weight={cw}")
axes[0].set_xscale("log"); axes[0].set_xlabel("C (inverse regularisation)"); axes[0].set_title("Logistic Regression")
t = tun[tun.model == "NaiveBayes"]
for r, d in t.groupby("param_representation"):
    axes[1].errorbar(d["param_alpha"], d["cv_macro_f1_mean"], d["cv_macro_f1_sd"], marker="o", ms=3, capsize=2,
                     label=r.replace("categorical_", "Cat. ").replace("bernoulli_onehot", "Bernoulli one-hot").replace("bins", " bins"))
axes[1].set_xscale("log"); axes[1].set_xlabel("alpha (smoothing)"); axes[1].set_title("Naive Bayes")
t = tun[tun.model == "kNN"]
for wt, d in t.groupby("param_weights"):
    axes[2].errorbar(d["param_n_neighbors"], d["cv_macro_f1_mean"], d["cv_macro_f1_sd"], marker="o", ms=3, capsize=2, label=f"weights={wt}")
axes[2].set_xscale("log"); axes[2].set_xlabel("n_neighbors"); axes[2].set_title("k-NN")
for ax in axes:
    ax.legend(fontsize=7, loc="lower right")
axes[0].set_ylabel("CV Macro-F1 (mean ± sd)")
fig.tight_layout(w_pad=0.6); save(fig, "q2_tuning")

q2 = rd("q2_best_configs.csv", index_col=0)
cm2 = rd("q2_confusion_val.csv", index_col=0)


def confusion_panel(ax, counts, title, labels):
    m = np.array(counts, dtype=float).reshape(2, 2)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=m.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(m[i, j]):,}", ha="center", va="center", fontsize=9,
                    color="white" if m[i, j] > 0.5 * m.max() else "black")
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels); ax.grid(False)
    ax.set_xlabel("predicted"); ax.set_title(title, fontsize=8.5)


fig, axes = plt.subplots(1, 4, figsize=(W, 2.15))
for ax, n in zip(axes, ["Dummy", "LogReg", "NaiveBayes", "kNN"]):
    confusion_panel(ax, cm2.loc[n, ["TN", "FP", "FN", "TP"]], f"{n}\n(t = {q2.loc[n, 'threshold']:.2f})", ["0", "1"])
axes[0].set_ylabel("true")
fig.tight_layout(w_pad=0.8); save(fig, "q2_confusion_val")

from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

pv = pd.read_csv(PRED / "q5_val_proba.csv.gz")
q2val = rd("q2_validation_metrics.csv", index_col=0)
fig, axes = plt.subplots(1, 2, figsize=(W, 3.1))
for k, n in enumerate(["Dummy", "LogReg", "NaiveBayes", "kNN"]):
    a = roc_auc_score(pv.y, pv[n]); close(a, q2val.loc[n, "roc_auc"], 6e-5, f"val ROC-AUC {n}")
    f, tp, _ = roc_curve(pv.y, pv[n]); axes[0].plot(f, tp, color=f"C{k}", label=f"{n} (AUC = {a:.3f})")
    if n == "Dummy":
        continue          # a constant score has no PR curve; its baseline is the prevalence line below
    ap = average_precision_score(pv.y, pv[n]); close(ap, q2val.loc[n, "pr_auc"], 6e-5, f"val PR-AUC {n}")
    p, r, _ = precision_recall_curve(pv.y, pv[n])   # last point (recall 0, precision 1) is a convention, not data
    axes[1].plot(r[:-1], p[:-1], color=f"C{k}", drawstyle="steps-post", label=f"{n} (AP = {ap:.3f})")
axes[0].plot([0, 1], [0, 1], ":", color="grey"); axes[0].set_xlabel("false positive rate"); axes[0].set_ylabel("true positive rate")
axes[0].set_title("ROC – validation"); axes[0].legend(fontsize=7.5)
axes[1].axhline(pv.y.mean(), ls=":", color="C0", label=f"Dummy = prevalence ({pv.y.mean():.3f})")
axes[1].set_ylim(0, 1.02)
axes[1].set_xlabel("recall (class 1)"); axes[1].set_ylabel("precision (class 1)"); axes[1].set_title("Precision–recall – validation")
axes[1].legend(fontsize=7.5)
fig.tight_layout(); save(fig, "q2_roc_pr_val")

# =============================================== Q3 ===============================================
cx, lc = rd("q3_complexity.csv"), rd("q3_learning_curves.csv")
fig, axes = plt.subplots(1, 3, figsize=(W, 3.0))
for name, ls, short in [("OLS polynomial", "-", "OLS"), ("Ridge(10) polynomial", "--", "Ridge(10)")]:
    d = cx[cx.curve == name]
    axes[0].plot(d.value, d.train_rmse, "o" + ls, ms=3, color="tab:blue", label=f"{short} train")
    axes[0].plot(d.value, d.cv_rmse, "s" + ls, ms=3, color="tab:orange", label=f"{short} CV")
axes[0].set_yscale("log"); axes[0].set_xticks([1, 2, 3, 4]); axes[0].set_xlabel("polynomial degree")
axes[0].set_ylabel("RMSE ($)"); axes[0].set_title("Linear model (log scale)"); axes[0].legend(fontsize=7)
d = cx[cx.curve == "Decision tree"]
axes[1].plot(d.value, d.train_rmse / 1000, "o-", ms=3, label="train")
axes[1].errorbar(d.value, d.cv_rmse / 1000, d.cv_rmse_sd / 1000, marker="s", ms=3, capsize=2, label="CV")
axes[1].set_xlabel("max_depth"); axes[1].set_ylabel("RMSE (k$)"); axes[1].set_title("Decision tree"); axes[1].legend(fontsize=7)
for (name, d), c in zip(lc.groupby("model", sort=False), ["tab:green", "tab:purple"]):
    short = name.split(" ")[0].replace("RandomForest", "RF")
    axes[2].plot(d.n_train, d.train_rmse / 1000, "o--", ms=3, color=c, label=f"{short} train")
    axes[2].plot(d.n_train, d.cv_rmse / 1000, "s-", ms=3, color=c, label=f"{short} CV")
axes[2].set_ylim(0, 120); axes[2].set_xlabel("training rows"); axes[2].set_ylabel("RMSE (k$)")
axes[2].set_title("Learning curves"); axes[2].legend(fontsize=7, ncol=2, loc="lower right")
fig.tight_layout(w_pad=0.5); save(fig, "q3_complexity_curves")

import regression as rg  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import Lasso, Ridge  # noqa: E402

q3 = json.loads((CFG / "q3_best.json").read_text())
df3 = rg.load(); split3 = rg.load_split(df3)
F3 = [c for c in df3.columns if c != rg.TARGET]
X3_tr, y3_tr = df3.loc[split3 == "train", F3], df3.loc[split3 == "train", rg.TARGET]
X3_va, y3_va = df3.loc[split3 == "val", F3], df3.loc[split3 == "val", rg.TARGET]
alphas = np.logspace(-6, 3, 36)
paths = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for name, est in [("Ridge", Ridge), ("Lasso", Lasso)]:
        rows = []
        for a in alphas:
            m = rg.linear_pipe(est(alpha=a, **({"max_iter": 50_000} if name == "Lasso" else {}))).fit(X3_tr, y3_tr)
            rows.append(pd.Series(m[-1].coef_, index=m[0].get_feature_names_out(), name=a))
        paths[name] = pd.DataFrame(rows)
nz = rd("q3_regularization.csv")
for name in paths:
    close(int((paths[name].abs() > 1e-10).sum(axis=1).iloc[-1]), int(nz[nz.model == name].n_nonzero_coef.iloc[-1]), 0,
          f"{name} non-zero coefficients at alpha=1000")
reg = rd("q3_regularization.csv")
fig, axes = plt.subplots(1, 3, figsize=(W, 3.0))
cols = paths["Ridge"].columns
colors = dict(zip(cols, plt.cm.tab10(np.arange(len(cols)))))
for ax, name in zip(axes[:2], ["Ridge", "Lasso"]):
    P = paths[name]
    for c in cols:
        ax.plot(P.index, P[c], color=colors[c], label=c,
                lw=2.2 if c in ("Latitude", "Longitude", "AveRooms", "AveBedrms") else 1)
    ax.axvline(q3[name]["alpha"], ls=":", color="k", label="CV-selected α")
    ax.set_xscale("log"); ax.set_xlabel("α"); ax.set_title(f"{name} coefficient path")
axes[0].set_ylabel("coefficient (standardised input)")
for name, d in reg.groupby("model"):
    axes[2].plot(d.alpha, d.cv_rmse_mean / 1000, marker=".", label=name)
axes[2].set_xscale("log"); axes[2].set_xlabel("α"); axes[2].set_ylabel("CV RMSE (k$)"); axes[2].set_title("CV error vs α")
axes[2].legend(fontsize=7.5)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.1), frameon=False)
fig.tight_layout(w_pad=0.5); save(fig, "q3_regularization_paths")

q3val = rd("q3_validation_metrics.csv", index_col=0)
ridge = rg.linear_pipe(Ridge(q3["Ridge"]["alpha"])).fit(X3_tr, y3_tr)
rf3 = rg.tree_pipe(RandomForestRegressor(q3["RandomForest"]["n_estimators"], max_features=q3["RandomForest"]["max_features"],
                                         min_samples_leaf=q3["RandomForest"]["min_samples_leaf"], random_state=SEED,
                                         n_jobs=-1)).fit(X3_tr, y3_tr)
pred3 = {"Ridge": ridge.predict(X3_va), "RandomForest": rf3.predict(X3_va)}
for n, p in pred3.items():
    close(rg.scores(y3_va, p)["RMSE"], q3val.loc[n, "val_RMSE"], 1.0, f"Q3 validation RMSE {n}")
fig, axes = plt.subplots(2, 2, figsize=(W, 5.6))
for row, name in enumerate(["Ridge", "RandomForest"]):
    p = pred3[name]; r = y3_va.to_numpy() - p
    ax = axes[row, 0]
    ax.scatter(y3_va, p, s=2, alpha=0.3); ax.plot([0, 5.2], [0, 5.2], "r--", lw=1); ax.axvline(rg.CAP, ls=":", color="grey")
    ax.set_xlabel("actual ($100k)"); ax.set_ylabel("predicted ($100k)"); ax.set_title(f"{name}: predicted vs actual")
    ax = axes[row, 1]
    ax.scatter(p, r, s=2, alpha=0.3); ax.axhline(0, color="r", lw=1)
    ax.set_xlabel("predicted ($100k)"); ax.set_ylabel("residual ($100k)"); ax.set_title(f"{name}: residuals vs predicted")
fig.tight_layout(); save(fig, "q3_residuals")

# =============================================== Q4 ===============================================
dt = rd("q4_tree_tuning.csv", dtype={"depth": str}); dt["depth"] = dt["depth"].fillna("None")
best_c = rd("q4_tree_criterion.csv").iloc[:2].set_index("param_criterion")["oof_macro_f1"].astype(float).idxmax()
fig, axes = plt.subplots(1, 3, figsize=(W, 3.0), sharey=True)
depth_order = ["2", "3", "4", "6", "8", "12", "None"]
for c, ls in [("gini", "-"), ("entropy", "--")]:
    d = dt[(dt.param_criterion == c) & (dt.param_min_samples_leaf == 1) & (dt.param_ccp_alpha == 0)].set_index("depth").loc[depth_order]
    axes[0].plot(range(7), d["train_roc_auc_mean"], ls, color="tab:blue", marker="o", ms=3, label=f"train ({c})")
    axes[0].plot(range(7), d["cv_roc_auc_mean"], ls, color="tab:red", marker="o", ms=3, label=f"OOF ({c})")
axes[0].set_xticks(range(7), depth_order); axes[0].set_xlabel("max_depth"); axes[0].set_ylabel("ROC-AUC")
axes[0].set_title("Depth\n(min leaf 1, no pruning)")
d = dt[(dt.param_criterion == best_c) & (dt.depth == "None") & (dt.param_ccp_alpha == 0)]
axes[1].plot(d["param_min_samples_leaf"], d["train_roc_auc_mean"], "-o", ms=3, color="tab:blue", label="train folds")
axes[1].plot(d["param_min_samples_leaf"], d["cv_roc_auc_mean"], "-o", ms=3, color="tab:red", label="OOF")
axes[1].set_xscale("symlog", linthresh=1); axes[1].set_xlabel("min_samples_leaf"); axes[1].set_title(f"Leaf size\n(no depth limit, {best_c})")
d = dt[(dt.param_criterion == best_c) & (dt.depth == "None") & (dt.param_min_samples_leaf == 1)]
axes[2].plot(d["param_ccp_alpha"].astype(str), d["train_roc_auc_mean"], "-o", ms=3, color="tab:blue", label="train folds")
axes[2].plot(d["param_ccp_alpha"].astype(str), d["cv_roc_auc_mean"], "-o", ms=3, color="tab:red", label="OOF")
axes[2].set_xlabel("ccp_alpha"); axes[2].set_title(f"Cost-complexity pruning\n(no depth limit, {best_c})")
for ax in axes:
    ax.legend(fontsize=7)
fig.tight_layout(w_pad=0.5); save(fig, "q4_tree_complexity")

from sklearn.tree import DecisionTreeClassifier, plot_tree  # noqa: E402

cdf = prep.load_split(prep.load_cohort())
Xc, yc = prep.clean(cdf), cdf["target"].to_numpy()
trm = (cdf["split"] == "train").to_numpy()
X_tr, y_tr = Xc[trm].reset_index(drop=True), yc[trm]
pre = prep.make_preprocessor("ordinal").fit(X_tr, y_tr)
small = DecisionTreeClassifier(criterion=best_c, max_depth=3, min_samples_leaf=200, random_state=SEED).fit(pre.transform(X_tr), y_tr)
leaf_n = pd.Series(small.tree_.n_node_samples)[small.tree_.children_left == -1].sort_values().to_numpy()
assert np.array_equal(leaf_n, np.sort(rd("q4_tree_paths.csv").n_train.to_numpy())), "depth-3 tree differs from the saved paths"
# drawn by hand: plot_tree's fixed layout lets the eight leaf boxes overlap at a readable font size
T, fnames = small.tree_, list(pre.get_feature_names_out())
share = T.value[:, 0, 1] / T.value[:, 0].sum(axis=1)          # class-1 share per node (value holds counts or shares)
frac = T.n_node_samples / T.n_node_samples[0]
pos, leaves = {}, iter(range(8))


def place(node, depth):
    if T.children_left[node] == -1:
        pos[node] = (next(leaves) + 0.5, -depth)
    else:
        place(T.children_left[node], depth + 1); place(T.children_right[node], depth + 1)
        pos[node] = ((pos[T.children_left[node]][0] + pos[T.children_right[node]][0]) / 2, -depth)


place(0, 0)
fig, ax = plt.subplots(figsize=(9.6, 4.4))
ax.set_xlim(-0.05, 8.05); ax.set_ylim(-3.45, 0.4); ax.axis("off")
cmap = plt.get_cmap("RdBu_r")
for node, (xx, yy) in pos.items():
    leaf = T.children_left[node] == -1
    txt = f"n = {frac[node]:.1%}\np = {share[node]:.3f}"
    if leaf:
        txt += "\nclass: " + ("<30d" if share[node] > 0.5 else "no")
    else:
        txt = f"{fnames[T.feature[node]]} ≤ {T.threshold[node]:.1f}\n" + txt
        for child, lab in [(T.children_left[node], "yes"), (T.children_right[node], "no")]:
            cx_, cy_ = pos[child]
            ax.annotate("", xy=(cx_, cy_ + 0.27), xytext=(xx, yy - 0.27), arrowprops=dict(arrowstyle="-|>", lw=0.9))
            ax.text((xx + cx_) / 2 + (0.08 if lab == "no" else -0.08), (yy + cy_) / 2, lab, fontsize=7.5,
                    ha="left" if lab == "no" else "right", color="#444")
    ax.text(xx, yy, txt, ha="center", va="center", fontsize=8, linespacing=1.3,
            bbox=dict(boxstyle="round,pad=0.35", fc=cmap(0.5 + share[node] * 0.6), ec="#333", lw=0.8))
save(fig, "q4_small_tree")

rf = rd("q4_rf_tuning.csv", dtype={"depth": str, "param_max_features": str}); rf["depth"] = rf["depth"].fillna("None")
best4 = json.loads((CFG / "q4_best.json").read_text())
fr = json.loads((CFG / "q5_frozen.json").read_text())
rfp = fr["candidates"]["RandomForest"]["params"]
bd = "None" if rfp["max_depth"] is None else str(rfp["max_depth"])
mf_order = ["sqrt", "0.33", "0.66", "1.0"]
colors = dict(zip(mf_order, ["tab:green", "tab:orange", "tab:purple", "tab:gray"]))
full = rf[rf.param_n_estimators == rf.param_n_estimators.max()]
fig, axes = plt.subplots(1, 3, figsize=(W, 3.1))
for mf in mf_order:
    d = full[full.param_max_features == mf].set_index("depth").loc[["6", "10", "16", "None"]]
    axes[0].plot(range(4), d["cv_roc_auc_mean"], "-o", ms=3, color=colors[mf], label=f"max_features = {mf}")
    axes[0].plot(range(4), d["train_roc_auc_mean"], ":", marker="s", ms=3, color=colors[mf], alpha=0.8)
    d = rf[(rf.depth == bd) & (rf.param_max_features == mf)]
    axes[1].plot(d["param_n_estimators"], d["cv_roc_auc_mean"], "-o", ms=3, color=colors[mf])
    axes[2].plot(d["param_n_estimators"], d["oof_macro_f1"], "-o", ms=3, color=colors[mf])
axes[0].set_xticks(range(4), ["6", "10", "16", "None"]); axes[0].set_xlabel(f"max_depth ({rf.param_n_estimators.max()} trees)")
axes[0].set_ylabel("ROC-AUC"); axes[0].set_title("Depth: OOF (solid)\nvs train folds (dotted)")
for ax, t in zip(axes[1:], ["OOF ROC-AUC", "OOF Macro-F1"]):
    ax.set_xscale("log"); ax.set_xlabel(f"n_estimators (max_depth = {bd})"); ax.set_title(f"Number of trees:\n{t}")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.07), frameon=False)
fig.tight_layout(w_pad=0.5); save(fig, "q4_rf_behaviour")

bt = rd("q4_boosting_tuning.csv")
ada, gb = bt[bt.model == "AdaBoost"], bt[bt.model == "GradientBoosting"]
adp, gbp = fr["candidates"]["AdaBoost"]["params"], fr["candidates"]["GradientBoosting"]["params"]
fig, axes = plt.subplots(1, 3, figsize=(W, 3.1))
for ax, data, title in [(axes[0], ada, "AdaBoost (stumps)"),
                        (axes[1], gb[gb.param_max_depth == gbp["max_depth"]], f"Gradient Boosting (depth {int(gbp['max_depth'])})")]:
    for (lr_, d), c in zip(data.groupby("param_learning_rate"), ["tab:green", "tab:blue", "tab:red"]):
        ax.plot(d["param_n_estimators"], d["cv_roc_auc_mean"], "-o", ms=3, color=c, label=f"lr = {lr_}")
        ax.plot(d["param_n_estimators"], d["train_roc_auc_mean"], ":", color=c)
    ax.set_xscale("log"); ax.set_xlabel("n_estimators"); ax.set_title(title + "\nOOF solid, train dotted"); ax.legend(fontsize=7.5)
axes[0].set_ylabel("ROC-AUC")
sel = {"RandomForest": rf[(rf.depth == bd) & (rf.param_max_features == str(rfp["max_features"]))],
       "AdaBoost": ada[ada.param_learning_rate == adp["learning_rate"]],
       "GradientBoosting": gb[(gb.param_learning_rate == gbp["learning_rate"]) & (gb.param_max_depth == gbp["max_depth"])]}
for (m, d), c in zip(sel.items(), ["tab:green", "tab:orange", "tab:blue"]):
    axes[2].plot(d["param_n_estimators"], d["oof_macro_f1"], "-o", ms=3, color=c, label=m)
axes[2].set_xscale("log"); axes[2].set_xlabel("n_estimators"); axes[2].set_ylabel("OOF Macro-F1")
axes[2].set_title("Bagging vs boosting\n(best configuration of each)"); axes[2].legend(fontsize=7.5)
fig.tight_layout(w_pad=0.5); save(fig, "q4_ensemble_curves")

imp = rd("q4_importance.csv")
fig, axes = plt.subplots(2, 2, figsize=(W, 7.4))
for ax, name in zip(axes.ravel(), ["DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting"]):
    d = imp[imp.model == name]
    top = d.nlargest(12, "perm_auc_drop").feature.tolist()
    top += [f for f in d.nlargest(12, "mdi").feature if f not in top][:4]
    d = d.set_index("feature").loc[top[::-1]]
    yy = np.arange(len(d))
    ax.barh(yy - 0.2, d["mdi"] / d["mdi"].max(), height=0.4, color="tab:gray", label="MDI (train)")
    ax.barh(yy + 0.2, d["perm_auc_drop"] / d["perm_auc_drop"].max(), height=0.4,
            xerr=d["perm_sd"] / d["perm_auc_drop"].max(), color="tab:red", label="permutation ΔAUC (val)")
    ax.set_yticks(yy, d.index, fontsize=7.5); ax.set_title(name); ax.axvline(0, color="k", lw=0.5); ax.grid(axis="y", visible=False)
    ax.set_xlabel("importance / maximum")
axes[0, 0].legend(fontsize=7.5, loc="lower right")
fig.tight_layout(); save(fig, "q4_importance")

# =============================================== Q5 ===============================================
cvf = rd("q5_cv_folds.csv")
dummy = cvf[cvf.model == "Dummy"].macro_f1.mean()
fig, axes = plt.subplots(1, 2, figsize=(W, 3.2))
for ax, m, t in zip(axes, ["macro_f1", "roc_auc"], ["Macro-F1", "ROC-AUC"]):
    for i, n in enumerate(NAMES):
        v = cvf.loc[cvf.model == n, m]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=12, color="tab:gray", zorder=2)
        ax.errorbar(i, v.mean(), v.std(), fmt="o", ms=4, color="tab:red", capsize=3, zorder=3)
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=30, ha="right"); ax.set_title(f"{t}: folds (grey), mean ± sd (red)")
axes[0].axhline(dummy, ls=":", color="k", label=f"Dummy ({dummy:.3f})"); axes[0].legend(fontsize=7.5, loc="center right")
fig.tight_layout(); save(fig, "q5_cv_folds")

rob = rd("q5_robustness.csv")
fig, axes = plt.subplots(1, 2, figsize=(W, 3.1))
for n in NAMES:
    d = rob[rob.model == n]
    axes[0].errorbar(d.missing_rate * 100, d.macro_f1_mean, d.macro_f1_std.fillna(0), marker="o", ms=3, capsize=2, label=n)
    axes[1].errorbar(d.missing_rate * 100, d.roc_auc_mean, d.roc_auc_std.fillna(0), marker="o", ms=3, capsize=2, label=n)
axes[0].axhline(dummy, ls=":", color="k", label="Dummy")
axes[0].set_ylabel("validation Macro-F1 (frozen threshold)"); axes[1].set_ylabel("validation ROC-AUC")
axes[0].set_title("Macro-F1 vs severity (mean ± sd, 5 masks)"); axes[1].set_title("ROC-AUC vs severity")
for ax in axes:
    ax.set_xlabel("share of input cells deleted (%)"); ax.set_xticks([0, 10, 25, 50])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.12), frameon=False)
fig.tight_layout(); save(fig, "q5_robustness")

bs = pd.read_csv(PRED / "q5_bootstrap_resamples.csv.gz")
fig, axes = plt.subplots(1, 2, figsize=(W, 2.8))
for ax, metric, t in zip(axes, ["macro_f1", "roc_auc"], ["Macro-F1", "ROC-AUC"]):
    for (label, b), c in zip(bs.groupby("predictions", sort=False), ["tab:blue", "tab:orange"]):
        d = b[f"GradientBoosting_{metric}"] - b[f"LogReg_{metric}"]
        ax.hist(d, bins=50, alpha=0.55, color=c, label=label)
        for q in np.quantile(d, [0.025, 0.975]):
            ax.axvline(q, color=c, ls="--", lw=1)
    ax.axvline(0, color="k", lw=1)
    ax.set_title(f"GB − LogReg: {t} (95 % interval dashed)"); ax.set_xlabel("difference"); ax.legend(fontsize=7.5)
    ax.tick_params(axis="x", labelsize=7.5)
axes[0].set_ylabel("resamples")
fig.tight_layout(); save(fig, "q5_bootstrap")

dr = rd("q5_sensitivity_dirichlet.csv", index_col=0)
crit = rd("q5_criteria.csv", index_col=0)
sc = crit[[c for c in crit.columns if c.endswith("_scaled")]]
sc.columns = [c.replace("_scaled", "") for c in sc.columns]
fig, axes = plt.subplots(1, 2, figsize=(W, 3.3))
xx = np.arange(len(dr))
axes[0].bar(xx - 0.2, dr.iloc[:, 0], 0.4, label="all weights")
axes[0].bar(xx + 0.2, dr.iloc[:, 1], 0.4, label="near default (±0.10)")
axes[0].set_xticks(xx, dr.index, rotation=30, ha="right"); axes[0].set_ylabel("share of draws selected")
axes[0].set_title("10,000 random weight vectors"); axes[0].legend(fontsize=7.5); axes[0].grid(axis="x", visible=False)
for n in sc.index:
    axes[1].plot(range(sc.shape[1]), sc.loc[n], marker="o", ms=3, label=n, lw=2.2 if n == fr["selected_model"] else 1)
axes[1].set_xticks(range(sc.shape[1]), sc.columns, rotation=30, ha="right"); axes[1].set_ylabel("scaled criterion (1 = best)")
axes[1].set_title("Scaled criteria per candidate")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.12), frameon=False)
fig.tight_layout(); save(fig, "q5_sensitivity")

cmt = rd("q5_confusion_test.csv", index_col=0)
fig, axes = plt.subplots(2, 4, figsize=(W, 4.4))
for ax, n in zip(axes.ravel(), NAMES):
    star = "★ " if n == fr["selected_model"] else ""
    confusion_panel(ax, cmt.loc[n, ["TN", "FP", "FN", "TP"]], f"{star}{n}\n(t = {fr['candidates'][n]['threshold']:.2f})", ["0", "1"])
for ax in axes[:, 0]:
    ax.set_ylabel("true")
axes[1, 3].axis("off")
fig.tight_layout(); save(fig, "q5_confusion_test")
print("all figures written to", OUT)
