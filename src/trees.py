"""Helpers for Question 4 (decision trees, bagging, boosting).

Builds on ``evaluation.py`` – same 5 StratifiedGroupKFold folds, OOF probabilities, threshold tuned on
the OOF probabilities to maximise Macro-F1, selection metric = OOF Macro-F1.

Extra pieces needed here:

* **Staged evaluation.** An ensemble with N members contains the ensembles with 25, 50, ... members:
  boosting via ``staged_predict_proba``; a random forest by averaging its first k trees (the trees are
  grown independently, so the first k trees *are* a k-tree forest with the same seed). One fit per fold
  therefore gives the whole n_estimators curve.
* **Training-fold scores** next to the OOF scores, for train-vs-validation (complexity) curves. The
  training-fold Macro-F1 uses the threshold tuned on the OOF probabilities.
* Readable decision paths for ordinal-encoded categoricals and per-tree correlation in a forest.
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

import evaluation as ev


# ---- staged predictions ------------------------------------------------------------------
def _float32(Xt):
    return np.ascontiguousarray(np.asarray(Xt, dtype=np.float32))


def staged_proba(clf, Xt, stages):
    """{n_members: P(y=1)} for every n in ``stages`` (None = the fitted model as it is)."""
    if stages is None:
        return {None: clf.predict_proba(Xt)[:, 1]}
    want, out = set(stages), {}
    if isinstance(clf, RandomForestClassifier):
        Xf, acc = _float32(Xt), 0.0
        for k, tree in enumerate(clf.estimators_, start=1):
            acc = acc + tree.predict_proba(Xf)[:, 1]
            if k in want:
                out[k] = acc / k
    else:                                                    # AdaBoost / GradientBoosting
        for k, p in enumerate(clf.staged_predict_proba(Xt), start=1):
            if k in want:
                out[k] = p[:, 1]
    missing = want - set(out)
    assert not missing, f"model has fewer members than requested stages: {sorted(missing)}"
    return out


def preprocess_folds(preprocessor, X, y, folds):
    """Fit a clone of ``preprocessor`` on each training fold only; transform both parts.

    The preprocessing of the tree models does not depend on the tree's hyperparameters, so it is
    computed once per fold and reused by every configuration (same result, no repeated work).
    """
    out = []
    for a, b in folds:
        pre = clone(preprocessor).fit(X.iloc[a], y[a])
        out.append((pre.transform(X.iloc[a]), pre.transform(X.iloc[b])))
    return out


def cv_staged(model, X, y, folds, stages=None, cache=None):
    """Refit ``model`` (Pipeline: preprocessing ... -> classifier) in every fold.

    With ``cache`` (from ``preprocess_folds``) only the classifier (last step) is refitted and
    ``fit_s`` excludes preprocessing.
    Returns {stage: (oof_proba, [train-fold (idx, proba)])} and per-fold fit seconds.
    """
    keys = [None] if stages is None else list(stages)
    oof = {k: np.full(len(y), np.nan) for k in keys}
    train_parts = {k: [] for k in keys}
    fit_s = []
    for i, (a, b) in enumerate(folds):
        t = time.perf_counter()
        if cache is None:
            m = clone(model).fit(X.iloc[a], y[a])
            fit_s.append(time.perf_counter() - t)
            pre, clf = m[:-1], m[-1]
            Xa, Xb = pre.transform(X.iloc[a]), pre.transform(X.iloc[b])
        else:
            Xa, Xb = cache[i]
            clf = clone(model[-1]).fit(Xa, y[a])
            fit_s.append(time.perf_counter() - t)
        for k, p in staged_proba(clf, Xb, stages).items():
            oof[k][b] = p
        for k, p in staged_proba(clf, Xa, stages).items():
            train_parts[k].append((a, p))
    return {k: (oof[k], train_parts[k]) for k in keys}, fit_s


def summarise(y, p_oof, train_parts, folds):
    """Selection metrics (as in ``evaluation.tune``) + training-fold metrics."""
    thr, f1_best = ev.best_threshold(y, p_oof)
    fs = ev.fold_scores(y, p_oof, folds, thr)
    tr_f1 = [f1_score(y[a], (p >= thr).astype(int), average="macro") for a, p in train_parts]
    tr_auc = [roc_auc_score(y[a], p) for a, p in train_parts]
    return {"oof_macro_f1": f1_best, "threshold": thr,
            "cv_macro_f1_mean": fs["macro_f1"].mean(), "cv_macro_f1_sd": fs["macro_f1"].std(),
            "cv_roc_auc_mean": fs["roc_auc"].mean(), "cv_roc_auc_sd": fs["roc_auc"].std(),
            "cv_pr_auc_mean": fs["pr_auc"].mean(),
            "train_macro_f1_mean": float(np.mean(tr_f1)), "train_roc_auc_mean": float(np.mean(tr_auc))}


def tune_staged(name, build, param_grid, X, y, folds, stages=None, stage_param="n_estimators",
                cache=None, verbose=True):
    """Like ``evaluation.tune`` but with training-fold scores and (optionally) staged ensembles.

    build(**params) -> unfitted Pipeline. With ``stages`` the pipeline is built with
    ``stage_param = max(stages)`` and every smaller stage is read from the same fit.
    ``cache``: per-fold preprocessed data (see ``preprocess_folds``).
    """
    rows = []
    for params in param_grid:
        t = time.perf_counter()
        full = dict(params, **({stage_param: max(stages)} if stages else {}))
        res, fit_s = cv_staged(build(**full), X, y, folds, stages, cache)
        for k, (p, parts) in res.items():
            row = {"model": name, **{f"param_{q}": v for q, v in params.items()}}
            if stages:
                row[f"param_{stage_param}"] = k
            row.update(summarise(y, p, parts, folds))
            row["fit_s_per_fold"] = float(np.mean(fit_s))          # for the largest stage
            rows.append(row)
        if verbose:
            best = max(rows[-len(res):], key=lambda r: r["oof_macro_f1"])
            extra = f" best at {stage_param}={best.get(f'param_{stage_param}')}" if stages else ""
            print(f"{name:12s} {params}  OOF Macro-F1 {best['oof_macro_f1']:.4f}{extra}"
                  f"  ROC-AUC {best['cv_roc_auc_mean']:.4f}  ({time.perf_counter() - t:.0f}s)")
    return pd.DataFrame(rows)


def best_params(table, model):
    """Row with the highest OOF Macro-F1 for ``model`` -> (params dict, row)."""
    t = table[table["model"] == model]
    row = t.loc[t["oof_macro_f1"].idxmax()]
    params = {}
    for c in [c for c in t.columns if c.startswith("param_")]:
        v = row[c]
        if t[c].isna().all():                      # parameter of another model
            continue
        if pd.isna(v):
            v = None
        elif isinstance(v, (float, np.floating)) and float(v).is_integer() and c not in (
                "param_max_features", "param_learning_rate", "param_ccp_alpha"):
            v = int(v)
        elif isinstance(v, np.generic):
            v = v.item()
        params[c[6:]] = v
    return params, row


# ---- interpretation helpers ------------------------------------------------------------------
def category_labels(preprocessor):
    """{feature: [label of code 0, code 1, ...]} for the ordinal-encoded categoricals."""
    ct = preprocessor.named_steps["columns"]
    enc = ct.named_transformers_["cat"].named_steps["encode"]
    cols = list(ct.transformers_[1][2])
    labels = {}
    for j, col in enumerate(cols):
        n_rare = len(enc.infrequent_categories_[j]) if enc.infrequent_categories_[j] is not None else 0
        n = len(enc.categories_[j]) - n_rare + (1 if n_rare else 0)   # rare levels share one code
        codes = np.zeros((n, len(cols)))
        codes[:, j] = np.arange(n)
        labels[col] = [("rare levels" if v == "infrequent_sklearn" else str(v))
                       for v in enc.inverse_transform(codes)[:, j]]
    return labels


def decision_paths(tree, feature_names, cat_labels, parts):
    """One row per leaf: readable rule + class-1 share in each given data part.

    parts: {"train": (Xt, y), ...} with Xt already transformed by the preprocessor.
    """
    t = tree.tree_
    rules = {}

    # constraints per feature along the path: numeric -> (low, high], categorical -> code range
    def walk(node, cons):
        if t.children_left[node] == -1:
            rules[node] = cons
            return
        f, thr = feature_names[t.feature[node]], t.threshold[node]
        lo, hi = cons.get(f, (-np.inf, np.inf))
        walk(t.children_left[node], {**cons, f: (lo, min(hi, thr))})
        walk(t.children_right[node], {**cons, f: (max(lo, thr), hi)})

    def render(f, lo, hi):
        if f in cat_labels:                       # ordinal codes: lo < code <= hi
            labs = [l for i, l in enumerate(cat_labels[f]) if lo < i <= hi]
            return f"{f} in {{{', '.join(labs)}}}"
        if np.isinf(lo):
            return f"{f} <= {hi:.2f}"
        if np.isinf(hi):
            return f"{f} > {lo:.2f}"
        return f"{lo:.2f} < {f} <= {hi:.2f}"

    walk(0, {})
    out = pd.DataFrame({"leaf": list(rules),
                        "rule": [" AND ".join(render(f, *b) for f, b in c.items()) for c in rules.values()]})
    for part, (Xt, yy) in parts.items():
        leaf = tree.apply(_float32(Xt))
        g = pd.DataFrame({"leaf": leaf, "y": yy}).groupby("leaf")["y"]
        out[f"n_{part}"] = out["leaf"].map(g.size()).fillna(0).astype(int)
        out[f"pos_share_{part}"] = out["leaf"].map(g.mean())
    return out.sort_values(f"pos_share_{list(parts)[0]}", ascending=False).reset_index(drop=True)


def forest_diversity(forest, Xt, y, n_trees=100, seed=0):
    """Mean pairwise correlation of per-tree P(y=1), mean single-tree ROC-AUC, forest ROC-AUC."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(forest.estimators_), min(n_trees, len(forest.estimators_)), replace=False)
    Xf = _float32(Xt)
    P = np.vstack([forest.estimators_[i].predict_proba(Xf)[:, 1] for i in idx])
    C = np.corrcoef(P)
    iu = np.triu_indices_from(C, k=1)
    return {"mean_tree_corr": float(np.nanmean(C[iu])),
            "mean_single_tree_auc": float(np.mean([roc_auc_score(y, p) for p in P])),
            "forest_auc": float(roc_auc_score(y, forest.predict_proba(Xt)[:, 1])),
            "mean_tree_depth": float(np.mean([forest.estimators_[i].get_depth() for i in idx])),
            "mean_tree_leaves": float(np.mean([forest.estimators_[i].get_n_leaves() for i in idx]))}


def depth_label(max_depth):
    """max_depth column (NaN = unlimited) -> readable strings "2", "10", "None"."""
    return max_depth.map(lambda v: "None" if pd.isna(v) else str(int(v)))
