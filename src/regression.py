"""Shared helpers for Question 3 (numerical regression, California Housing).

Same separation as in ``prep.py``:
* stateless steps (``log1p`` of heavy-tailed ratios) may be applied anywhere,
* learned steps (imputation medians, scaling statistics) live inside sklearn ``Pipeline``s,
  so they are refitted on the training part of every CV fold.
"""
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

from prep import ROOT, SEED

TARGET = "MedHouseVal"
UNIT = 100_000                       # target is in units of $100,000
CAP = 5.0                            # target is censored at 5.00001 (= $500,001)
LOG_COLS = ["AveRooms", "AveBedrms", "Population", "AveOccup"]   # heavy right tails
SPLIT_FILE = ROOT / "results" / "splits" / "q3_split_assignment.csv"


def load():
    """California Housing (20,640 block groups, 8 numeric features). Cached by sklearn after first download."""
    df = fetch_california_housing(as_frame=True).frame
    df.index.name = "row_id"
    return df


def make_split(df, val_size=0.2, test_size=0.2, n_bins=10, seed=SEED):
    """60/20/20 split, stratified on target deciles so the censored top bin is spread evenly."""
    strata = pd.qcut(df[TARGET], n_bins, labels=False, duplicates="drop")
    idx_tmp, idx_te = train_test_split(df.index, test_size=test_size, stratify=strata, random_state=seed)
    idx_tr, idx_va = train_test_split(idx_tmp, test_size=val_size / (1 - test_size),
                                      stratify=strata.loc[idx_tmp], random_state=seed)
    split = pd.Series("train", index=df.index, name="split")
    split.loc[idx_va], split.loc[idx_te] = "val", "test"
    return split


def save_split(split, path=SPLIT_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_frame().to_csv(path, lineterminator="\n")
    # hash with LF line endings so Windows, Linux/Colab and git checkouts give the same value
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_split(df, path=SPLIT_FILE):
    s = pd.read_csv(path, index_col="row_id")["split"]
    assert s.index.equals(df.index), "split file does not match the data"
    return s


def get_folds(n_splits=5, seed=SEED):
    """One KFold object shared by every model, so all candidates see identical folds."""
    return KFold(n_splits, shuffle=True, random_state=seed)


def preprocessor(log=True, degree=1):
    """Leakage-safe numeric pipeline for linear models: impute -> (log1p) -> (poly) -> scale."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log:
        steps.append(("log", ColumnTransformer([("log1p", FunctionTransformer(np.log1p), LOG_COLS)],
                                               remainder="passthrough", verbose_feature_names_out=False)))
    if degree > 1:
        steps += [("scale0", StandardScaler()), ("poly", PolynomialFeatures(degree, include_bias=False))]
    steps.append(("scale", StandardScaler()))
    return Pipeline(steps).set_output(transform="pandas")


def linear_pipe(model, log=True, degree=1):
    return Pipeline([("prep", preprocessor(log, degree)), ("model", model)])


def tree_pipe(model):
    """Trees are invariant to monotone transforms and scaling -> only imputation."""
    return Pipeline([("prep", SimpleImputer(strategy="median")), ("model", model)])


def scores(y, p, dollars=True):
    k = UNIT if dollars else 1
    return {"MAE": mean_absolute_error(y, p) * k,
            "RMSE": mean_squared_error(y, p) ** 0.5 * k,
            "R2": r2_score(y, p)}


def fit_timed(model, X, y):
    t = time.perf_counter(); model.fit(X, y)
    return model, time.perf_counter() - t


def vif(X):
    """Variance inflation factor of each column: 1 / (1 - R^2 of regressing it on the others)."""
    Z = (X - X.mean()) / X.std()
    out = {}
    for c in Z.columns:
        A = np.column_stack([np.ones(len(Z)), Z.drop(columns=c).to_numpy()])
        coef, *_ = np.linalg.lstsq(A, Z[c].to_numpy(), rcond=None)
        r2 = 1 - ((Z[c] - A @ coef) ** 2).sum() / ((Z[c] - Z[c].mean()) ** 2).sum()
        out[c] = 1 / (1 - r2)
    return pd.Series(out, name="VIF")
