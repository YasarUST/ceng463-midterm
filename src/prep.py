"""Shared data loading and leakage-safe preprocessing for the CENG 463 take-home.

Two kinds of steps are kept strictly apart:

1. ``clean()`` – *stateless*, row-by-row rules (code look-ups, ICD-9 grouping, type fixes).
   Each output row depends only on the same input row, nothing is estimated from the data,
   so it may be applied to every split.
2. ``make_preprocessor()`` – *learned* steps (imputation values, scaling statistics,
   category vocabularies, near-constant filtering, bin edges). They are sklearn transformers
   and must only be fitted on training data – in practice by placing them inside a
   ``Pipeline`` together with the model, so cross-validation refits them in every fold.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "diabetic_data.csv"
SPLIT_FILE = ROOT / "results" / "splits" / "split_assignment.csv"

EXPIRED_HOSPICE = [11, 13, 14, 19, 20, 21]
# Codes that mean "NULL / not available / not mapped" (IDs_mapping.csv)
HIDDEN_MISSING = {
    "admission_type_id": [5, 6, 8],
    "discharge_disposition_id": [18, 25, 26],
    "admission_source_id": [9, 15, 17, 20, 21],
}

# ---- column groups after clean() --------------------------------------------------------
NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
           "age"]                       # age: ordinal bracket index 0..9, treated as numeric
MEDS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
        "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
        "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
        "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
        "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
CATEGORICAL = ["race", "gender", "payer_code", "medical_specialty",
               "admission_type_id", "discharge_disposition_id", "admission_source_id",
               "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult",
               "change", "diabetesMed"] + MEDS
DROPPED = {"encounter_id": "identifier",
           "patient_nbr": "identifier (kept separately as split group)",
           "weight": "~97% missing",
           "readmitted": "original label"}


# ---- loading -----------------------------------------------------------------------------
def load_cohort(path=DATA):
    """Raw file -> study cohort (expired/hospice removed) with binary ``target``."""
    df = pd.read_csv(path, na_values="?", keep_default_na=False, low_memory=False)
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_HOSPICE)].reset_index(drop=True)
    df["target"] = (df["readmitted"] == "<30").astype(int)
    return df


def load_split(df, split_file=SPLIT_FILE):
    """Attach the fixed train/val/test assignment from notebook 02."""
    s = pd.read_csv(split_file, usecols=["encounter_id", "split"])
    out = df.merge(s, on="encounter_id", how="left", validate="one_to_one")
    assert out["split"].notna().all(), "rows without split assignment"
    return out


# ---- stateless cleaning ------------------------------------------------------------------
def icd9_group(code):
    """ICD-9 code -> broad disease group (grouping of Strack et al., 2014, Table 2)."""
    if pd.isna(code):
        return np.nan
    code = str(code)
    if code[0] in "VE":
        return "Other"
    v = float(code)
    if 390 <= v <= 459 or int(v) == 785:
        return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786:
        return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787:
        return "Digestive"
    if int(v) == 250:
        return "Diabetes"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def clean(df):
    """Stateless, row-wise cleaning. Returns features X (no target, no IDs)."""
    X = df.drop(columns=[c for c in list(DROPPED) + ["target", "split"] if c in df.columns]).copy()
    for col, codes in HIDDEN_MISSING.items():          # hidden missing -> NaN
        X[col] = X[col].where(~X[col].isin(codes)).astype("Int64").astype(str).replace("<NA>", np.nan)
    X["gender"] = X["gender"].replace("Unknown/Invalid", np.nan)
    X["age"] = X["age"].str.extract(r"\[(\d+)-")[0].astype(float) / 10   # "[70-80)" -> 7
    for c in ["diag_1", "diag_2", "diag_3"]:
        X[c] = X[c].map(icd9_group)
    return X[NUMERIC + CATEGORICAL]


# ---- learned preprocessing ---------------------------------------------------------------
class NearConstantDropper(BaseEstimator, TransformerMixin):
    """Drop columns whose most frequent value covers >= ``threshold`` of the *training* rows."""

    def __init__(self, threshold=0.99):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        top = X.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
        self.keep_ = top.index[top < self.threshold].tolist()
        self.dropped_ = top.index[top >= self.threshold].tolist()
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.keep_, dtype=object)


def _cat_cols(X):
    return [c for c in X.columns if c in CATEGORICAL]


def _num_cols(X):
    return [c for c in X.columns if c in NUMERIC]


def make_preprocessor(kind="onehot_scaled", near_constant=0.99, min_frequency=50, n_bins=5):
    """Build an *unfitted* preprocessing pipeline.

    kind
      "onehot_scaled" – median impute (+ missing indicators) & standardise numerics;
                        constant impute & one-hot categoricals. For distance/gradient-based
                        models: Logistic Regression, k-NN.
      "ordinal"       – median impute numerics, no scaling; ordinal-encode categoricals.
                        For tree models (split thresholds are scale-invariant).
      "discretized"   – numerics binned into quantiles, every feature ordinal-encoded.
                        For Categorical Naive Bayes (needs discrete features).

    Unknown categories at transform time:
      one-hot   -> grouped with the infrequent level (or all-zeros if no infrequent level);
      ordinal   -> code -1 (trees), or the reserved "rare/unknown" code (Naive Bayes).
    """
    cat_impute = SimpleImputer(strategy="constant", fill_value="missing")
    if kind == "onehot_scaled":
        num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
        cat = Pipeline([("impute", cat_impute),
                        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                 min_frequency=min_frequency,
                                                 sparse_output=False))])
    elif kind == "ordinal":
        num = SimpleImputer(strategy="median")
        cat = Pipeline([("impute", cat_impute),
                        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                  unknown_value=-1,
                                                  min_frequency=min_frequency))])
    elif kind == "discretized":
        num = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                                 strategy="quantile",
                                                 quantile_method="averaged_inverted_cdf"))])
        # unknown -> the infrequent code, so CategoricalNB never sees an unseen index
        cat = Pipeline([("impute", cat_impute),
                        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                  unknown_value=np.nan,
                                                  min_frequency=min_frequency)),
                        ("unknown_to_rare", SimpleImputer(strategy="constant", fill_value=-1)),
                        ("shift", _ShiftNonNegative())])
    else:
        raise ValueError(kind)

    ct = ColumnTransformer([("num", num, _num_cols), ("cat", cat, _cat_cols)],
                           verbose_feature_names_out=False)
    return Pipeline([("near_constant", NearConstantDropper(near_constant)), ("columns", ct)])


class _ShiftNonNegative(BaseEstimator, TransformerMixin):
    """-1 (unknown / rare) -> 0, real codes shifted by +1, so all codes are >= 0."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X) + 1

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
