"""Finalised classification candidates of Questions 2 and 4, rebuilt from their saved configurations.

The builders reproduce exactly the pipelines of notebooks 06 (Q2) and 08 (Q4); hyperparameters and
decision thresholds are read from ``results/configs/q2_best.json`` and ``q4_best.json``.
"""
import json

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import prep
from prep import SEED

CFG = prep.ROOT / "results" / "configs"


def build_dummy():
    return DummyClassifier(strategy="most_frequent")


def build_lr(C, class_weight):
    return Pipeline([("prep", prep.make_preprocessor("onehot_scaled")),
                     ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000))])


def build_nb(representation, alpha):
    if representation == "bernoulli_onehot":
        return Pipeline([("prep", prep.make_preprocessor("onehot_scaled")),
                         ("clf", BernoulliNB(alpha=alpha, binarize=0.0))])
    bins = int(representation.split("_")[1].removesuffix("bins"))
    return Pipeline([("prep", prep.make_preprocessor("discretized", n_bins=bins)),
                     ("clf", CategoricalNB(alpha=alpha))])


def build_knn(n_neighbors, weights, n_jobs=-1):
    return Pipeline([("prep", prep.make_preprocessor("onehot_scaled")),
                     ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, n_jobs=n_jobs))])


def _ordinal(clf):
    return Pipeline([("prep", prep.make_preprocessor("ordinal")), ("clf", clf)])


def build_dt(**p):
    return _ordinal(DecisionTreeClassifier(random_state=SEED, **p))


def build_rf(n_jobs=-1, **p):
    return _ordinal(RandomForestClassifier(random_state=SEED, n_jobs=n_jobs, **p))


def build_ada(**p):
    return _ordinal(AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=SEED, **p))


def build_gb(**p):
    return _ordinal(GradientBoostingClassifier(random_state=SEED, **p))


# name -> (source question, family, builder, key in the config file)
CANDIDATES = {
    "LogReg":           ("Q2", "linear",        build_lr,  ("q2", "LogReg")),
    "NaiveBayes":       ("Q2", "probabilistic", build_nb,  ("q2", "NaiveBayes")),
    "kNN":              ("Q2", "instance-based", build_knn, ("q2", "kNN")),
    "DecisionTree":     ("Q4", "single tree",   build_dt,  ("q4", "DecisionTree")),
    "RandomForest":     ("Q4", "bagging",       build_rf,  ("q4", "RandomForest")),
    "AdaBoost":         ("Q4", "boosting",      build_ada, ("q4", "AdaBoost")),
    "GradientBoosting": ("Q4", "boosting",      build_gb,  ("q4", "GradientBoosting")),
}


def load_final():
    """{name: {"params", "threshold", "question", "family"}} from the saved configurations."""
    cfg = {"q2": json.loads((CFG / "q2_best.json").read_text()),
           "q4": json.loads((CFG / "q4_best.json").read_text())}
    out = {}
    for name, (q, fam, _, (f, key)) in CANDIDATES.items():
        c = cfg[f][key]
        out[name] = {"params": c["params"], "threshold": float(c["threshold"]), "question": q, "family": fam}
    return out


def build(name, params, **extra):
    return CANDIDATES[name][2](**params, **extra)
