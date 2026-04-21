#!/usr/bin/env python3.9
# -*- coding: utf-8 -*-
"""
Breach prediction: five classifiers x three feature sets x SMOTE on/off.
DV: is_major_breach(t+1). 5-fold StratifiedGroupKFold by firm.
Outputs: data/outputs/breach_prediction_results.csv
"""

import sys
import warnings
warnings.filterwarnings("ignore")

# Force unbuffered output so progress is visible when piped
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, precision_recall_curve
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import xgboost as xgb
import lightgbm as lgb

BASE = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/ds_capstone/cyberrisk-nlp")
DATA_OUT = BASE / "data/outputs"

FINANCIAL_CONTROLS = [
    "ln_at", "lev", "roa", "mtb", "mtb_miss",
    "cash", "rd", "rd_miss", "capex", "loss",
    "profit", "ln_mkvalt", "ret", "volat",
]


def load_data():
    print("Loading panel_merged.csv ...", flush=True)
    pm = pd.read_csv(DATA_OUT / "panel_merged.csv")

    print("Loading training_sample.csv ...", flush=True)
    ts = pd.read_csv(DATA_OUT / "training_sample.csv")

    # t+1 target: match breach status at fyear to predictor year fyear-1
    target = ts[["ticker", "fyear", "is_major_breach"]].copy()
    target = target.rename(columns={"fyear": "fyear_t1", "is_major_breach": "breach_t1"})
    target["fyear"] = target["fyear_t1"] - 1

    merged = pm.merge(target[["ticker", "fyear", "breach_t1"]], on=["ticker", "fyear"], how="left")

    sample = merged[
        (merged["fyear"] >= 2014) &
        (merged["fyear"] <= 2023) &
        (~merged["thin_ref"].astype(bool))
    ].copy()
    sample = sample.dropna(subset=["breach_t1"])
    sample["breach_t1"] = sample["breach_t1"].astype(int)

    print(f"Final sample: {len(sample):,} firm-years | "
          f"breach_t1=1: {sample['breach_t1'].sum()} | "
          f"firms: {sample['ticker'].nunique()}", flush=True)
    return sample


def optimal_f1_threshold(y_true, y_prob):
    """Return threshold that maximises F1 on the supplied predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * precision * recall / (precision + recall + 1e-9)
    best_idx = np.argmax(f1s[:-1])        # last element has no threshold
    return thresholds[best_idx], f1s[best_idx]


def evaluate_model(name, smote_flag, feature_set_name, features, X, y, groups):
    """Run 5-fold StratifiedGroupKFold CV, return dict of metrics."""
    cv = StratifiedGroupKFold(n_splits=5)

    roc_aucs, pr_aucs, f1s = [], [], []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), 1):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # Skip fold if test set has only one class (degenerate)
        if len(np.unique(y_te)) < 2:
            continue

        model = build_pipeline(name, smote_flag)
        model.fit(X_tr, y_tr)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_te)[:, 1]
        else:
            y_prob = model.decision_function(X_te)
            y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)

        roc_aucs.append(roc_auc_score(y_te, y_prob))
        pr_aucs.append(average_precision_score(y_te, y_prob))
        _, fold_f1 = optimal_f1_threshold(y_te, y_prob)
        f1s.append(fold_f1)

    return {
        "model": name,
        "smote": smote_flag,
        "feature_set": feature_set_name,
        "roc_auc_mean": np.mean(roc_aucs),
        "roc_auc_std": np.std(roc_aucs),
        "pr_auc_mean": np.mean(pr_aucs),
        "pr_auc_std": np.std(pr_aucs),
        "f1_mean": np.mean(f1s),
        "f1_std": np.std(f1s),
        "n_folds": len(roc_aucs),
    }


def build_pipeline(name, smote_flag):
    clf = _get_classifier(name)
    steps = [("scaler", StandardScaler())]
    if smote_flag:
        steps.append(("smote", SMOTE(random_state=42, k_neighbors=3)))
    steps.append(("clf", clf))
    if smote_flag:
        return ImbPipeline(steps)
    return Pipeline(steps)


def _get_classifier(name):
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                      random_state=42, n_jobs=4)
    if name == "XGBoost":
        return xgb.XGBClassifier(n_estimators=100, learning_rate=0.05,
                                  scale_pos_weight=33,  # ~1:33 imbalance
                                  eval_metric="logloss", random_state=42,
                                  verbosity=0, nthread=4)
    if name == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05,
                                  is_unbalance=True, random_state=42,
                                  n_jobs=4, verbose=-1)
    if name == "LinearSVM":
        base = LinearSVC(class_weight="balanced", max_iter=5000, random_state=42)
        return CalibratedClassifierCV(base, cv=3, n_jobs=4)
    raise ValueError(f"Unknown model: {name}")


def main():
    sample = load_data()

    for col in FINANCIAL_CONTROLS:
        if col in sample.columns:
            med = sample[col].median()
            sample[col] = sample[col].fillna(med)

    feature_sets = {
        "financial_only": FINANCIAL_CONTROLS,
        "cs_score_only": ["cs_score"],
        "cs_score_plus_controls": ["cs_score"] + FINANCIAL_CONTROLS,
    }

    y = sample["breach_t1"].values
    groups = pd.factorize(sample["ticker"])[0]  # integer group id per firm

    model_names = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "LinearSVM"]
    smote_options = [False, True]

    results = []
    total = len(model_names) * len(smote_options) * len(feature_sets)
    run = 0

    for feat_name, feat_cols in feature_sets.items():
        valid_cols = [c for c in feat_cols if c in sample.columns]
        feat_sample = sample.dropna(subset=valid_cols)
        X = feat_sample[valid_cols].values
        y_feat = feat_sample["breach_t1"].values
        groups_feat = pd.factorize(feat_sample["ticker"])[0]

        for smote_flag in smote_options:
            for mname in model_names:
                run += 1
                label = f"[{run}/{total}] {mname} | smote={smote_flag} | {feat_name}"
                print(f"  {label} ...", flush=True)
                row = evaluate_model(mname, smote_flag, feat_name, valid_cols,
                                     X, y_feat, groups_feat)
                results.append(row)

    df = pd.DataFrame(results)
    df = df.sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)

    out_path = DATA_OUT / "breach_prediction_results.csv"
    df.to_csv(out_path, index=False)

    print("\n" + "=" * 90)
    print(f"{'Model':<22} {'SMOTE':<6} {'Feature Set':<26} "
          f"{'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>7}")
    print("=" * 90)
    for _, row in df.iterrows():
        print(f"{row['model']:<22} {str(row['smote']):<6} {row['feature_set']:<26} "
              f"{row['roc_auc_mean']:>7.4f}  {row['pr_auc_mean']:>7.4f}  {row['f1_mean']:>6.4f}")
    print("=" * 90)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
