#!/usr/bin/env python3
"""
Fold-safe model evaluation for the technical-debt / future bug-fix study.

Percentile features are fitted using each training fold only. Test observations
are transformed against the corresponding training-fold empirical distribution.
For a project absent from a training fold (e.g. leave-one-project-out), the
training-fold pooled distribution is used. This fallback is explicitly reported.

Outputs:
  model_results_fold_safe.json
  model_predictions_fold_safe.csv
  model_metrics_fold_safe.csv

Run from the repository root:
  python predict_models_fold_safe.py
"""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, balanced_accuracy_score, confusion_matrix
)

PROJECTS = {
    "axios": "axios_lib",
    "express": "express_lib",
    "jquery": "jquery_src",
    "mocha": "mocha_lib",
}
STATIC = [
    "loc", "complexFunctions", "complexityExcess", "maxComplexity",
    "dupLines", "densityComplexity", "densityDuplication"
]
ALL_FEATURES = STATIC + ["priorFixes", "priorCommits"]
PROJECT_DUMMIES = [f"is_{p}" for p in PROJECTS]
WITHIN_PROJECTS = ["axios", "jquery", "mocha"]
N_REPEATS = int(os.environ.get("N_REPEATS", "10"))
RF_TREES = int(os.environ.get("RF_TREES", "200"))
SEEDS = range(N_REPEATS)
N_SPLITS = 5


def load_data():
    frames = []
    for project, stem in PROJECTS.items():
        path = Path("results") / f"{stem}_split24m.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing input CSV: {path}")
        frames.append(pd.read_csv(path).assign(project=project))
    raw = pd.concat(frames, ignore_index=True)
    raw["existsAtHead"] = raw["existsAtHead"].astype(str).str.lower().eq("true")
    d = raw.loc[raw.existsAtHead].copy().reset_index(drop=True)
    d["y"] = (
        d["futureFixes"] >
        d.groupby("project")["futureFixes"].transform("median")
    ).astype(int)
    for project in PROJECTS:
        d[f"is_{project}"] = (d.project == project).astype(int)
    return d


def fold_percentile_transform(train, test, feature_columns):
    """Fit all percentile and score normalisation parameters on train only."""
    train_out = pd.DataFrame(index=train.index)
    test_out = pd.DataFrame(index=test.index)
    fallback_projects = set()

    # Rebuild the debt score using training-fold min/max values. The CSV score
    # was min-max normalised before CV, across the complete project snapshot.
    train_score = pd.Series(index=train.index, dtype=float)
    test_score = pd.Series(index=test.index, dtype=float)
    if "score" in feature_columns:
        global_ranges = {}
        for col in ["densityComplexity", "densityDuplication"]:
            global_ranges[col] = (float(train[col].min()), float(train[col].max()))
        for project in train.project.unique():
            tr_mask = train.project.eq(project)
            ranges = {}
            for col in ["densityComplexity", "densityDuplication"]:
                ranges[col] = (float(train.loc[tr_mask, col].min()),
                               float(train.loc[tr_mask, col].max()))
            cmin, cmax = ranges["densityComplexity"]
            dmin, dmax = ranges["densityDuplication"]
            cn = np.zeros(tr_mask.sum()) if cmax == cmin else (train.loc[tr_mask, "densityComplexity"].to_numpy(float)-cmin)/(cmax-cmin)
            dn = np.zeros(tr_mask.sum()) if dmax == dmin else (train.loc[tr_mask, "densityDuplication"].to_numpy(float)-dmin)/(dmax-dmin)
            train_score.loc[train.index[tr_mask.to_numpy()]] = np.round(100*(.6*cn+.4*dn), 1)

        for project in test.project.unique():
            te_mask = test.project.eq(project)
            tr_same = train.project.eq(project)
            if tr_same.any():
                cmin, cmax = float(train.loc[tr_same, "densityComplexity"].min()), float(train.loc[tr_same, "densityComplexity"].max())
                dmin, dmax = float(train.loc[tr_same, "densityDuplication"].min()), float(train.loc[tr_same, "densityDuplication"].max())
            else:
                cmin, cmax = global_ranges["densityComplexity"]
                dmin, dmax = global_ranges["densityDuplication"]
                fallback_projects.add(project)
            c = test.loc[te_mask, "densityComplexity"].to_numpy(float)
            dup = test.loc[te_mask, "densityDuplication"].to_numpy(float)
            cn = np.zeros(len(c)) if cmax == cmin else (c-cmin)/(cmax-cmin)
            dn = np.zeros(len(dup)) if dmax == dmin else (dup-dmin)/(dmax-dmin)
            test_score.loc[test.index[te_mask.to_numpy()]] = np.round(100*(.6*cn+.4*dn), 1)

    for feature in feature_columns:
        if feature == "score":
            train_vals_all = train_score.to_numpy(float)
            test_vals_all = test_score.to_numpy(float)
        else:
            train_vals_all = train[feature].astype(float).to_numpy()
            test_vals_all = test[feature].astype(float).to_numpy()

        global_sorted = np.sort(train_vals_all)
        # Training rows: rank against their own project's training-fold values.
        for project in train.project.unique():
            tr_mask = train.project.eq(project).to_numpy()
            vals = np.sort(train_vals_all[tr_mask])
            train_out.loc[train.index[tr_mask], f"r_{feature}"] = (
                np.searchsorted(vals, train_vals_all[tr_mask], side="right") / len(vals)
            )
        # Held-out rows: compare only with the corresponding training data.
        for project in test.project.unique():
            te_mask = test.project.eq(project).to_numpy()
            same_project = train.project.eq(project).to_numpy()
            if same_project.any():
                reference = np.sort(train_vals_all[same_project])
            else:
                reference = global_sorted
                fallback_projects.add(project)
            test_out.loc[test.index[te_mask], f"r_{feature}"] = (
                np.searchsorted(reference, test_vals_all[te_mask], side="right") / len(reference)
            )
    return train_out.astype(float), test_out.astype(float), sorted(fallback_projects)


def build_features(train, test, feature_columns):
    tr_rank, te_rank, fallback = fold_percentile_transform(train, test, feature_columns)
    tr = tr_rank.copy()
    te = te_rank.copy()
    for col in PROJECT_DUMMIES:
        tr[col] = train[col].to_numpy()
        te[col] = test[col].to_numpy()
    cols = [f"r_{x}" for x in feature_columns] + PROJECT_DUMMIES
    return tr[cols].to_numpy(float), te[cols].to_numpy(float), fallback, cols


def make_models():
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=0))
    return {
        "M1 File size only (LR)": (lr, ["loc"]),
        "M2 Debt score only (LR)": (lr, ["score"]),
        "M3 Naive Bayes, static metrics": (lambda: GaussianNB(), STATIC),
        "M4 Logistic regression, static metrics": (lr, STATIC),
        "M5 Random forest, static metrics": (
            lambda: RandomForestClassifier(n_estimators=RF_TREES, min_samples_leaf=5, random_state=0, n_jobs=-1), STATIC
        ),
        "M6 Logistic regression, static + history": (lr, ALL_FEATURES),
        "M7 Gradient boosting, static + history": (
            lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=0),
            ALL_FEATURES
        ),
        "M8 Proposed RF, static + history": (
            lambda: RandomForestClassifier(n_estimators=RF_TREES, min_samples_leaf=5, random_state=0, n_jobs=-1),
            ALL_FEATURES
        ),
    }


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else None,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def make_strata(d):
    # Preserve project/class strata where possible. Rare strata are pooled by
    # class so StratifiedKFold does not receive singleton strata.
    s = d.project.astype(str) + "_" + d.y.astype(str)
    counts = s.value_counts()
    return s.where(s.map(counts) >= N_SPLITS, "rare_" + d.y.astype(str))


def main():
    d = load_data()
    y = d.y.to_numpy(int)
    models = make_models()
    strata = y  # stratify on the binary outcome; rare project/class cells are too small for 5 folds
    all_prob = {}
    per_model = {}
    fallback_log = {}

    for name, (factory, features) in models.items():
        run_probs = []
        run_metrics = []
        for seed in SEEDS:
            prob = np.zeros(len(d), dtype=float)
            splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            for fold, (tr_idx, te_idx) in enumerate(splitter.split(d, strata), start=1):
                train, test = d.iloc[tr_idx], d.iloc[te_idx]
                Xtr, Xte, fallback, cols = build_features(train, test, features)
                if fallback:
                    fallback_log.setdefault(name, []).append(
                        {"seed": seed, "fold": fold, "projects_using_global_train_cdf": fallback}
                    )
                model = factory()
                model.fit(Xtr, y[tr_idx])
                prob[te_idx] = model.predict_proba(Xte)[:, 1]
            run_probs.append(prob)
            run_metrics.append(metrics(y, prob))
        mean_prob = np.mean(run_probs, axis=0)
        all_prob[name] = mean_prob
        per_model[name] = {
            "mean_metrics_across_repeats": {
                key: float(np.nanmean([m[key] for m in run_metrics if m[key] is not None]))
                for key in run_metrics[0]
            },
            "sd_metrics_across_repeats": {
                key: (float(np.nanstd([m[key] for m in run_metrics if m[key] is not None], ddof=1))
                      if N_REPEATS > 1 and any(m[key] is not None for m in run_metrics) else None)
                for key in run_metrics[0]
            },
            "metrics_on_mean_probability": metrics(y, mean_prob),
            "confusion_matrix_on_mean_probability": confusion_matrix(y, mean_prob >= .5).tolist(),
            "per_project_auc_on_mean_probability": {
                p: metrics(d.loc[d.project.eq(p), "y"].to_numpy(),
                           mean_prob[d.project.eq(p).to_numpy()])["auc"]
                for p in PROJECTS
            },
        }

    # Leave-one-project-out evaluation. An unseen test project is ranked using
    # the pooled training-fold empirical CDF; this is a true transfer setting.
    loo_results = {}
    logo = LeaveOneGroupOut()
    for name, (factory, features) in models.items():
        project_predictions = {}
        for tr_idx, te_idx in logo.split(d, y, d.project):
            train, test = d.iloc[tr_idx], d.iloc[te_idx]
            Xtr, Xte, fallback, cols = build_features(train, test, features)
            model = factory()
            model.fit(Xtr, y[tr_idx])
            prob = model.predict_proba(Xte)[:, 1]
            project = test.project.iloc[0]
            project_predictions[project] = {
                "n": int(len(te_idx)),
                "positive": int(y[te_idx].sum()),
                "auc": metrics(y[te_idx], prob)["auc"],
                "fallback_to_pooled_training_distribution": project in fallback,
            }
        loo_results[name] = project_predictions

    # Weighted within-project AUC excluding express, which has only six files.
    within_auc = {}
    for name, prob in all_prob.items():
        numerator = denominator = 0.0
        components = {}
        for project in WITHIN_PROJECTS:
            mask = d.project.eq(project).to_numpy()
            auc = metrics(y[mask], prob[mask])["auc"]
            components[project] = auc
            if auc is not None:
                numerator += mask.sum() * auc
                denominator += mask.sum()
        within_auc[name] = {
            "weighted_auc": float(numerator / denominator),
            "project_auc": components,
            "projects_included": WITHIN_PROJECTS,
        }

    pred_frame = d[["project", "file", "futureFixes", "y"]].copy()
    for name, prob in all_prob.items():
        pred_frame[name] = prob
    pred_frame.to_csv("model_predictions_fold_safe.csv", index=False)

    metrics_rows = []
    for name, values in per_model.items():
        row = {"model": name, **values["mean_metrics_across_repeats"],
               "within_project_weighted_auc": within_auc[name]["weighted_auc"]}
        metrics_rows.append(row)
    pd.DataFrame(metrics_rows).to_csv("model_metrics_fold_safe.csv", index=False)

    result = {
        "evaluation": {
            "n_files": int(len(d)),
            "positive_labels": int(y.sum()),
            "negative_labels": int((y == 0).sum()),
            "project_counts": d.groupby("project").y.agg(n="size", positives="sum").to_dict("index"),
            "cv": f"{N_REPEATS} repeats of 5-fold stratified CV; fold-specific empirical-CDF percentile features",
            "threshold": 0.5,
            "within_project_auc_excludes": ["express (only six retained files)"],
            "unseen_project_transform": "pooled training-fold empirical CDF in leave-one-project-out evaluation",
        },
        "models": per_model,
        "within_project_auc": within_auc,
        "leave_one_project_out": loo_results,
        "fold_fallback_log": fallback_log,
        "feature_columns": {
            name: [f"r_{x}" for x in features] + PROJECT_DUMMIES
            for name, (_, features) in models.items()
        },
    }
    Path("model_results_fold_safe.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["evaluation"], indent=2))
    print("\nModel metrics (mean across repeats):")
    print(pd.DataFrame(metrics_rows).round(4).to_string(index=False))
    print("\nWithin-project weighted AUC:")
    for name, values in within_auc.items():
        print(f"{name}: {values['weighted_auc']:.4f} {values['project_auc']}")
    print("\nSaved: model_results_fold_safe.json, model_predictions_fold_safe.csv, model_metrics_fold_safe.csv")


if __name__ == "__main__":
    main()
