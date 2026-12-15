"""Shared code for the loan approval notebooks.

`01_loan_preprocessing_split.ipynb` explains every decision written here and saves the
train/test split (with the cross-validation folds) as parquet files. Each model notebook
(`02_loan_logistic_regression.ipynb`, ...) imports this module, so that every model
uses the same data, preprocessing, folds, metrics and threshold rule.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PREPARED_PATH = PROCESSED_DIR / "loan_data_prepared.csv"   # written by the EDA notebook
TRAIN_PATH = PROCESSED_DIR / "train.parquet"               # written by the preprocessing notebook
TEST_PATH = PROCESSED_DIR / "test.parquet"
MODELS_DIR = PROJECT_ROOT / "models"                       # best hyperparameters of each model
REPORTS_DIR = PROJECT_ROOT / "reports"                     # every combination tried by each search

# ---------------------------------------------------------------- split and folds (01, sections 2 and 8)
TARGET = "loan_status"
RANDOM_STATE = 42          # fixed seed, so that the split and the folds are reproducible
TEST_SIZE = 0.20
N_JOBS = 2
N_FOLDS = 5
FOLD = "fold"              # column of train.parquet with the validation fold of each row (1 to N_FOLDS)

# ---------------------------------------------------------------- features (01, sections 2 and 4)
DROP_ALWAYS = ["person_gender"]                                        # protected characteristic
DROP_CORRELATED = ["person_emp_exp", "cb_person_cred_hist_length"]     # redundant with person_age
DROP_LEAKAGE = ["loan_int_rate"]                                       # set by the lender with the decision
NUMERIC = ["person_age", "person_income", "loan_amnt", "loan_percent_income", "credit_score"]
CATEGORICAL = ["person_education", "loan_intent", "person_home_ownership", "previous_loan_defaults_on_file"]
FEATURES = NUMERIC + CATEGORICAL

# ---------------------------------------------------------------- encoding (01, section 5)
ENCODINGS = ["onehot", "dummies"]
REFERENCE = {   # reference category of each variable for the dummy encoding (the column that is dropped)
    "person_education": "High School",
    "loan_intent": "EDUCATION",
    "person_home_ownership": "RENT",
    "previous_loan_defaults_on_file": "No",
}

# ---------------------------------------------------------------- decisions taken with the logistic regression (02, sections 1 and 2)
ENCODING = "dummies"       # same performance as one-hot, coefficients that can be interpreted
PCA_COMPONENTS = None      # no dimensionality reduction

# ---------------------------------------------------------------- evaluation (02)
THRESHOLD = 0.5            # usual threshold; each model chooses its own with the cost ratio
METRICS = ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "Accuracy"]
GROUPS = ["All applicants", "Without previous defaults"]
COST_RATIO = 9             # README: one wrong approval costs about as much as 9 wrong rejections
COST_RATIOS = [1, 3, 5, 9, 15]                       # sensitivity: other possible ratios
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)   # thresholds tried when choosing one


# ================================================================ preprocessing
def make_encoder(encoding):
    """One-hot keeps one column per category; dummies drop the reference category of each variable."""
    if encoding not in ENCODINGS:
        raise ValueError(f"encoding must be one of {ENCODINGS}")
    drop = None if encoding == "onehot" else [REFERENCE[c] for c in CATEGORICAL]
    return OneHotEncoder(drop = drop, handle_unknown = "ignore", sparse_output = False)


def make_preprocessor(encoding = ENCODING, scale = True, pca = PCA_COMPONENTS, log_income = False):
    """Build an (unfitted) preprocessing pipeline.

    encoding: "onehot" or "dummies".
    scale = True standardises the numeric variables (for models sensitive to the scale).
    pca: None (no reduction), an integer (number of components) or a float in (0, 1) (fraction of variance to keep).
    log_income = True replaces person_income with its logarithm (decided for the logistic regression, 02 section 4.2).
    """
    # no missing values, so no imputation
    if log_income:
        log_step = ColumnTransformer([("log", FunctionTransformer(np.log, feature_names_out = "one-to-one"), ["person_income"])],
                                     remainder = "passthrough", verbose_feature_names_out = False)
        numeric_steps = Pipeline([("log_income", log_step)] + ([("scale", StandardScaler())] if scale else []))
    else:
        numeric_steps = StandardScaler() if scale else "passthrough"

    # Only the listed columns are kept: the dropped variables never reach the model
    columns = ColumnTransformer([
        ("numeric", numeric_steps, NUMERIC),
        ("categorical", make_encoder(encoding), CATEGORICAL),
    ], remainder = "drop", verbose_feature_names_out = False)

    steps = [("columns", columns)]
    if pca is not None:
        steps.append(("pca", PCA(n_components = pca, random_state = RANDOM_STATE)))
    preprocessor = Pipeline(steps)
    preprocessor.set_output(transform = "pandas")
    return preprocessor


def make_pipeline(model, encoding = ENCODING, scale = True, pca = PCA_COMPONENTS, log_income = False):
    """Preprocessing followed by an (unfitted) copy of the model."""
    return Pipeline([
        ("preprocess", make_preprocessor(encoding, scale = scale, pca = pca, log_income = log_income)),
        ("model", clone(model)),
    ])


# ================================================================ data
def folds_to_splits(folds):
    """List of (train positions, validation positions), one per fold, from the fold number of each row."""
    folds = np.asarray(folds)
    return [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(1, N_FOLDS + 1)]


def load_splits():
    """Train and test sets saved by the preprocessing notebook, and the cross-validation folds.

    Returns X_train, X_test, y_train, y_test, cv_splits. cv_splits can be passed as `cv=cv_splits`
    to cross_val_score, cross_val_predict, GridSearchCV, etc.
    """
    if not (TRAIN_PATH.is_file() and TEST_PATH.is_file()):
        raise FileNotFoundError("Splits not found. Run 01_loan_preprocessing_split.ipynb first.")
    train = pd.read_parquet(TRAIN_PATH)
    test = pd.read_parquet(TEST_PATH)
    return (train[FEATURES], test[FEATURES], train[TARGET], test[TARGET], folds_to_splits(train[FOLD]))


def without_default(X):
    """Boolean array: True for the applicants without previous defaults (the difficult group)."""
    return (X["previous_loan_defaults_on_file"] != "Yes").to_numpy()


# ================================================================ evaluation
def fold_summary(results):
    """Mean and population standard deviation across the fixed folds, as in GridSearchCV."""
    def std(values):
        return values.std(ddof=0)

    return results.agg(["mean", std])


def scores(y_true, proba, threshold = THRESHOLD):
    """All the metrics for one set of predicted probabilities."""
    pred = (proba >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Precision": precision_score(y_true, pred, zero_division = 0),
        "Recall": recall_score(y_true, pred, zero_division = 0),
        "F1": f1_score(y_true, pred, zero_division = 0),
        "Accuracy": accuracy_score(y_true, pred),
    }


def evaluate(model, X, y, cv_splits, encoding = ENCODING, scale = True, pca = PCA_COMPONENTS, log_income = False):
    """Train and validate one model on every fold. Returns one row per fold and group of applicants."""
    rows = []
    for k, (tr, va) in enumerate(cv_splits, start = 1):
        pipeline = make_pipeline(model, encoding, scale, pca, log_income)
        pipeline.fit(X.iloc[tr], y.iloc[tr])                  # fitted with the training part only
        proba = pipeline.predict_proba(X.iloc[va])[:, 1]
        y_val, no_default = y.iloc[va].to_numpy(), without_default(X.iloc[va])

        rows.append({"Fold": k, "Group": GROUPS[0], **scores(y_val, proba)})
        rows.append({"Fold": k, "Group": GROUPS[1], **scores(y_val[no_default], proba[no_default])})
    return rows


def decisions(y_true, proba, threshold, ratio = COST_RATIO):
    """Mistakes and cost per application of one threshold (a wrong approval costs `ratio`, a wrong rejection 1)."""
    y_true = np.asarray(y_true)
    pred = np.asarray(proba) >= threshold
    wrong_approvals = int(np.sum(pred & (y_true == 0)))
    wrong_rejections = int(np.sum(~pred & (y_true == 1)))
    return {
        "Approved by the model (%)": 100 * pred.mean(),
        "Wrong approvals": wrong_approvals,
        "Wrong rejections": wrong_rejections,
        "Cost per application": (ratio * wrong_approvals + wrong_rejections) / len(y_true),
    }


# ================================================================ saving the tuning results
def save_search(search, name, *, decision_threshold, cost_ratio, preprocessing = None):
    """Save a fitted GridSearchCV / RandomizedSearchCV in the same format as the other models.

    models/loan_<name>_params.json: winning parameters, optional preprocessing settings,
    the threshold selected on out-of-fold predictions and its cost ratio.
    reports/loan_<name>_trials.csv: one row per combination, with its PR-AUC in each fold.
    """
    MODELS_DIR.mkdir(exist_ok = True)
    REPORTS_DIR.mkdir(exist_ok = True)

    best_params = {key.removeprefix("model__"): value.item() if isinstance(value, np.generic) else value
                   for key, value in search.best_params_.items()}
    params_path = MODELS_DIR / f"loan_{name}_params.json"
    content = {"best_params": best_params, **({"preprocessing": preprocessing} if preprocessing else {})}
    content["decision_threshold"] = float(decision_threshold)
    content["cost_ratio"] = cost_ratio
    params_path.write_text(json.dumps(content, indent = 2) + "\n", encoding = "utf-8")

    results = pd.DataFrame(search.cv_results_)
    trials = pd.DataFrame(results["params"].tolist()).rename(columns = lambda key: key.removeprefix("model__"))
    trials.insert(0, "trial", results.index + 1)
    trials["mean_ap"] = results["mean_test_score"]
    trials["std_ap"] = results["std_test_score"]
    for k in range(search.n_splits_):
        trials[f"fold_{k + 1}_ap"] = results[f"split{k}_test_score"]
    trials["rank"] = results["rank_test_score"]
    trials["mean_fit_time"] = results["mean_fit_time"]
    trials_path = REPORTS_DIR / f"loan_{name}_trials.csv"
    trials.to_csv(trials_path, index = False)

    print(f"Saved {params_path.relative_to(PROJECT_ROOT)} and {trials_path.relative_to(PROJECT_ROOT)} "
          f"({len(trials)} combinations)")
