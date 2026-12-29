"""
feature_selection.py
====================

Modular feature-selection module, converted from ``feature-selection.ipynb``
and extended with additional selection techniques.

Notebook methods ported
-----------------------
1.  ``correlation_with_target``       - Pearson correlation with the target.
2.  ``random_forest_importance``      - RandomForest feature importances.
3.  ``gradient_boosting_importance``  - GradientBoosting feature importances.
4.  ``permutation_importance_scores`` - Permutation importance (held-out split).
5.  ``lasso_coefficients``            - LASSO coefficients (regression only).
6.  ``rfe_selection``                 - RFE (notebook bug fixed: a real
                                        ``n_features_to_select`` parameter,
                                        defaulting to half the features).
7.  ``linear_regression_weights``     - Linear model coefficients on scaled data.

Additional methods (not in the notebook)
-----------------------------------------
8.  ``mutual_info``                   - Mutual information (replaces the
                                        notebook's SHAP step; the SHAP package
                                        is outside the allowed dependency set
                                        of numpy/pandas/scipy/sklearn/
                                        matplotlib).
9.  ``variance_threshold``           - Variance-based filtering.
10. ``correlation_filter``           - Drop redundant features correlated with
                                        each other above a threshold.
11. ``chi_square``                   - Chi-squared test (classification only,
                                        non-negative features required).
12. ``anova_f_test``                 - ANOVA F-test (classification) /
                                        F-regression test (regression).
13. ``rfe_cv``                       - RFECV with cross-validated scoring.
14. ``tree_importance``              - DecisionTree / ExtraTrees importances.
15. ``sequential_feature_selection`` - Forward / backward sequential selection.
16. ``logistic_regression_weights``  - L1-penalized logistic regression
                                        coefficients (classification only;
                                        analogue of the notebook's linear
                                        regression weights).
17. ``xgb_importance``               - XGBoost feature importances (optional
                                        dependency, guarded import).
18. ``lgbm_importance``             - LightGBM feature importances (optional
                                        dependency, guarded import).

Common interface
----------------
Every method function takes ``(X, y, task, ...)`` where ``X`` is a numeric
DataFrame and ``y`` the target, and returns a DataFrame with columns::

    feature   - column name
    score     - raw method score (higher = more important)
    rank      - 1 = best
    selected  - boolean, whether the method keeps the feature

``finalize_features`` runs a set of methods, normalizes each score column to
sum 1 (the notebook's cell-43 semantics), averages them (cell 44), counts
votes across methods, and returns the final feature list plus a summary
DataFrame. Optional CSV export of the results is supported.

Missing values
--------------
This module does NOT impute. ``validate_inputs`` raises ``ValueError`` if
``X`` or ``y`` contain NaN/inf, and object-dtype columns are rejected with a
pointer to ``feature_encoding.py`` (or use ``prepare_features`` below, which
ordinal-encodes object columns for you, mirroring the notebook's label-encoding
cell).

Usage example
-------------
>>> from feature_selection import prepare_features, finalize_features
>>> X, y = prepare_features(df, target="price")
>>> final_features, summary = finalize_features(X, y, task="regression", top_k=10)
"""

import logging
import os
from typing import Callable, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import (
    RFECV,
    RFE,
    SelectKBest,
    SequentialFeatureSelector,
    VarianceThreshold,
    chi2,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (
    Lasso,
    LinearRegression,
    LogisticRegression,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Optional boosting libraries (guarded so the module imports without them).
try:
    from xgboost import XGBClassifier, XGBRegressor
    _HAS_XGB = True
except ImportError:  # pragma: no cover - depends on environment
    _HAS_XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    _HAS_LGBM = True
except ImportError:  # pragma: no cover - depends on environment
    _HAS_LGBM = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

__all__ = [
    "validate_inputs",
    "prepare_features",
    "correlation_with_target",
    "random_forest_importance",
    "gradient_boosting_importance",
    "permutation_importance_scores",
    "lasso_coefficients",
    "rfe_selection",
    "linear_regression_weights",
    "variance_threshold",
    "correlation_filter",
    "chi_square",
    "anova_f_test",
    "mutual_info",
    "rfe_cv",
    "tree_importance",
    "sequential_feature_selection",
    "logistic_regression_weights",
    "xgb_importance",
    "lgbm_importance",
    "finalize_features",
    "plot_score_summary",
]

_RESULT_COLUMNS = ["feature", "score", "rank", "selected"]


# ---------------------------------------------------------------------------
# Input validation and helpers
# ---------------------------------------------------------------------------

def validate_inputs(X: pd.DataFrame, y: Union[pd.Series, np.ndarray], task: str) -> None:
    """
    Validate feature matrix, target and task label.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix. Must be fully numeric with no NaN/inf values.
    y : array-like
        Target vector. No NaN allowed.
    task : str
        Either ``"regression"`` or ``"classification"``.

    Raises
    ------
    ValueError
        On invalid task label, non-numeric or non-finite X, NaN y,
        or length mismatch.
    """
    if task not in ("regression", "classification"):
        raise ValueError(f"task must be 'regression' or 'classification', got {task!r}.")

    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas DataFrame.")

    obj_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if obj_cols:
        raise ValueError(
            f"X contains non-numeric columns {obj_cols}. Encode them first "
            f"(e.g. feature_encoding.py) or use prepare_features()."
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "X contains NaN or infinite values. Impute them first "
            "(e.g. missing_handler.py); this module does not impute."
        )

    y_arr = np.asarray(y, dtype=float)
    if y_arr.ndim != 1:
        raise ValueError("y must be one-dimensional.")
    if not np.isfinite(y_arr).all():
        raise ValueError("y contains NaN or infinite values.")
    if len(y_arr) != len(X):
        raise ValueError(
            f"X and y length mismatch: {len(X)} rows in X, {len(y_arr)} in y."
        )


def _infer_task(y: Union[pd.Series, np.ndarray]) -> str:
    """
    Heuristically infer the task type from the target vector.

    Integer-valued targets with few unique values (<= 30 and less than 5% of
    rows) are treated as classification; anything else as regression.
    """
    y_arr = np.asarray(y)
    uniq = np.unique(y_arr[~pd.isna(y_arr)])
    if (
        np.all(np.mod(y_arr[~pd.isna(y_arr)], 1) == 0)
        and len(uniq) <= 30
        and len(uniq) <= 0.05 * len(y_arr)
    ):
        return "classification"
    return "regression"


def _rank_and_flag(
    feature: pd.Series,
    score: np.ndarray,
    selected: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Build the standard 4-column result frame.

    Rows are sorted by absolute score descending; ``rank`` is 1-based
    (1 = best); ``selected`` defaults to a top-half cut if not supplied.
    """
    score = np.asarray(score, dtype=float)
    df = pd.DataFrame({"feature": feature.to_numpy(), "score": score})
    df = df.sort_values("score", ascending=False, kind="mergesort").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    if selected is None:
        selected = df["rank"].values <= max(1, len(df) // 2)
    df["selected"] = np.asarray(selected, dtype=bool)
    return df[_RESULT_COLUMNS]


def _check_task(task: str, required: str, method_name: str) -> None:
    """Raise if ``task`` does not match the method's supported task."""
    if task != required:
        raise ValueError(
            f"{method_name} is only supported for task={required!r}, got task={task!r}."
        )


def _estimator_pair(task: str, clf, reg):
    """Return the classification or regression estimator instance."""
    return clf(random_state=42) if task == "classification" else reg(random_state=42)


# ---------------------------------------------------------------------------
# prepare_features: reusable notebook preprocessing (cells 19-23)
# ---------------------------------------------------------------------------

def prepare_features(
    df: pd.DataFrame,
    target: str,
    drop_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split ``df`` into an ordinal-encoded X and target y.

    Mirrors the notebook's label-encoding cell: object-dtype columns are
    ordinal-encoded with sklearn's ``OrdinalEncoder``; numeric columns pass
    through unchanged. The input DataFrame is not mutated.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    target : str
        Name of the target column.
    drop_columns : list of str, optional
        Extra columns to drop before splitting (e.g. high-cardinality IDs
        such as ``society`` or leakage columns such as ``price_per_sqft``).

    Returns
    -------
    X : pd.DataFrame
        Encoded feature matrix.
    y : pd.Series
        Target vector.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame.")

    data = df.copy()
    if drop_columns:
        missing = [c for c in drop_columns if c not in data.columns]
        if missing:
            logger.warning("Columns %s not found; skipping drop.", missing)
        data = data.drop(columns=[c for c in drop_columns if c in data.columns])

    if data[target].dtype == object:
        raise ValueError(
            f"Target column '{target}' is non-numeric; encode it before selection."
        )
    if data.isna().any().any():
        raise ValueError(
            "Input contains NaN values. Impute them first (e.g. "
            "missing_handler.py); this module does not impute."
        )

    y = data[target].copy()
    X = data.drop(columns=[target])

    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    if len(cat_cols):
        X[cat_cols.tolist()] = OrdinalEncoder().fit_transform(X[cat_cols])
        logger.info("Ordinal-encoded columns: %s", cat_cols.tolist())

    return X, y


# ---------------------------------------------------------------------------
# Notebook method 1: correlation with target
# ---------------------------------------------------------------------------

def correlation_with_target(
    X: pd.DataFrame, y: Union[pd.Series, np.ndarray], task: str = "regression"
) -> pd.DataFrame:
    """
    Absolute Pearson correlation of each feature with the target
    (notebook cell 24, ``corr_coeff``).

    Works for both tasks; for classification the target should be
    ordinal/integer encoded.
    """
    validate_inputs(X, y, task)
    y_series = pd.Series(np.asarray(y, dtype=float))
    scores = [
        abs(float(np.corrcoef(X[col].to_numpy(dtype=float), y_series)[0, 1]))
        if X[col].std() > 0
        else 0.0
        for col in X.columns
    ]
    return _rank_and_flag(X.columns, scores)


# ---------------------------------------------------------------------------
# Notebook method 2: RandomForest importance
# ---------------------------------------------------------------------------

def random_forest_importance(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    n_estimators: int = 100,
) -> pd.DataFrame:
    """
    RandomForest feature importances (notebook cell 26, ``rf_importance``).
    """
    validate_inputs(X, y, task)
    model = _estimator_pair(task, RandomForestClassifier, RandomForestRegressor)
    model.n_estimators = n_estimators
    model.fit(X, y)
    return _rank_and_flag(X.columns, model.feature_importances_)


# ---------------------------------------------------------------------------
# Notebook method 3: GradientBoosting importance
# ---------------------------------------------------------------------------

def gradient_boosting_importance(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
) -> pd.DataFrame:
    """
    GradientBoosting feature importances (notebook cell 28, ``gb_importance``).
    """
    validate_inputs(X, y, task)
    model = _estimator_pair(task, GradientBoostingClassifier, GradientBoostingRegressor)
    model.fit(X, y)
    return _rank_and_flag(X.columns, model.feature_importances_)


# ---------------------------------------------------------------------------
# Notebook method 4: permutation importance
# ---------------------------------------------------------------------------

def permutation_importance_scores(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    n_repeats: int = 30,
    test_size: float = 0.2,
) -> pd.DataFrame:
    """
    Permutation importance of a RandomForest on a held-out split
    (notebook cell 30, ``permutation_importance``), averaged over repeats.
    """
    validate_inputs(X, y, task)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    model = _estimator_pair(task, RandomForestClassifier, RandomForestRegressor)
    model.n_estimators = 100
    model.fit(X_tr, y_tr)
    perm = permutation_importance(
        model, X_te, y_te, n_repeats=n_repeats, random_state=42
    )
    return _rank_and_flag(X.columns, perm.importances_mean)


# ---------------------------------------------------------------------------
# Notebook method 5: LASSO coefficients (regression only)
# ---------------------------------------------------------------------------

def lasso_coefficients(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    alpha: float = 0.01,
) -> pd.DataFrame:
    """
    Absolute LASSO coefficients on standardized features
    (notebook cell 32, ``lasso_coeff``). Regression only; for classification
    use ``logistic_regression_weights``.
    """
    _check_task(task, "regression", "lasso_coefficients")
    validate_inputs(X, y, task)
    X_scaled = StandardScaler().fit_transform(X)
    model = Lasso(alpha=alpha, random_state=42)
    model.fit(X_scaled, y)
    return _rank_and_flag(X.columns, np.abs(model.coef_))


# ---------------------------------------------------------------------------
# Notebook method 6: RFE (bug fixed)
# ---------------------------------------------------------------------------

def rfe_selection(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    n_features_to_select: Optional[int] = None,
) -> pd.DataFrame:
    """
    Recursive Feature Elimination with a RandomForest base estimator
    (notebook cell 34, ``rfe_score``).

    The notebook fit RFE with ``n_features_to_select=X.shape[1]``, which
    keeps every feature; here the count is a real parameter defaulting to
    half the features. Score is ``1 / ranking`` so all features get a
    comparable score.
    """
    validate_inputs(X, y, task)
    if n_features_to_select is None:
        n_features_to_select = max(1, X.shape[1] // 2)
    n_features_to_select = int(n_features_to_select)
    if not 1 <= n_features_to_select <= X.shape[1]:
        raise ValueError(
            f"n_features_to_select must be in [1, {X.shape[1]}], got {n_features_to_select}."
        )
    estimator = _estimator_pair(task, RandomForestClassifier, RandomForestRegressor)
    selector = RFE(
        estimator, n_features_to_select=n_features_to_select, step=1
    ).fit(X, y)
    scores = 1.0 / selector.ranking_.astype(float)
    return _rank_and_flag(X.columns, scores, selected=selector.support_)


# ---------------------------------------------------------------------------
# Notebook method 7: linear regression weights
# ---------------------------------------------------------------------------

def linear_regression_weights(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
) -> pd.DataFrame:
    """
    Linear model coefficients on standardized features
    (notebook cell 36, ``reg_coeffs``). For classification, an L2
    LogisticRegression is used and the class-1 coefficient magnitude
    is reported.
    """
    validate_inputs(X, y, task)
    X_scaled = StandardScaler().fit_transform(X)
    if task == "classification":
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_scaled, y)
        coef = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
    else:
        model = LinearRegression()
        model.fit(X_scaled, y)
        coef = model.coef_
    return _rank_and_flag(X.columns, np.abs(coef))


# ---------------------------------------------------------------------------
# Additional methods
# ---------------------------------------------------------------------------

def mutual_info(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Mutual information between each feature and the target.

    Included as the model-free substitute for the notebook's SHAP step
    (SHAP is a separate package outside this module's dependency set).
    """
    validate_inputs(X, y, task)
    func = mutual_info_classif if task == "classification" else mutual_info_regression
    mi = func(X, y, random_state=random_state)
    return _rank_and_flag(X.columns, mi)


def variance_threshold(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    threshold: float = 0.0,
) -> pd.DataFrame:
    """
    Variance-based filtering via sklearn's ``VarianceThreshold``.

    The score is each feature's variance; features with variance above
    ``threshold`` are flagged selected. ``y`` is unused (kept for the
    shared signature).
    """
    validate_inputs(X, y, task)
    variances = X.var(axis=0).to_numpy(dtype=float)
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X)
    return _rank_and_flag(X.columns, variances, selected=selector.get_support())


def correlation_filter(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    threshold: float = 0.9,
) -> pd.DataFrame:
    """
    Drop features highly correlated with each other (pairwise |r| >
    ``threshold``), keeping the one more correlated (in absolute value)
    with the target.

    Score = |correlation with target| for kept features, 0 for dropped.
    """
    validate_inputs(X, y, task)
    y_series = pd.Series(np.asarray(y, dtype=float))
    target_corr = {
        col: abs(float(np.corrcoef(X[col].to_numpy(dtype=float), y_series)[0, 1]))
        if X[col].std() > 0 and y_series.std() > 0
        else 0.0
        for col in X.columns
    }
    cols = list(X.columns)
    dropped: set = set()
    corr = X.corr().abs()
    for i, ci in enumerate(cols):
        if ci in dropped:
            continue
        for cj in cols[i + 1 :]:
            if cj in dropped:
                continue
            if corr.loc[ci, cj] > threshold:
                loser = cj if target_corr[ci] >= target_corr[cj] else ci
                dropped.add(loser)
    scores = np.array(
        [target_corr[c] if c not in dropped else 0.0 for c in cols], dtype=float
    )
    selected = np.array([c not in dropped for c in cols])
    return _rank_and_flag(pd.Series(cols), scores, selected=selected)


def chi_square(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "classification",
    k: Optional[int] = None,
) -> pd.DataFrame:
    """
    Chi-squared test of independence (classification only, notebook
    extension). Features must be non-negative (counts or frequency based).

    Parameters
    ----------
    k : int, optional
        Number of features to flag as selected (top-k by chi2 score).
        Defaults to half the features.
    """
    _check_task(task, "classification", "chi_square")
    validate_inputs(X, y, task)
    if (X.to_numpy(dtype=float) < 0).any():
        raise ValueError(
            "chi_square requires non-negative feature values "
            "(e.g. counts, one-hot or frequency encoded features)."
        )
    if k is None:
        k = max(1, X.shape[1] // 2)
    k = int(k)
    if not 1 <= k <= X.shape[1]:
        raise ValueError(f"k must be in [1, {X.shape[1]}], got {k}.")
    selector = SelectKBest(chi2, k=k).fit(X, y)
    return _rank_and_flag(X.columns, selector.scores_, selected=selector.get_support())


def anova_f_test(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    k: Optional[int] = None,
) -> pd.DataFrame:
    """
    ANOVA F-test (``f_classif``) for classification or F-test for regression
    (``f_regression``) via ``SelectKBest``.
    """
    validate_inputs(X, y, task)
    if k is None:
        k = max(1, X.shape[1] // 2)
    k = int(k)
    if not 1 <= k <= X.shape[1]:
        raise ValueError(f"k must be in [1, {X.shape[1]}], got {k}.")
    score_func = f_classif if task == "classification" else f_regression
    selector = SelectKBest(score_func, k=k).fit(X, y)
    scores = np.nan_to_num(np.asarray(selector.scores_, dtype=float))
    return _rank_and_flag(X.columns, scores, selected=selector.get_support())


def rfe_cv(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    cv: int = 5,
    min_features_to_select: int = 1,
) -> pd.DataFrame:
    """
    RFECV: recursive feature elimination with cross-validated number of
    features. Score = ``1 / ranking``; the optimum-size subset is flagged
    selected.
    """
    validate_inputs(X, y, task)
    estimator = _estimator_pair(task, RandomForestClassifier, RandomForestRegressor)
    estimator.n_estimators = 50
    scoring = "accuracy" if task == "classification" else "r2"
    selector = RFECV(
        estimator,
        step=1,
        cv=cv,
        scoring=scoring,
        min_features_to_select=min_features_to_select,
    ).fit(X, y)
    scores = 1.0 / selector.ranking_.astype(float)
    return _rank_and_flag(X.columns, scores, selected=selector.support_)


def tree_importance(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    kind: str = "decision_tree",
) -> pd.DataFrame:
    """
    Single-tree feature importances (``decision_tree`` or ``extra_trees``).
    Complements the RandomForest / GradientBoosting importance methods.
    """
    validate_inputs(X, y, task)
    if kind == "decision_tree":
        model = _estimator_pair(task, DecisionTreeClassifier, DecisionTreeRegressor)
    elif kind == "extra_trees":
        model = _estimator_pair(task, ExtraTreesClassifier, ExtraTreesRegressor)
        model.n_estimators = 100
    else:
        raise ValueError("kind must be 'decision_tree' or 'extra_trees'.")
    model.fit(X, y)
    return _rank_and_flag(X.columns, model.feature_importances_)


def sequential_feature_selection(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    direction: str = "forward",
    n_features_to_select: Optional[int] = None,
) -> pd.DataFrame:
    """
    Sequential (forward or backward) feature selection with a linear base
    estimator (LinearRegression / LogisticRegression on standardized data).

    Selected features score 1, others 0.
    """
    validate_inputs(X, y, task)
    if direction not in ("forward", "backward"):
        raise ValueError("direction must be 'forward' or 'backward'.")
    if n_features_to_select is None:
        n_features_to_select = max(1, X.shape[1] // 2)
    n_features_to_select = int(n_features_to_select)
    if not 1 <= n_features_to_select <= X.shape[1]:
        raise ValueError(
            f"n_features_to_select must be in [1, {X.shape[1]}], got {n_features_to_select}."
        )
    X_scaled = pd.DataFrame(
        StandardScaler().fit_transform(X), columns=X.columns, index=X.index
    )
    base = (
        LogisticRegression(max_iter=1000, random_state=42)
        if task == "classification"
        else LinearRegression()
    )
    sfs = SequentialFeatureSelector(
        base,
        n_features_to_select=n_features_to_select,
        direction=direction,
        scoring="accuracy" if task == "classification" else "r2",
        cv=5,
    ).fit(X_scaled, y)
    scores = sfs.get_support().astype(float)
    return _rank_and_flag(X.columns, scores, selected=sfs.get_support())


def logistic_regression_weights(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "classification",
    C: float = 1.0,
) -> pd.DataFrame:
    """
    L1-penalized logistic regression coefficient magnitudes on standardized
    features (classification analogue of ``linear_regression_weights``).
    """
    _check_task(task, "classification", "logistic_regression_weights")
    validate_inputs(X, y, task)
    X_scaled = StandardScaler().fit_transform(X)
    model = LogisticRegression(
        penalty="l1", C=C, solver="liblinear", random_state=42, max_iter=1000
    )
    model.fit(X_scaled, y)
    coef = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
    return _rank_and_flag(X.columns, np.abs(coef))


# ---------------------------------------------------------------------------
# Optional boosting methods (guarded dependencies)
# ---------------------------------------------------------------------------

def xgb_importance(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    importance_type: str = "gain",
) -> pd.DataFrame:
    """
    XGBoost feature importances (optional dependency).

    Requires the ``xgboost`` package; raises ``ImportError`` with an install
    hint if it is missing.

    Parameters
    ----------
    importance_type : str
        ``"gain"`` (default) or ``"weight"``; passed to
        ``XGBClassifier/Regressor.importance_type``.
    """
    if not _HAS_XGB:
        raise ImportError(
            "xgb_importance requires the 'xgboost' package. "
            "Install it with: pip install xgboost"
        )
    validate_inputs(X, y, task)
    if importance_type not in ("gain", "weight"):
        raise ValueError("importance_type must be 'gain' or 'weight'.")
    model_cls = XGBClassifier if task == "classification" else XGBRegressor
    model = model_cls(
        n_estimators=100, random_state=42, importance_type=importance_type
    )
    model.fit(X, y)
    scores = model.feature_importances_
    # when importance_type='weight' the array is raw counts; normalize per 1
    scores = np.asarray(scores, dtype=float)
    return _rank_and_flag(X.columns, scores)


def lgbm_importance(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "regression",
    importance_type: str = "gain",
) -> pd.DataFrame:
    """
    LightGBM feature importances (optional dependency).

    Requires the ``lightgbm`` package; raises ``ImportError`` with an install
    hint if it is missing.

    Parameters
    ----------
    importance_type : str
        ``"gain"`` (default) or ``"split"``; passed to
        ``LGBMClassifier/Regressor.importance_type``.
    """
    if not _HAS_LGBM:
        raise ImportError(
            "lgbm_importance requires the 'lightgbm' package. "
            "Install it with: pip install lightgbm"
        )
    validate_inputs(X, y, task)
    if importance_type not in ("gain", "split"):
        raise ValueError("importance_type must be 'gain' or 'split'.")
    model_cls = LGBMClassifier if task == "classification" else LGBMRegressor
    model = model_cls(
        n_estimators=100, random_state=42, importance_type=importance_type,
        verbose=-1,
    )
    model.fit(X, y)
    scores = np.asarray(model.feature_importances_, dtype=float)
    if importance_type == "split":
        # raw split counts: normalize so scores are comparable
        total = scores.sum()
        scores = scores / total if total > 0 else scores * 0.0
    return _rank_and_flag(X.columns, scores)


# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

#: name -> (function, supported tasks)
METHOD_REGISTRY: Dict[str, Tuple[Callable, Tuple[str, ...]]] = {
    "correlation_with_target": (correlation_with_target, ("regression", "classification")),
    "random_forest_importance": (random_forest_importance, ("regression", "classification")),
    "gradient_boosting_importance": (gradient_boosting_importance, ("regression", "classification")),
    "permutation_importance_scores": (permutation_importance_scores, ("regression", "classification")),
    "lasso_coefficients": (lasso_coefficients, ("regression",)),
    "rfe_selection": (rfe_selection, ("regression", "classification")),
    "linear_regression_weights": (linear_regression_weights, ("regression", "classification")),
    "mutual_info": (mutual_info, ("regression", "classification")),
    "variance_threshold": (variance_threshold, ("regression", "classification")),
    "correlation_filter": (correlation_filter, ("regression", "classification")),
    "chi_square": (chi_square, ("classification",)),
    "anova_f_test": (anova_f_test, ("regression", "classification")),
    "rfe_cv": (rfe_cv, ("regression", "classification")),
    "tree_importance": (tree_importance, ("regression", "classification")),
    "sequential_feature_selection": (sequential_feature_selection, ("regression", "classification")),
    "logistic_regression_weights": (logistic_regression_weights, ("classification",)),
}

if _HAS_XGB:
    METHOD_REGISTRY["xgb_importance"] = (xgb_importance, ("regression", "classification"))
if _HAS_LGBM:
    METHOD_REGISTRY["lgbm_importance"] = (lgbm_importance, ("regression", "classification"))

DEFAULT_METHODS: Dict[str, List[str]] = {
    "regression": [
        "correlation_with_target",
        "random_forest_importance",
        "gradient_boosting_importance",
        "permutation_importance_scores",
        "lasso_coefficients",
        "rfe_selection",
        "linear_regression_weights",
        "mutual_info",
        "anova_f_test",
    ],
    "classification": [
        "random_forest_importance",
        "gradient_boosting_importance",
        "permutation_importance_scores",
        "chi_square",
        "anova_f_test",
        "mutual_info",
        "rfe_selection",
        "logistic_regression_weights",
        "tree_importance",
    ],
}

# Optional boosting methods join the default sets only when installed.
if _HAS_XGB:
    DEFAULT_METHODS["regression"].append("xgb_importance")
    DEFAULT_METHODS["classification"].append("xgb_importance")
if _HAS_LGBM:
    DEFAULT_METHODS["regression"].append("lgbm_importance")
    DEFAULT_METHODS["classification"].append("lgbm_importance")


# ---------------------------------------------------------------------------
# Finalization
# ---------------------------------------------------------------------------

def finalize_features(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    methods: Optional[List[str]] = None,
    task: Optional[str] = None,
    vote_threshold: float = 0.5,
    top_k: Optional[int] = None,
    method_kwargs: Optional[Dict[str, dict]] = None,
    save_csv: bool = False,
    output_dir: str = ".",
) -> Tuple[List[str], pd.DataFrame]:
    """
    Run several selection methods and aggregate them into a final set.

    Aggregation mirrors the notebook: every method's score column is
    normalized to sum 1 (cell 43), the mean normalized score per feature is
    computed (cell 44), and the per-method ``selected`` flags are counted as
    votes. A feature is finalized when

    * ``top_k`` is given: it is among the top-k by mean normalized score, or
    * otherwise: its mean normalized score is >= the ``vote_threshold``
      quantile of all mean normalized scores (0.5 = median cut).

    Parameters
    ----------
    X, y : feature matrix and target (see ``validate_inputs``).
    methods : list of method names (keys of ``METHOD_REGISTRY``).
        Defaults to the task's recommended set.
    task : "regression" / "classification"; auto-inferred from y if None.
    vote_threshold : quantile in [0, 1] used as the score cut-off.
    top_k : if given, override the quantile rule with a fixed count.
    method_kwargs : optional per-method keyword arguments, e.g.
        ``{"rfe_selection": {"n_features_to_select": 5}}``.
    save_csv : if True, write ``final_features.csv`` and
        ``feature_selection_summary.csv`` into ``output_dir``.
    output_dir : directory for the CSV export.

    Returns
    -------
    final_features : list of str
    summary : pd.DataFrame
        One row per feature with per-method normalized scores,
        ``mean_normalized_score``, ``vote_count`` and ``final_selected``.
    """
    if task is None:
        task = _infer_task(y)
    if task not in ("regression", "classification"):
        raise ValueError(f"task must be 'regression' or 'classification', got {task!r}.")
    validate_inputs(X, y, task)

    if methods is None:
        methods = DEFAULT_METHODS[task]
    method_kwargs = method_kwargs or {}

    unknown = [m for m in methods if m not in METHOD_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown methods {unknown}. Available: {sorted(METHOD_REGISTRY)}."
        )

    summary = pd.DataFrame({"feature": list(X.columns)})
    vote_frames: List[pd.Series] = []
    used: List[str] = []

    for name in methods:
        func, supported = METHOD_REGISTRY[name]
        if task not in supported:
            logger.warning(
                "Method '%s' does not support task=%r; skipping.", name, task
            )
            continue
        logger.info("Running feature-selection method '%s' (task=%s).", name, task)
        try:
            result = func(X, y, task, **method_kwargs.get(name, {}))
        except Exception as exc:  # noqa: BLE001 - one bad method must not kill the run
            logger.warning("Method '%s' failed (%s); skipping.", name, exc)
            continue
        norm = result.set_index("feature")["score"]
        total = norm.sum()
        norm = norm / total if total > 0 else norm * 0.0
        summary = summary.merge(
            norm.rename(name).reset_index(), on="feature", how="left"
        )
        sel = result.set_index("feature")["selected"].rename(name)
        vote_frames.append(sel)
        used.append(name)

    if not used:
        raise RuntimeError("No feature-selection method completed successfully.")

    method_cols = used
    summary["mean_normalized_score"] = summary[method_cols].mean(axis=1)

    votes = pd.concat(vote_frames, axis=1).fillna(False)
    summary = summary.merge(
        votes.sum(axis=1).rename("vote_count").reset_index(), on="feature", how="left"
    )
    summary["vote_count"] = summary["vote_count"].astype(int)

    summary = summary.sort_values(
        "mean_normalized_score", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    if top_k is not None:
        top_k = int(top_k)
        if not 1 <= top_k <= len(summary):
            raise ValueError(
                f"top_k must be in [1, {len(summary)}], got {top_k}."
            )
        cut = float(summary["mean_normalized_score"].iloc[top_k - 1])
    else:
        if not 0.0 <= vote_threshold <= 1.0:
            raise ValueError("vote_threshold must be a quantile in [0, 1].")
        cut = float(
            summary["mean_normalized_score"].quantile(vote_threshold)
        )
    summary["final_selected"] = summary["mean_normalized_score"] >= cut

    final_features = summary.loc[summary["final_selected"], "feature"].tolist()
    logger.info("Finalized %d features: %s", len(final_features), final_features)

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)
        summary_path = os.path.join(output_dir, "feature_selection_summary.csv")
        final_path = os.path.join(output_dir, "final_features.csv")
        summary.to_csv(summary_path, index=False)
        pd.DataFrame({"feature": final_features}).to_csv(final_path, index=False)
        logger.info("Saved summary to %s and final features to %s.", summary_path, final_path)

    return final_features, summary


def plot_score_summary(summary: pd.DataFrame, top_n: int = 20) -> plt.Axes:
    """
    Horizontal bar chart of ``mean_normalized_score`` per feature.

    Parameters
    ----------
    summary : pd.DataFrame
        Output of ``finalize_features`` (needs ``feature`` and
        ``mean_normalized_score`` columns).
    top_n : int
        How many top features to plot.

    Returns
    -------
    matplotlib Axes
    """
    sub = summary.nlargest(top_n, "mean_normalized_score")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(sub))))
    ax.barh(sub["feature"][::-1], sub["mean_normalized_score"][::-1])
    ax.set_xlabel("mean normalized score")
    ax.set_title("Feature-selection summary")
    fig.tight_layout()
    return ax


# ---------------------------------------------------------------------------
# Example run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ---- clearly-marked input path: set this to your dataset ------------
    CSV_PATH = "gurgaon_properties_missing_value_imputation.csv"
    TARGET_COLUMN = "price"
    DROP_COLUMNS = ["society", "price_per_sqft"]
    # ----------------------------------------------------------------------

    if os.path.exists(CSV_PATH):
        logger.info("Loading dataset from %s", CSV_PATH)
        df = pd.read_csv(CSV_PATH)
        X, y = prepare_features(df, target=TARGET_COLUMN, drop_columns=DROP_COLUMNS)
        task = "regression"
    else:
        logger.info(
            "CSV '%s' not found; falling back to synthetic regression data.",
            CSV_PATH,
        )
        from sklearn.datasets import make_regression

        X_arr, y_arr = make_regression(
            n_samples=300, n_features=10, n_informative=5, noise=5.0, random_state=42
        )
        X = pd.DataFrame(
            X_arr, columns=[f"feature_{i}" for i in range(X_arr.shape[1])]
        )
        y = pd.Series(y_arr, name="target")
        task = "regression"

    final_features, summary_df = finalize_features(
        X, y, task=task, top_k=max(1, X.shape[1] // 2)
    )
    # boosting methods run only when the optional libraries are installed
    print("Final selected features:", final_features)
    print(summary_df.to_string(index=False))
