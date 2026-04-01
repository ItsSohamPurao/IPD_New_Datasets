"""
15_xgboost_importance.py

FEATURE SELECTION: XGBoost Feature Importances
Selects features based on XGBoost's built-in feature importance scores.

Parameters (same as original):
  - XGBClassifier(n_estimators=100, scale_pos_weight=auto, eval_metric='logloss')
  - SelectFromModel with max_features = int(0.7 * n_features)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from xgboost import XGBClassifier
from sklearn.feature_selection import SelectFromModel
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "XGBoost_Importance"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    max_features = int(0.7 * n_features)
    n_classes = len(np.unique(y_train))

    print(f"\n  --- Applying XGBoost Importance ---")
    start_time = time.time()

    # Build XGBoost params
    xgb_params = {
        "n_estimators": 100,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "eval_metric": "logloss" if n_classes == 2 else "mlogloss",
    }
    # scale_pos_weight only for binary classification
    if n_classes == 2:
        spw = float((y_train == 0).sum() / (y_train == 1).sum())
        xgb_params["scale_pos_weight"] = spw
        print(f"  scale_pos_weight: {spw:.2f}")

    estimator = XGBClassifier(**xgb_params)

    print("  Fitting XGBoost model...")
    estimator.fit(X_train, y_train)

    selector = SelectFromModel(estimator, prefit=True, max_features=max_features)

    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i in range(n_features) if selected_mask[i]]

    elapsed = time.time() - start_time

    print(f"  ✓ XGBoost fitting complete in {elapsed/60:.2f} minutes")
    print(f"  Selected: {len(selected_features)}/{n_features} features")

    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected, y_train, y_test, class_names
    )

    fs_params = {
        "method": "SelectFromModel with XGBClassifier",
        "estimator": f"XGBClassifier(n_estimators=100)",
        "max_features": max_features,
        "max_features_ratio": 0.7,
        "eval_metric": xgb_params["eval_metric"],
        "scale_pos_weight": xgb_params.get("scale_pos_weight", "N/A (multi-class)")
    }
    save_results(ALGORITHM_NAME, dataset_name, selected_features, feature_names,
                 report, class_names, fs_params, elapsed, dataset_info)

    print(f"\n  ✓ {ALGORITHM_NAME} on {dataset_name} COMPLETE")

print("\n" + "=" * 70)
print("ALL XGBoost_Importance EVALUATIONS COMPLETE")
print("=" * 70)
