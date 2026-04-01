"""
14_spearman_filter.py

FEATURE SELECTION: Spearman Rank Correlation Filter
Selects features with |Spearman correlation| > threshold.

Parameters (same as original):
  - CORR_THRESHOLD = 0.01
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from scipy.stats import spearmanr
import pandas as pd
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "Spearman_Filter"
CORR_THRESHOLD = 0.01

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)

    print(f"\n  --- Applying Spearman Filter ---")
    print(f"  Threshold: |r| > {CORR_THRESHOLD}")
    start_time = time.time()

    correlations = {}
    for i in range(X_train.shape[1]):
        feat_name = feature_names[i]
        feat_vector = X_train[:, i]
        corr, p_value = spearmanr(feat_vector, y_train)
        correlations[feat_name] = corr if not np.isnan(corr) else 0.0

    corr_series = pd.Series(correlations).sort_values(key=abs, ascending=False)
    selected_features = corr_series[corr_series.abs() > CORR_THRESHOLD].index.tolist()

    original_indices_mapping = {feat: i for i, feat in enumerate(feature_names)}
    final_indices = [original_indices_mapping[feat] for feat in selected_features]

    X_train_selected = X_train[:, final_indices]
    X_test_selected = X_test[:, final_indices]

    elapsed = time.time() - start_time

    print(f"  Selected: {len(selected_features)}/{n_features} features")

    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected, y_train, y_test, class_names
    )

    fs_params = {
        "method": "Spearman Rank Correlation Filter",
        "threshold": CORR_THRESHOLD,
        "description": "Features with |Spearman r| > threshold selected"
    }
    save_results(ALGORITHM_NAME, dataset_name, selected_features, feature_names,
                 report, class_names, fs_params, elapsed, dataset_info)

    print(f"\n  ✓ {ALGORITHM_NAME} on {dataset_name} COMPLETE")

print("\n" + "=" * 70)
print("ALL Spearman_Filter EVALUATIONS COMPLETE")
print("=" * 70)
