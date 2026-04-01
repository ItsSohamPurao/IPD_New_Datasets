"""
08_midtr.py

FEATURE SELECTION: MIDTR (Mutual Information + Decision Tree Refinement)
Two-stage selection:
  Stage 1: MI selects top 90% of features
  Stage 2: Decision Tree selects top 80% of Stage 1 features

Parameters (same as original):
  - k1 = int(0.9 * n_features)  — MI stage
  - k2 = int(0.8 * k1)          — Decision Tree stage
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.tree import DecisionTreeClassifier
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "MIDTR_Selector"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)

    print(f"\n  --- Applying MIDTR (MI + Decision Tree) ---")
    start_time = time.time()

    # --- Stage 1: Mutual Information ---
    k1 = int(0.9 * n_features)
    print(f"  Stage 1: Selecting top {k1} of {n_features} features using Mutual Info...")

    selector_mi = SelectKBest(score_func=mutual_info_classif, k=k1)
    X_train_k1 = selector_mi.fit_transform(X_train, y_train)
    X_test_k1 = selector_mi.transform(X_test)

    mi_selected_indices = selector_mi.get_support(indices=True)
    mi_selected_features = [feature_names[i] for i in mi_selected_indices]

    print(f"  ✓ MI stage complete: {len(mi_selected_features)} features")

    # --- Stage 2: Decision Tree Importance ---
    k2 = int(0.8 * k1)
    print(f"  Stage 2: Selecting top {k2} of {k1} features using Decision Tree...")

    tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    tree.fit(X_train_k1, y_train)

    feature_importances = tree.feature_importances_
    sorted_indices_dt = np.argsort(feature_importances)[::-1]

    # Select top k2 features
    final_selected_indices_in_k1 = sorted_indices_dt[:k2]
    selected_features = [mi_selected_features[i] for i in final_selected_indices_in_k1]

    print(f"  ✓ Decision Tree stage complete: {len(selected_features)} features")

    # --- Filter final datasets ---
    original_indices_mapping = {feat: i for i, feat in enumerate(feature_names)}
    final_indices = [original_indices_mapping[feat] for feat in selected_features]

    X_train_selected = X_train[:, final_indices]
    X_test_selected = X_test[:, final_indices]

    elapsed = time.time() - start_time

    print(f"  Total selected: {len(selected_features)}/{n_features}")

    # 2. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 3. Save results
    fs_params = {
        "method": "MIDTR (MI + DecisionTree)",
        "stage1_method": "SelectKBest(mutual_info_classif)",
        "stage1_k": k1,
        "stage1_ratio": 0.9,
        "stage2_method": "DecisionTreeClassifier feature_importances_",
        "stage2_k": k2,
        "stage2_ratio": 0.8
    }
    save_results(
        algorithm_name=ALGORITHM_NAME,
        dataset_name=dataset_name,
        selected_features=selected_features,
        all_features=feature_names,
        report=report,
        class_names=class_names,
        fs_params=fs_params,
        execution_time=elapsed,
        dataset_info=dataset_info
    )

    print(f"\n  ✓ {ALGORITHM_NAME} on {dataset_name} COMPLETE")

print("\n" + "=" * 70)
print("ALL MIDTR EVALUATIONS COMPLETE")
print("=" * 70)
