"""
16_chfs.py

FEATURE SELECTION: CHFS (Complementary Hybrid Feature Selection)
A multi-stage pipeline combining noise reduction with ensemble voting.

Pipeline:
  Stage 1: Noise & Redundancy Reduction
    - Step 1a: Variance filtering (remove bottom 1% variance features)
    - Step 1b: Correlation filtering (remove one from pairs with |r| > 0.95)
  Stage 2: Multi-Perspective Voting (2+ of 3 methods must agree)
    - Method 1: L1 Regularization (LogisticRegression, penalty='l1', C=1.0)
    - Method 2: Mutual Information (mutual_info_classif)
    - Method 3: Random Forest Importances (n_estimators=100, max_depth=10)
    - PERCENTILE_CUTOFF = 30 (top 70% from each method)
    - Voting threshold: feature must be selected by >= 2 methods

Parameters (same as original CHFS_Diabetes):
  - Variance percentile: 1.0 (bottom 1%)
  - Correlation threshold: 0.95
  - L1: LogisticRegression(penalty='l1', solver='liblinear', C=1.0, class_weight='balanced')
  - MI: mutual_info_classif (random_state=42)
  - RF: RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced')
  - PERCENTILE_CUTOFF: 30 (keep top 70%)
  - Voting: >= 2 out of 3 methods
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import warnings
import time
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS, RANDOM_STATE
)

warnings.filterwarnings("ignore")

ALGORITHM_NAME = "CHFS"
PERCENTILE_CUTOFF = 30  # Keep top 70% from each method (same as original)

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)
    print("Complementary Hybrid Feature Selection (Classification):")
    print("  Stage 1: Noise & Redundancy Reduction")
    print("  Stage 2: Multi-Perspective Voting (L1 + MI + RF)")

    # =============================================
    # LOAD & PREPROCESS
    # =============================================
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    start_time = time.time()

    # =============================================
    # STAGE 1: NOISE & REDUNDANCY REDUCTION
    # =============================================
    print("\n" + "-" * 70)
    print("STAGE 1: NOISE & REDUNDANCY REDUCTION")
    print("-" * 70)

    # Step 1a: Variance Filtering (remove bottom 1% variance features)
    print("Step 1a: Variance filtering...")
    variances = np.var(X_train, axis=0)
    var_percentile = np.percentile(variances, 1.0)  # Bottom 1%
    variance_mask = variances > var_percentile

    X_train_var = X_train[:, variance_mask]
    X_test_var = X_test[:, variance_mask]
    stage1a_features = [feature_names[i] for i, keep in enumerate(variance_mask) if keep]

    print(f"  Removed {n_features - len(stage1a_features)} low-variance features")
    print(f"  Remaining: {len(stage1a_features)}")

    # Step 1b: Correlation Filtering (remove r > 0.95)
    print("\nStep 1b: Correlation filtering...")
    X_train_df = pd.DataFrame(X_train_var, columns=stage1a_features)
    corr_matrix = X_train_df.corr().abs()

    # Find highly correlated pairs
    upper_triangle = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    high_corr_pairs = np.where((corr_matrix.values > 0.95) & upper_triangle)

    # Remove one from each pair (keep higher variance)
    to_drop = set()
    for i, j in zip(*high_corr_pairs):
        feat_i = stage1a_features[i]
        feat_j = stage1a_features[j]
        if X_train_df[feat_i].var() < X_train_df[feat_j].var():
            to_drop.add(feat_i)
        else:
            to_drop.add(feat_j)

    stage1_features = [f for f in stage1a_features if f not in to_drop]

    # Get indices into the ORIGINAL feature array
    stage1_idx_map = {feat: i for i, feat in enumerate(feature_names)}
    stage1_indices = [stage1_idx_map[f] for f in stage1_features]

    X_train_stage1 = X_train[:, stage1_indices]
    X_test_stage1 = X_test[:, stage1_indices]

    print(f"  Removed {len(to_drop)} redundant features (r > 0.95)")
    print(f"  Final Stage 1: {len(stage1_features)} features")
    print(f"  Total removed: {n_features - len(stage1_features)}")

    # =============================================
    # STAGE 2: MULTI-PERSPECTIVE VOTING
    # =============================================
    print("\n" + "-" * 70)
    print("STAGE 2: MULTI-PERSPECTIVE VOTING (LENIENT)")
    print("-" * 70)

    # Standardize for L1
    scaler_l1 = StandardScaler()
    X_train_scaled = scaler_l1.fit_transform(X_train_stage1)

    # Initialize voting dictionary
    feature_votes = {feat: {'l1': 0, 'mi': 0, 'rf': 0} for feat in stage1_features}

    # --- Method 1: L1 Regularization ---
    print("Method 1: L1 Regularization...")
    lr = LogisticRegression(
        penalty='l1',
        solver='liblinear',
        C=1.0,
        random_state=RANDOM_STATE,
        max_iter=1000,
        class_weight='balanced'
    )
    lr.fit(X_train_scaled, y_train)

    # For multi-class, coef_ has shape (n_classes, n_features) — use mean absolute
    if lr.coef_.shape[0] > 1:
        l1_scores = np.mean(np.abs(lr.coef_), axis=0)
    else:
        l1_scores = np.abs(lr.coef_[0])

    l1_threshold = np.percentile(l1_scores, PERCENTILE_CUTOFF)
    for i, feat in enumerate(stage1_features):
        if l1_scores[i] > l1_threshold:
            feature_votes[feat]['l1'] = 1

    l1_selected = sum(1 for v in feature_votes.values() if v['l1'] == 1)
    print(f"  -> {l1_selected} features selected (Top {100 - PERCENTILE_CUTOFF}%)")

    # --- Method 2: Mutual Information ---
    print("\nMethod 2: Mutual Information...")
    mi_scores = mutual_info_classif(X_train_stage1, y_train, random_state=RANDOM_STATE)
    valid_scores = mi_scores[mi_scores > 0]
    if len(valid_scores) > 0:
        mi_threshold = np.percentile(valid_scores, PERCENTILE_CUTOFF)
    else:
        mi_threshold = 0

    for i, feat in enumerate(stage1_features):
        if mi_scores[i] > mi_threshold:
            feature_votes[feat]['mi'] = 1

    mi_selected = sum(1 for v in feature_votes.values() if v['mi'] == 1)
    print(f"  -> {mi_selected} features selected (Top {100 - PERCENTILE_CUTOFF}%)")

    # --- Method 3: Random Forest ---
    print("\nMethod 3: Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_depth=10,
        class_weight='balanced'
    )
    rf.fit(X_train_stage1, y_train)

    rf_scores = rf.feature_importances_
    rf_threshold = np.percentile(rf_scores, PERCENTILE_CUTOFF)

    for i, feat in enumerate(stage1_features):
        if rf_scores[i] > rf_threshold:
            feature_votes[feat]['rf'] = 1

    rf_selected = sum(1 for v in feature_votes.values() if v['rf'] == 1)
    print(f"  -> {rf_selected} features selected (Top {100 - PERCENTILE_CUTOFF}%)")

    # --- VOTING (2+ methods must agree) ---
    print("\n" + "-" * 70)
    print("VOTING RESULTS (2+ methods must agree):")
    print("-" * 70)

    stage2_features = []
    vote_counts = {3: 0, 2: 0, 1: 0, 0: 0}

    for feat, votes in feature_votes.items():
        total_votes = votes['l1'] + votes['mi'] + votes['rf']
        vote_counts[total_votes] += 1
        if total_votes >= 2:
            stage2_features.append(feat)

    print(f"  3 votes: {vote_counts[3]}")
    print(f"  2 votes: {vote_counts[2]}")
    print(f"  1 vote:  {vote_counts[1]} (REJECTED)")
    print(f"  0 votes: {vote_counts[0]} (REJECTED)")
    print(f"\nStage 2 retained: {len(stage2_features)} features")
    print(f"  Dropped: {len(stage1_features) - len(stage2_features)}")

    # =============================================
    # FINAL FEATURE SET
    # =============================================
    final_features = stage2_features
    final_indices = [stage1_idx_map[f] for f in final_features]
    X_train_final = X_train[:, final_indices]
    X_test_final = X_test[:, final_indices]

    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("FEATURE SELECTION COMPLETE")
    print("=" * 70)
    print(f"Initial features:  {n_features}")
    print(f"After Stage 1:     {len(stage1_features)}")
    print(f"Final features:    {len(final_features)}")
    reduction = (1 - len(final_features) / n_features) * 100
    print(f"Reduction: {n_features} -> {len(final_features)} ({reduction:.1f}% reduction)")

    # =============================================
    # TRAIN & EVALUATE
    # =============================================
    print("\n" + "=" * 70)
    print("FINAL MODEL TRAINING (SVM)")
    print("=" * 70)

    clf, y_pred, report = train_and_evaluate(
        X_train_final, X_test_final,
        y_train, y_test, class_names
    )

    # =============================================
    # SAVE RESULTS
    # =============================================
    fs_params = {
        "method": "CHFS (Complementary Hybrid Feature Selection)",
        "stage1_variance_percentile": 1.0,
        "stage1_correlation_threshold": 0.95,
        "stage1_features_after": len(stage1_features),
        "stage1_removed_variance": n_features - len(stage1a_features),
        "stage1_removed_correlation": len(to_drop),
        "stage2_percentile_cutoff": PERCENTILE_CUTOFF,
        "stage2_l1": f"LogisticRegression(penalty='l1', C=1.0, solver='liblinear')",
        "stage2_mi": "mutual_info_classif",
        "stage2_rf": "RandomForestClassifier(n_estimators=100, max_depth=10)",
        "stage2_voting_threshold": "2 out of 3",
        "stage2_vote_counts": vote_counts,
        "stage2_l1_selected": l1_selected,
        "stage2_mi_selected": mi_selected,
        "stage2_rf_selected": rf_selected
    }
    save_results(
        algorithm_name=ALGORITHM_NAME,
        dataset_name=dataset_name,
        selected_features=final_features,
        all_features=feature_names,
        report=report,
        class_names=class_names,
        fs_params=fs_params,
        execution_time=elapsed,
        dataset_info=dataset_info
    )

    print(f"\n  ✓ {ALGORITHM_NAME} on {dataset_name} COMPLETE")

print("\n" + "=" * 70)
print("ALL CHFS EVALUATIONS COMPLETE")
print("=" * 70)
