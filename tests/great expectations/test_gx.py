"""
Data validation tests using Great Expectations framework for the skill classification pipeline.
"""

import sqlite3
import numpy as np
import pandas as pd
import json
import great_expectations as gx
from pathlib import Path

# Import configuration
try:
    from hopcroft_skill_classification_tool_competition.config import (
        DATA_PATHS, DB_PATH, PROCESSED_DATA_DIR, REPORTS_DIR
    )
except Exception:
    DB_PATH = Path("data/raw/skillscope_data.db")
    PROCESSED_DATA_DIR = Path("data/processed")
    REPORTS_DIR = Path("reports")
    DATA_PATHS = {
        "features": "data/processed/tfidf/features_tfidf_clean.npy",
        "labels": "data/processed/tfidf/labels_tfidf_clean.npy",
        "features_original": "data/processed/tfidf/features_tfidf.npy",
        "labels_original": "data/processed/tfidf/labels_tfidf.npy",
    }

# Configuration for dual validation (original AND cleaned data)
# Global variables set by run_validation_suite() before each test run
FEATURES_PATH = None
LABELS_PATH = None
VALIDATION_SUFFIX = None

# Validation thresholds for ML pipeline compatibility
MIN_FOR_STRATIFICATION = 5  # Minimum label occurrences required for MultilabelStratifiedShuffleSplit
MIN_NNZ_FOR_SMOTE = 10      # Minimum non-zero features per sample for SMOTE k_neighbors=5

# Output directory for validation results
VALIDATION_OUTPUT_DIR = REPORTS_DIR / "great_expectations"
VALIDATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def test_raw_database():
    """
    TEST 1: Raw Database Validation
    Validates schema, row counts, required columns, and data types of the raw SQLite database.
    """
    
    if not Path(DB_PATH).exists():
        print(f"[SKIP] TEST 1 - Database not found at {DB_PATH}")
        return
    
    # Load data from database
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM nlbse_tool_competition_data_by_issue", conn)
    conn.close()
    
    # Step 1: Create Data Context
    context = gx.get_context()
    
    # Step 2: Create Datasource
    datasource = context.data_sources.add_pandas(name="raw_data_source")
    
    # Step 3: Create Data Asset
    data_asset = datasource.add_dataframe_asset(name="raw_issues")
    
    # Step 4: Create Batch Definition
    batch_definition = data_asset.add_batch_definition_whole_dataframe("raw_batch")
    
    # Step 5: Define Expectations
    suite = context.suites.add(
        gx.core.expectation_suite.ExpectationSuite(name="raw_data_suite")
    )
    
    # Basic table structure
    suite.add_expectation(
        gx.expectations.ExpectTableRowCountToBeBetween(min_value=7000, max_value=10000)
    )
    suite.add_expectation(
        gx.expectations.ExpectTableColumnCountToBeBetween(min_value=220, max_value=230)
    )
    
    # Required columns must exist
    required_cols = ['Repo Name', 'PR #', 'issue text', 'issue description']
    for col in required_cols:
        suite.add_expectation(
            gx.expectations.ExpectColumnToExist(column=col)
        )
    
    # Text columns should not be empty
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column='issue text')
    )
    
    # PR numbers should be positive integers
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column='PR #', min_value=1)
    )
    
    # Step 6: Create Validation Definition and Checkpoint
    validation_definition = context.validation_definitions.add(
        gx.core.validation_definition.ValidationDefinition(
            name="raw_data_validation",
            data=batch_definition,
            suite=suite
        )
    )
    
    checkpoint = context.checkpoints.add(
        gx.checkpoint.checkpoint.Checkpoint(
            name="raw_data_checkpoint",
            validation_definitions=[validation_definition]
        )
    )
    
    # Run validation
    results = checkpoint.run(batch_parameters={"dataframe": df})
    
    # Save results to JSON (describe() returns JSON string, need to parse first)
    output_file = VALIDATION_OUTPUT_DIR / f"test_1_raw_database{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        result_dict = json.loads(results.describe())
        json.dump(result_dict, f, indent=2)
    
    status = "PASS" if results.success else "FAIL"
    print(f"[{status}] TEST 1 - Raw Database Validation")


def test_processed_features():
    """
    TEST 2: TF-IDF Feature Matrix Validation
    Validates feature matrix quality: value ranges, non-zero features per sample, no NaN/Inf.
    """
    
    features_path = Path(FEATURES_PATH)
    if not features_path.exists():
        print(f"[SKIP] TEST 2 - Features not found at {features_path}")
        return
    
    # Load features
    features = np.load(features_path)
    
    # Create aggregate statistics DataFrame
    stats_data = {
        'row_mean': features.mean(axis=1),
        'row_std': features.std(axis=1),
        'row_max': features.max(axis=1),
        'row_min': features.min(axis=1),
        'row_nnz': (features > 0).sum(axis=1),
    }
    df_stats = pd.DataFrame(stats_data)
    
    # Sample columns for spot checks
    sample_cols = np.random.choice(features.shape[1], size=min(50, features.shape[1]), replace=False)
    df_sample = pd.DataFrame(features[:, sample_cols])
    df_sample.columns = [f"feat_{i}" for i in sample_cols]
    
    context = gx.get_context()
    
    # Validation 1: Aggregate statistics
    datasource_stats = context.data_sources.add_pandas(name="features_stats_source")
    asset_stats = datasource_stats.add_dataframe_asset(name="features_stats")
    batch_def_stats = asset_stats.add_batch_definition_whole_dataframe("stats_batch")
    
    suite_stats = context.suites.add(
        gx.core.expectation_suite.ExpectationSuite(name="features_stats_suite")
    )
    
    # Range adjusted for cleaned data: original ~7000, cleaned ~2000-7000 (after deduplication and filtering)
    min_samples = 2000 if VALIDATION_SUFFIX == "_clean" else 7000
    suite_stats.add_expectation(
        gx.expectations.ExpectTableRowCountToBeBetween(min_value=min_samples, max_value=10000)
    )
    
    suite_stats.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column='row_nnz', min_value=1)
    )
    
    suite_stats.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column='row_mean', min_value=0.0, max_value=1.0)
    )
    
    suite_stats.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column='row_min', min_value=0.0)
    )
    
    suite_stats.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column='row_max', min_value=0.0, max_value=10.0)
    )
    
    # Validation 2: Sample columns
    datasource_sample = context.data_sources.add_pandas(name="features_sample_source")
    asset_sample = datasource_sample.add_dataframe_asset(name="features_sample")
    batch_def_sample = asset_sample.add_batch_definition_whole_dataframe("sample_batch")
    
    suite_sample = context.suites.add(
        gx.core.expectation_suite.ExpectationSuite(name="features_sample_suite")
    )
    
    for col in df_sample.columns[:10]:
        suite_sample.add_expectation(
            gx.expectations.ExpectColumnValuesToNotBeNull(column=col)
        )
        suite_sample.add_expectation(
            gx.expectations.ExpectColumnValuesToBeBetween(column=col, min_value=0.0)
        )
    
    # Run validations
    vd_stats = context.validation_definitions.add(
        gx.core.validation_definition.ValidationDefinition(
            name="features_stats_validation",
            data=batch_def_stats,
            suite=suite_stats
        )
    )
    
    cp_stats = context.checkpoints.add(
        gx.checkpoint.checkpoint.Checkpoint(
            name="features_stats_checkpoint",
            validation_definitions=[vd_stats]
        )
    )
    result_stats = cp_stats.run(batch_parameters={"dataframe": df_stats})
    
    # Save results to JSON (parse describe() string first)
    output_file = VALIDATION_OUTPUT_DIR / f"test_2_processed_features{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        result_dict = json.loads(result_stats.describe())
        json.dump(result_dict, f, indent=2)
    
    status = "PASS" if result_stats.success else "FAIL"
    print(f"[{status}] TEST 2 - TF-IDF Feature Validation")


def test_labels():
    """
    TEST 3: Multi-Label Binary Format Validation
    Validates label matrix conforms to binary {0,1} format required for multi-label classification.
    """
    
    labels_path = Path(LABELS_PATH)
    if not labels_path.exists():
        print(f"[SKIP] TEST 3 - Labels not found at {labels_path}")
        return
    
    labels = np.load(labels_path)
    
    df_labels = pd.DataFrame(labels)
    df_labels.columns = [f"label_{i}" for i in range(labels.shape[1])]
    
    context = gx.get_context()
    datasource = context.data_sources.add_pandas(name="labels_source")
    asset = datasource.add_dataframe_asset(name="labels_asset")
    batch_def = asset.add_batch_definition_whole_dataframe("labels_batch")
    
    suite = context.suites.add(
        gx.core.expectation_suite.ExpectationSuite(name="labels_suite")
    )
    
    # Range adjusted for cleaned data: original ~7000 samples, cleaned ~2000-7000
    min_samples = 2000 if VALIDATION_SUFFIX == "_clean" else 7000
    # Label count adjusted: original 217, cleaned ~100-217 (after removing empty labels)
    min_labels = 100 if VALIDATION_SUFFIX == "_clean" else 140
    suite.add_expectation(
        gx.expectations.ExpectTableRowCountToBeBetween(min_value=min_samples, max_value=10000)
    )
    suite.add_expectation(
        gx.expectations.ExpectTableColumnCountToBeBetween(min_value=min_labels, max_value=220)
    )
    
    # Sample columns for binary format check
    sample_label_cols = np.random.choice(df_labels.columns, size=min(20, len(df_labels.columns)), replace=False)
    for col in sample_label_cols:
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeInSet(column=col, value_set=[0, 1, 0.0, 1.0])
        )
    
    vd = context.validation_definitions.add(
        gx.core.validation_definition.ValidationDefinition(
            name="labels_validation",
            data=batch_def,
            suite=suite
        )
    )
    
    checkpoint = context.checkpoints.add(
        gx.checkpoint.checkpoint.Checkpoint(
            name="labels_checkpoint",
            validation_definitions=[vd]
        )
    )
    
    result = checkpoint.run(batch_parameters={"dataframe": df_labels})
    
    # Save results to JSON (parse describe() string first)
    output_file = VALIDATION_OUTPUT_DIR / f"test_3_labels{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        result_dict = json.loads(result.describe())
        json.dump(result_dict, f, indent=2)
    
    status = "PASS" if result.success else "FAIL"
    print(f"[{status}] TEST 3 - Label Format Validation")


def test_feature_label_consistency():
    """
    TEST 4: Feature-Label Consistency Validation
    Validates alignment between feature matrix (X) and label matrix (Y) - same number of samples.
    """
    
    features_path = Path(FEATURES_PATH)
    labels_path = Path(LABELS_PATH)
    
    if not features_path.exists() or not labels_path.exists():
        print(f"[SKIP] TEST 4 - Required files not found")
        return
    
    features = np.load(features_path)
    labels = np.load(labels_path)
    
    # Check row counts match
    alignment_pass = bool(features.shape[0] == labels.shape[0])
    
    # Check for empty samples
    empty_features = np.sum(features, axis=1) == 0
    n_empty = int(np.sum(empty_features))
    
    # Create result summary
    result = {
        "success": alignment_pass and n_empty == 0,
        "alignment_check": {
            "success": alignment_pass,
            "n_samples_features": int(features.shape[0]),
            "n_samples_labels": int(labels.shape[0])
        },
        "empty_vectors_check": {
            "success": n_empty == 0,
            "n_empty_samples": int(n_empty),
            "empty_sample_indices": np.where(empty_features)[0][:50].tolist()
        }
    }
    
    # Save results to JSON
    output_file = VALIDATION_OUTPUT_DIR / f"test_4_feature_label_consistency{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    status = "PASS" if result["success"] else "FAIL"
    print(f"[{status}] TEST 4 - Feature-Label Consistency")


def test_label_imbalance():
    """
    TEST 5: Label Distribution and Stratification Compatibility
    Validates label distribution is suitable for stratified train/test splitting.
    """
    
    labels_path = Path(LABELS_PATH)
    if not labels_path.exists():
        print(f"[SKIP] TEST 5 - Labels not found")
        return
    
    labels = np.load(labels_path)
    
    # Calculate label statistics
    label_counts = labels.sum(axis=0)
    
    df_label_stats = pd.DataFrame({
        'label_id': range(len(label_counts)),
        'count': label_counts,
        'percentage': (label_counts / len(labels) * 100)
    })
    
    context = gx.get_context()
    datasource = context.data_sources.add_pandas(name="label_stats_source")
    asset = datasource.add_dataframe_asset(name="label_stats_asset")
    batch_def = asset.add_batch_definition_whole_dataframe("label_stats_batch")
    
    suite = context.suites.add(
        gx.core.expectation_suite.ExpectationSuite(name="label_imbalance_suite")
    )
    
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column='count',
            min_value=float(MIN_FOR_STRATIFICATION),
            mostly=0.95
        )
    )
    
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column='count',
            min_value=1.0
        )
    )
    
    vd = context.validation_definitions.add(
        gx.core.validation_definition.ValidationDefinition(
            name="label_imbalance_validation",
            data=batch_def,
            suite=suite
        )
    )
    
    checkpoint = context.checkpoints.add(
        gx.checkpoint.checkpoint.Checkpoint(
            name="label_imbalance_checkpoint",
            validation_definitions=[vd]
        )
    )
    
    results = checkpoint.run(batch_parameters={"dataframe": df_label_stats})
    
    # Save results to JSON (parse describe() string first)
    output_file = VALIDATION_OUTPUT_DIR / f"test_5_label_imbalance{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        result_dict = json.loads(results.describe())
        json.dump(result_dict, f, indent=2)
    
    status = "PASS" if results.success else "FAIL"
    print(f"[{status}] TEST 5 - Label Imbalance & Stratification")


def test_sparsity_and_oversampling_compatibility():
    """
    TEST 6: Feature Sparsity and Oversampling Algorithm Compatibility
    Validates TF-IDF features have appropriate sparsity for SMOTE/ADASYN/MLSMOTE algorithms.
    """
    
    features_path = Path(FEATURES_PATH)
    if not features_path.exists():
        print(f"[SKIP] TEST 6 - Features not found")
        return
    
    features = np.load(features_path)
    
    # Calculate sparsity metrics
    nnz_counts = (features > 0).sum(axis=1)
    row_sparsity = 1.0 - (nnz_counts / features.shape[1])
    
    df_sparsity = pd.DataFrame({
        'row_id': range(len(features)),
        'nnz_count': nnz_counts,
        'sparsity': row_sparsity
    })
    
    context = gx.get_context()
    datasource = context.data_sources.add_pandas(name="sparsity_source")
    asset = datasource.add_dataframe_asset(name="sparsity_asset")
    batch_def = asset.add_batch_definition_whole_dataframe("sparsity_batch")
    
    suite = context.suites.add(
        gx.core.expectation_suite.ExpectationSuite(name="sparsity_suite")
    )
    
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column='nnz_count',
            min_value=float(MIN_NNZ_FOR_SMOTE),
            mostly=0.95
        )
    )
    
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column='sparsity',
            min_value=0.5,
            max_value=0.999
        )
    )
    
    vd = context.validation_definitions.add(
        gx.core.validation_definition.ValidationDefinition(
            name="sparsity_validation",
            data=batch_def,
            suite=suite
        )
    )
    
    checkpoint = context.checkpoints.add(
        gx.checkpoint.checkpoint.Checkpoint(
            name="sparsity_checkpoint",
            validation_definitions=[vd]
        )
    )
    
    results = checkpoint.run(batch_parameters={"dataframe": df_sparsity})
    
    # Save results to JSON (parse describe() string first)
    output_file = VALIDATION_OUTPUT_DIR / f"test_6_sparsity{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        result_dict = json.loads(results.describe())
        json.dump(result_dict, f, indent=2)
    
    status = "PASS" if results.success else "FAIL"
    print(f"[{status}] TEST 6 - Feature Sparsity & Oversampling")


def test_multioutput_compatibility():
    """
    TEST 7: Multi-Output Classifier Compatibility Validation
    Validates label structure is compatible with MultiOutputClassifier and MLSMOTE architectures.
    """
    
    labels_path = Path(LABELS_PATH)
    if not labels_path.exists():
        print(f"[SKIP] TEST 7 - Labels not found")
        return
    
    labels = np.load(labels_path)
    
    # Additional multi-label analysis
    labels_per_sample = labels.sum(axis=1)
    avg_labels = labels_per_sample.mean()
    multilabel_samples = np.sum(labels_per_sample > 1)
    multilabel_pct = multilabel_samples / len(labels)
    
    # Validate multi-label characteristics
    multiple_columns = bool(labels.shape[1] > 1)
    sufficient_cooccurrence = bool(multilabel_pct > 0.5)
    
    result = {
        "success": multiple_columns and sufficient_cooccurrence,
        "label_structure": {
            "n_label_columns": int(labels.shape[1]),
            "avg_labels_per_sample": float(avg_labels),
            "multilabel_samples": int(multilabel_samples),
            "multilabel_percentage": float(multilabel_pct),
            "min_labels_per_sample": int(labels_per_sample.min()),
            "max_labels_per_sample": int(labels_per_sample.max())
        },
        "multioutput_compatible": multiple_columns,
        "mlsmote_viable": sufficient_cooccurrence
    }
    
    # Save results to JSON
    output_file = VALIDATION_OUTPUT_DIR / f"test_7_multioutput_compatibility{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    status = "PASS" if result["success"] else "FAIL"
    print(f"[{status}] TEST 7 - MultiOutput Classifier Compatibility")


def test_duplicates():
    """
    TEST 8: Duplicate Samples Detection
    Validates absence of duplicate samples in the feature matrix.
    """
    
    features_path = Path(FEATURES_PATH)
    if not features_path.exists():
        print(f"[SKIP] TEST 8 - Features not found at {features_path}")
        return
    
    features = np.load(features_path)
    
    # Find duplicate rows
    unique_features, unique_indices = np.unique(features, axis=0, return_index=True)
    n_samples = features.shape[0]
    n_unique = unique_features.shape[0]
    n_duplicates = n_samples - n_unique
    duplicate_percentage = (n_duplicates / n_samples) * 100
    
    # Get indices of duplicate samples
    all_indices = set(range(n_samples))
    unique_indices_set = set(unique_indices)
    duplicate_indices = sorted(list(all_indices - unique_indices_set))
    
    result = {
        "success": n_duplicates == 0,
        "duplicate_check": {
            "n_total_samples": int(n_samples),
            "n_unique_samples": int(n_unique),
            "n_duplicates": int(n_duplicates),
            "duplicate_percentage": float(duplicate_percentage),
            "duplicate_indices": duplicate_indices[:100]  # First 100 duplicate indices
        }
    }
    
    # Save results to JSON
    output_file = VALIDATION_OUTPUT_DIR / f"test_8_duplicates{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    status = "PASS" if result["success"] else "FAIL"
    print(f"[{status}] TEST 8 - Duplicate Samples ({n_duplicates} duplicates, {duplicate_percentage:.2f}%)")


def test_train_test_separation():
    """
    TEST 9: Train-Test Separation Validation
    Validates no data leakage between training and test sets.
    """
    
    features_path = Path(FEATURES_PATH)
    
    # Try to load train and test sets if they exist
    train_file = features_path.parent / f"X_train{VALIDATION_SUFFIX.replace('_original', '').replace('_clean', '_clean')}.npy"
    test_file = features_path.parent / f"X_test{VALIDATION_SUFFIX.replace('_original', '').replace('_clean', '_clean')}.npy"
    
    if not train_file.exists() or not test_file.exists():
        print(f"[SKIP] TEST 9 - Train/test split files not found")
        return
    
    X_train = np.load(train_file)
    X_test = np.load(test_file)
    
    # Find overlapping samples
    overlap_count = 0
    overlap_indices = []
    
    for i, test_sample in enumerate(X_test):
        for j, train_sample in enumerate(X_train):
            if np.array_equal(test_sample, train_sample):
                overlap_count += 1
                overlap_indices.append({"test_idx": int(i), "train_idx": int(j)})
                if len(overlap_indices) >= 100:  # Limit stored indices
                    break
        if len(overlap_indices) >= 100:
            break
    
    total_samples = X_train.shape[0] + X_test.shape[0]
    leakage_percentage = (overlap_count / X_test.shape[0]) * 100 if X_test.shape[0] > 0 else 0
    
    result = {
        "success": overlap_count == 0,
        "train_test_separation": {
            "n_train_samples": int(X_train.shape[0]),
            "n_test_samples": int(X_test.shape[0]),
            "n_overlapping_samples": int(overlap_count),
            "leakage_percentage": float(leakage_percentage),
            "overlapping_indices": overlap_indices
        }
    }
    
    # Save results to JSON
    output_file = VALIDATION_OUTPUT_DIR / f"test_9_train_test_separation{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    status = "PASS" if result["success"] else "FAIL"
    print(f"[{status}] TEST 9 - Train-Test Separation ({overlap_count} overlapping samples)")


def test_label_consistency():
    """
    TEST 10: Label Consistency Validation
    Validates that identical feature vectors have identical labels.
    """
    
    features_path = Path(FEATURES_PATH)
    labels_path = Path(LABELS_PATH)
    
    if not features_path.exists() or not labels_path.exists():
        print(f"[SKIP] TEST 10 - Required files not found")
        return
    
    features = np.load(features_path)
    labels = np.load(labels_path)
    
    # Find duplicate feature vectors and check if their labels match
    conflicts = []
    n_conflicts = 0
    
    # Create a dictionary to store feature hash -> indices
    from collections import defaultdict
    feature_dict = defaultdict(list)
    
    for idx, feature_vec in enumerate(features):
        # Use hash of feature vector as key
        feature_hash = hash(feature_vec.tobytes())
        feature_dict[feature_hash].append(idx)
    
    # Check for conflicts in duplicate groups
    for feature_hash, indices in feature_dict.items():
        if len(indices) > 1:
            # Check if all labels are identical for these duplicate features
            first_label = labels[indices[0]]
            for idx in indices[1:]:
                if not np.array_equal(first_label, labels[idx]):
                    n_conflicts += 1
                    if len(conflicts) < 100:  # Limit stored conflicts
                        conflicts.append({
                            "indices": [int(i) for i in indices],
                            "n_duplicates": len(indices)
                        })
                    break
    
    result = {
        "success": n_conflicts == 0,
        "label_consistency": {
            "n_duplicate_groups_checked": len([v for v in feature_dict.values() if len(v) > 1]),
            "n_conflicting_groups": int(n_conflicts),
            "conflicting_groups": conflicts
        }
    }
    
    # Save results to JSON
    output_file = VALIDATION_OUTPUT_DIR / f"test_10_label_consistency{VALIDATION_SUFFIX}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    status = "PASS" if result["success"] else "FAIL"
    print(f"[{status}] TEST 10 - Label Consistency ({n_conflicts} conflicts)")


def run_validation_suite(validate_original: bool):
    """
    Run all validation tests on either original or cleaned data.
    
    Args:
        validate_original: If True, validates original data; if False, validates cleaned data
    """
    global FEATURES_PATH, LABELS_PATH, VALIDATION_SUFFIX
    
    # Set global variables for this validation run
    if validate_original:
        FEATURES_PATH = DATA_PATHS.get("features_original", DATA_PATHS["features"])
        LABELS_PATH = DATA_PATHS.get("labels_original", DATA_PATHS["labels"])
        VALIDATION_SUFFIX = "_original"
        dataset_name = "ORIGINAL (pre-cleaning)"
    else:
        FEATURES_PATH = DATA_PATHS["features"]
        LABELS_PATH = DATA_PATHS["labels"]
        VALIDATION_SUFFIX = "_clean"
        dataset_name = "CLEANED (post-cleaning)"
    
    print("\n" + "="*80)
    print(f"Validating: {dataset_name}")
    print("="*80 + "\n")
    
    try:
        test_raw_database()
    except Exception as e:
        print(f"[ERROR] TEST 1 - {e}")
    
    try:
        test_processed_features()
    except Exception as e:
        print(f"[ERROR] TEST 2 - {e}")
    
    try:
        test_labels()
    except Exception as e:
        print(f"[ERROR] TEST 3 - {e}")
    
    try:
        test_feature_label_consistency()
    except Exception as e:
        print(f"[ERROR] TEST 4 - {e}")
    
    try:
        test_label_imbalance()
    except Exception as e:
        print(f"[ERROR] TEST 5 - {e}")
    
    try:
        test_sparsity_and_oversampling_compatibility()
    except Exception as e:
        print(f"[ERROR] TEST 6 - {e}")
    
    try:
        test_multioutput_compatibility()
    except Exception as e:
        print(f"[ERROR] TEST 7 - {e}")
    
    try:
        test_duplicates()
    except Exception as e:
        print(f"[ERROR] TEST 8 - {e}")
    
    # TEST 9 is only applicable to cleaned data (train/test split files)
    if not validate_original:
        try:
            test_train_test_separation()
        except Exception as e:
            print(f"[ERROR] TEST 9 - {e}")
    
    try:
        test_label_consistency()
    except Exception as e:
        print(f"[ERROR] TEST 10 - {e}")


if __name__ == "__main__":
    """
    Execute all data validation tests on BOTH original and cleaned datasets.
    
    Tests are independent and handle failures gracefully.
    Test suite completion is guaranteed even if individual tests fail.
    """
    print("\n" + "="*80)
    print("GREAT EXPECTATIONS DATA VALIDATION SUITE")
    print("Hopcroft Skill Classification Project")
    print("="*80 + "\n")
    print("This suite validates BOTH original and cleaned datasets:")
    print("  1. ORIGINAL data - documents baseline data quality issues")
    print("  2. CLEANED data  - verifies data is ready for training")
    
    # Validate ORIGINAL data first (if exists)
    print("\n" + "-"*80)
    print("PHASE 1: Validating ORIGINAL processed data")
    print("-"*80)
    run_validation_suite(validate_original=True)
    
    # Validate CLEANED data (if exists)
    print("\n" + "-"*80)
    print("PHASE 2: Validating CLEANED processed data")
    print("-"*80)
    run_validation_suite(validate_original=False)
    
    # Summary
    print("\n" + "="*80)
    print("VALIDATION COMPLETE")
    print("="*80)
    print(f"\nResults saved to: {VALIDATION_OUTPUT_DIR.absolute()}")
    print("\nGenerated files:")
    for json_file in sorted(VALIDATION_OUTPUT_DIR.glob("test_*.json")):
        print(f"  - {json_file.name}")
