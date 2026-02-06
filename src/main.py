import os
import sys
import joblib
import pandas as pd

# =============================================================================
# 0. PATH SETUP
# =============================================================================
# Add Project Root to Python's search path to allow local imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.append(project_root)

# Local Imports
from utility.config_loader import load_config
from utility.utils_predictor import handle_rare_classes
from utility.feature_extraction import _make_feature_matrix, compute_numeric_features
from utility.make_predictions import check_smart_match, hierarchical_predict_hybrid_xgboost
from src.model_trainer import (
    build_hierarchical_models_xgboost, 
    safe_stratified_train_test_split
)
from src.visualization import (
    plot_confusion_matrix_level1, 
    plot_sub_issue_matrix
)
from reports.report_helper import (
    print_hierarchical_importance, 
    plot_shap_summary, 
    plot_single_prediction_force
)

def main():
    # =========================================================================
    # 1. SETUP & CONFIGURATION
    # =========================================================================
    print(">>> [1/6] Loading Configuration...")
    config = load_config("settings.yaml")
    
    # Path settings
    TRAINING_DATA_PATH = config.get("TRAINING_DATA_PATH")
    UNSEEN_DATA_PATH = config.get("UNSEEN_DATA_PATH")
    PREDICTIONS_OUTPUT_PATH = config.get("PREDICTIONS_OUTPUT_PATH")
    
    # Construct model output path relative to project root
    # (Replaces hardcoded r"\models\model_artifacts.pkl")
    MODEL_OUTPUT_PATH = os.path.join(project_root, "models", "model_artifacts.pkl")

    # Model settings
    model_conf = config.get("MODEL_CONFIG", {})

    # =========================================================================
    # 2. LOAD DATA
    # =========================================================================
    print(f">>> [2/6] Loading Data from {TRAINING_DATA_PATH}...")
    if not os.path.exists(TRAINING_DATA_PATH):
        raise FileNotFoundError(f"Could not find {TRAINING_DATA_PATH}")
    
    training_df = pd.read_excel(TRAINING_DATA_PATH)
    print(f"    Original Row Count: {len(training_df)}")

    # Augment/Fix Rare Classes
    targets_to_fix = ["Issue Type", "Sub Issue Type", "Resolution code"] 
    for col in targets_to_fix:
        if col in training_df.columns:
            training_df = handle_rare_classes(training_df, target_col=col, min_samples=5)
        else:
            print(f"    WARNING: Column '{col}' not found. Skipping augmentation.")
            
    print(f"    Final Row Count: {len(training_df)} (after augmentation).")

    print(f">>> [2.1/6] Loading Data from {UNSEEN_DATA_PATH}...")
    if not os.path.exists(UNSEEN_DATA_PATH):
        raise FileNotFoundError(f"Could not find {UNSEEN_DATA_PATH}")
    
    unseen_data_df = pd.read_excel(UNSEEN_DATA_PATH)
    print(f"    Loaded {len(unseen_data_df)} rows.")

    # =========================================================================
    # 3. TRAIN MODELS
    # =========================================================================
    print(">>> [3/6] Starting Hierarchical Training Pipeline...")
    
    artifacts, processed_data = build_hierarchical_models_xgboost(
        data=training_df,
        max_features=model_conf.get("MAX_FEATURES", 1500),
        test_size=0.2,
        random_state=42,
        # Hyperparameters
        n_estimators_issue=model_conf.get("N_ESTIMATORS", 200),
        class_weight_mode=model_conf.get("CLASS_WEIGHT_MODE", "balanced")
    )

    # =========================================================================
    # 4. SAVE ARTIFACTS
    # =========================================================================
    print(f">>> [4/6] Saving Artifacts to {MODEL_OUTPUT_PATH}...")
    os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
    joblib.dump(artifacts, MODEL_OUTPUT_PATH)
    print("    Save Complete.")

    # =========================================================================
    # 5. PREDICT ON NEW DATA (Optional)
    # =========================================================================
    if PREDICTIONS_OUTPUT_PATH:
        # Run Prediction
        predictions = hierarchical_predict_hybrid_xgboost(unseen_data_df, artifacts)

        # Apply Smart Match Logic 
        predictions["Prediction Match"] = predictions.apply(check_smart_match, axis=1)

        # Export
        predictions.to_excel(PREDICTIONS_OUTPUT_PATH, index=False, engine="openpyxl")
        print(f"    Exported to: {PREDICTIONS_OUTPUT_PATH}")
    else:
        print("    >>> No output path for predictions configured.")

    # =========================================================================
    # 6. ANALYSIS (Feature Importance & SHAP)
    # =========================================================================
    print(">>> [5/6] Generating Explainability Reports...")
    
    print_hierarchical_importance(artifacts, top_n=15)
    
    # SHAP Analysis Setup
    print("\n    Running SHAP Analysis (Sample 200 rows)...")
    
    # Reconstruct the Feature Matrix (Identical to Training)
    numeric_cols = artifacts["numeric_feature_names"]
    numeric_df = compute_numeric_features(processed_data)[numeric_cols]
    
    X_full, _ = _make_feature_matrix(
        processed_data["combined_text"], 
        numeric_df,                       
        fit_tfidf=False,
        vectorizer=artifacts["tfidf"]
    )
    
    # Convert to dense for SHAP
    X_sample = X_full[:200].toarray() 

    # NOTE: Uncomment the lines below to enable plotting
    # Plot Global Summary for Class 0 (Change class_index as needed)
    # plot_shap_summary(artifacts, X_sample, class_index=0)

    # Explain a specific prediction (e.g., Row 0)
    # plot_single_prediction_force(artifacts, X_sample, row_index=0, class_index=0)

    # =========================================================================
    # 7. VISUALIZATION (Confusion Matrix)
    # =========================================================================
    print(">>> [6/6] Plotting Confusion Matrix...")
    
    # Get True Labels (Force String to be safe)
    y_true_str = processed_data["Issue Type"].fillna("").astype(str)
    y_true = artifacts["encoders"]["issue"].transform(y_true_str)
    
    # Re-create the Test Split (MUST MATCH TRAINING SEED)
    # This ensures we plot the matrix for the TEST set, not training data
    _, X_test, _, y_test = safe_stratified_train_test_split(
         X_full, 
         y_true, 
         test_size=0.2, 
         random_state=42
    )
    
    plot_confusion_matrix_level1(artifacts, X_test, y_test)
  
    print(">>> [6.5/6] Plotting Sub-Issue Matrix for 'AP'...")
    
    # Get Raw String Columns (Safe from NaN)
    y_true_issue_str = processed_data["Issue Type"].fillna("").astype(str)
    y_true_sub_str = processed_data["Sub Issue Type"].fillna("").astype(str)
    
    plot_sub_issue_matrix(
        artifacts, 
        X_full,             # The sparse matrix
        y_true_issue_str,   # "AP", "Switch", etc.
        y_true_sub_str,     # "Offline", "Slow", etc.
        parent_issue_name="Switch" 
    )

    print("\n>>> PIPELINE COMPLETE.")

if __name__ == "__main__":
    main()