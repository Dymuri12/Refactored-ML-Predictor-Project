import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from utility.feature_extraction import (
    _make_feature_matrix, 
    compute_numeric_features, 
    preprocess_case_with_short_desc_and_resolution
)
from utility.utils_predictor import (
    describe_class_distribution, 
    safe_stratified_train_test_split
)

def build_hierarchical_models_xgboost(
    data: pd.DataFrame, 
    max_features: int = 1500, 
    test_size: float = 0.2, 
    random_state: int = 42,
    n_estimators_issue: int = 200, 
    n_estimators_sub: int = 200, 
    n_estimators_res: int = 200,
    class_weight_mode: str = "balanced",
    min_weight: float = None, 
    max_weight: float = None,
):
    """
    Hierarchical Training using XGBoost.
    Includes fixes for:
    1. 'tuple' object has no attribute 'strip' (Data Cleaning)
    2. 'target_names' mismatch (Classification Report)
    """
    
    # Handle legacy weight mode naming
    if class_weight_mode == "balanced_subsample":
        class_weight_mode = "balanced"

    # =========================================================================
    # 1. SETUP & PREPROCESSING
    # =========================================================================
    required_cols = ["Issue Type", "Sub Issue Type", "Resolution code"]
    for col in required_cols:
        if col not in data.columns:
            raise ValueError(f"Missing required column: '{col}'")

    # Determine column names dynamically
    short_desc_col = "Short description" if "Short description" in data.columns else "Short Description"
    if short_desc_col not in data.columns:
        data[short_desc_col] = ""
        
    notes_col = "Resolution notes" if "Resolution notes" in data.columns else "Resolution Notes"
    if notes_col not in data.columns:
        data[notes_col] = ""

    # --- CRITICAL FIX: Force everything to string to prevent 'tuple' errors ---
    data["Issue Type"] = data["Issue Type"].fillna("").astype(str)
    data["Sub Issue Type"] = data["Sub Issue Type"].fillna("").astype(str)
    data["Resolution code"] = data["Resolution code"].fillna("").astype(str)
    
    # Fill missing notes with a placeholder
    data[notes_col] = data[notes_col].fillna("on hold—no resolution notes").astype(str)
    data[short_desc_col] = data[short_desc_col].fillna("").astype(str)

    print("Preprocessing text...")
    
    # Apply preprocessing logic
    features_df = data.apply(
        lambda row: preprocess_case_with_short_desc_and_resolution(
            row.get(short_desc_col), 
            row.get(notes_col)
        ), 
        axis=1
    ).pipe(pd.json_normalize)
    
    # Concatenate features back to data
    data = pd.concat(
        [data.reset_index(drop=True), features_df.reset_index(drop=True)], 
        axis=1
    )

    # Create flag for missing notes
    null_values = {"", "on hold—no resolution notes", "n/a", "na", "nan"}
    data["missing_notes"] = data[notes_col].apply(
        lambda x: int(pd.isna(x) or str(x).strip().lower() in null_values)
    )

    # =========================================================================
    # 2. ENCODING
    # =========================================================================
    le_issue = LabelEncoder()
    data["Issue Type Encoded"] = le_issue.fit_transform(data["Issue Type"])
    
    le_sub = LabelEncoder()
    data["Sub Issue Type Encoded"] = le_sub.fit_transform(data["Sub Issue Type"])
    
    le_res = LabelEncoder()
    data["Resolution Code Encoded"] = le_res.fit_transform(data["Resolution code"])

    # Compute Numeric Features
    numeric_df = compute_numeric_features(data)
    
    # Create Feature Matrix (TF-IDF + Numeric)
    X_features, tfidf = _make_feature_matrix(
        text_series=data["combined_text"],  
        numeric_df=numeric_df,              
        fit_tfidf=True,                      
        max_features=max_features            
    )
    
    # =========================================================================
    # 3. HELPER FUNCTIONS
    # =========================================================================
    def get_xgb_model(n_est, num_classes):
        """Returns a configured XGBClassifier instance."""
        return XGBClassifier(
            n_estimators=n_est,
            learning_rate=0.1,
            max_depth=6, 
            n_jobs=-1,
            random_state=random_state,
            objective='multi:softmax', 
            num_class=num_classes, 
            verbosity=0
        )

    def get_fit_weights(y_data):
        """Computes sample weights if balanced mode is enabled."""
        if class_weight_mode == "balanced":
            # Safety check: Cannot balance if only 1 class exists
            if len(np.unique(y_data)) < 2: 
                return None
            return compute_sample_weight("balanced", y_data)
        return None

    # =========================================================================
    # 4. TRAIN LEVEL 1: ISSUE TYPE
    # =========================================================================
    print("\nTraining Issue Type model (XGBoost)...")
    
    y_train_L1 = data["Issue Type Encoded"].values
    target_names = list(le_issue.classes_) 
    num_classes_L1 = len(target_names)
    
    # Stratified Split
    X_train, X_test, y_train, y_test = safe_stratified_train_test_split(
        X_features, y_train_L1, 
        test_size=test_size, 
        random_state=random_state
    )
    
    describe_class_distribution(y_train, target_names, "Issue Type (Train)") 

    # Train Model
    model_issue = get_xgb_model(n_estimators_issue, num_classes_L1)
    w_train = get_fit_weights(y_train)
    model_issue.fit(X_train, y_train, sample_weight=w_train)
    
    # Evaluate
    y_pred = model_issue.predict(X_test)
    
    
    # --- CRITICAL FIX: Safe Classification Report ---
    # Generate list of all IDs to ensure report handles missing classes in test set
    all_labels = list(range(len(target_names)))

    print("Issue Type Report:\n", classification_report(
        y_test, 
        y_pred, 
        labels=all_labels,          # Forces report to use all classes
        target_names=target_names,  # Names match the labels
        zero_division=0
    ))

    # =========================================================================
    # 5. TRAIN LEVELS 2 & 3: SUB-MODELS
    # =========================================================================
    print("\nTraining Sub-models (XGBoost)...")
    sub_models = {} 
    res_models = {}
    
    # --- Level 2: Sub Issue Type ---
    for issue_lbl in np.unique(data["Issue Type Encoded"]):
        subset = data[data["Issue Type Encoded"] == issue_lbl]
        if len(subset) == 0: 
            continue

        idxs = data.index.get_indexer(subset.index)
        y_global = subset["Sub Issue Type Encoded"].to_numpy()
        
        # Local Encoding for this specific parent
        le_local = LabelEncoder()
        y_local = le_local.fit_transform(y_global)
        unique_classes = np.unique(y_local)
        
        if len(unique_classes) < 2:
            # Trivial case: Only one sub-issue exists for this issue type
            single_val = int(unique_classes[0])
            sub_models[issue_lbl] = (single_val, le_local)
        else:
            # Train a specific classifier for this branch
            n_classes_local = len(le_local.classes_)
            clf_sub = get_xgb_model(n_estimators_sub, n_classes_local)
            
            w_sub = get_fit_weights(y_local)
            clf_sub.fit(X_features[idxs], y_local, sample_weight=w_sub)
            sub_models[issue_lbl] = (clf_sub, le_local)

    # --- Level 3: Resolution Code ---
    for (issue_lbl, sub_lbl), subset in data.groupby(["Issue Type Encoded", "Sub Issue Type Encoded"]):
        if len(subset) == 0: 
            continue
        
        idxs = data.index.get_indexer(subset.index)
        y_global = subset["Resolution Code Encoded"].to_numpy()
        
        # Local Encoding
        le_local = LabelEncoder()
        y_local = le_local.fit_transform(y_global)
        unique_classes = np.unique(y_local)

        if len(unique_classes) < 2:
            # Trivial case
            single_val = int(unique_classes[0])
            res_models[(issue_lbl, sub_lbl)] = (single_val, le_local)
        else:
            # Train specific classifier
            n_classes_local = len(le_local.classes_)
            clf_res = get_xgb_model(n_estimators_res, n_classes_local)
            
            w_res = get_fit_weights(y_local)
            clf_res.fit(X_features[idxs], y_local, sample_weight=w_res)
            res_models[(issue_lbl, sub_lbl)] = (clf_res, le_local)

    print("✅ XGBoost Training Complete.")
    
    # Return artifacts and processed data
    return {
        "tfidf": tfidf,
        "model_issue": (model_issue, le_issue),
        "sub_issue_models": sub_models,
        "resolution_models": res_models,
        "encoders": {
            "issue": le_issue,
            "sub_issue": le_sub,
            "resolution": le_res
        },
        "numeric_feature_names": list(numeric_df.columns),
        "short_desc_col": short_desc_col,
        "notes_col": notes_col
    }, data