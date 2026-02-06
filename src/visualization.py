import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from typing import Dict, Any, List, Union
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix_level1(artifacts: Dict[str, Any], X_test, y_test):
    """
    Plots a readable Confusion Matrix for Level 1 (Issue Type).
    
    Includes fixes for:
    1. X-axis label overlap (using rotation and alignment).
    2. Readable formatting for integers vs percentages.
    """
    # 1. Get Model & Names
    # artifacts["model_issue"] is expected to be a tuple: (model, label_encoder)
    model, le_issue = artifacts["model_issue"]
    class_names = le_issue.classes_  # e.g., ["AP", "Switch", "WAN Issues"...]
    
    # 2. Predict (Get Integers)
    y_pred = model.predict(X_test).astype(int)
    
    # 3. Compute Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # 4. Normalize (Optional: helpful to see % accuracy per class)
    # Uses 'float' division to get percentages
    # cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # 5. Plot
    # Increase figure size to give labels room
    plt.figure(figsize=(12, 10)) 
    
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d',          # 'd' for integers, '.2f' for float/percentages
        cmap='Blues', 
        xticklabels=class_names, 
        yticklabels=class_names
    )
    
    plt.ylabel('Actual (True) Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix - Issue Type')
    
    # --- CRITICAL FIX: Label Alignment ---
    # rotation=45: Slants the text so it fits.
    # ha='right': Anchors the end of the word to the tick (prevents floating labels).
    plt.xticks(rotation=45, ha='right') 
    plt.yticks(rotation=0)
    
    # Prevents cutting off the bottom labels when saving/viewing
    plt.tight_layout() 
    plt.show()

def explain_class_importance_shap(artifacts: Dict[str, Any], X_data, top_n: int = 10):
    """
    Calculates SHAP values to show feature importance PER CLASS for the Level 1 Model.
    
    Args:
        artifacts: The dictionary returned by your training function.
        X_data: A SAMPLE of the feature matrix (e.g., X_test[:500]). 
                Do not pass the full dataset if >10k rows or it will be slow.
        top_n: Number of top features to show per class.
    """
    print(f"\n{'='*80}")
    print("CALCULATING CLASS-SPECIFIC IMPORTANCE (SHAP)")
    print(f"{'='*80}")

    # 1. Get Model and Encoder (Level 1)
    main_tuple = artifacts["model_issue"]
    model = main_tuple[0] if isinstance(main_tuple, tuple) else main_tuple
    le = artifacts["encoders"]["issue"]
    
    # 2. Get Feature Names
    # Reconstruct column names: Numeric first, then TF-IDF words
    numeric_feats = artifacts.get("numeric_feature_names", [])
    
    # Handle TF-IDF feature names safely (sklearn version compatibility)
    tfidf = artifacts["tfidf"]
    if hasattr(tfidf, "get_feature_names_out"):
        tfidf_feats = list(tfidf.get_feature_names_out())
    else:
        tfidf_feats = list(tfidf.get_feature_names())
        
    feature_names = numeric_feats + tfidf_feats

    # 3. Create Explainer
    # TreeExplainer is optimized for XGBoost and is much faster than KernelExplainer
    explainer = shap.TreeExplainer(model)
    
    # 4. Calculate SHAP values
    print(f"Computing SHAP values for {X_data.shape[0]} samples...")
    # For multi-class, this returns a list of matrices: [Matrix_Class0, Matrix_Class1, ...]
    shap_values = explainer.shap_values(X_data)
    
    # 5. Iterate through classes
    # model.classes_ contains the internal integers (e.g. 0, 1, 2)
    classes = model.classes_ 
    
    for i, class_idx in enumerate(classes):
        # Decode the class name (e.g., 3 -> "Hardware Failure")
        try:
            class_name = le.inverse_transform([class_idx])[0]
        except Exception:
            class_name = f"Class_{class_idx}"
        
        # Get SHAP matrix for this specific class
        # shap_values is a list, where the i-th element corresponds to the i-th class
        class_shap = shap_values[i]
        
        # Calculate mean absolute impact of each feature for this class
        # (How much does this word push the probability of THIS class up or down?)
        mean_shap = np.abs(class_shap).mean(axis=0)
        
        # Get indices of top features
        top_indices = np.argsort(mean_shap)[::-1][:top_n]
        
        print(f"\n>>> Class: '{class_name}' predictors:")
        print(f"{'Feature':<35} | {'Impact (SHAP)':<15}")
        print("-" * 50)
        
        for idx in top_indices:
            # Safety check for index bounds
            if idx < len(feature_names):
                feat_name = feature_names[idx]
                score = mean_shap[idx]
                print(f"{feat_name:<35} | {score:.4f}")
            else:
                print(f"Index {idx} out of bounds (feature names missing?)")

def plot_sub_issue_matrix(artifacts: Dict[str, Any], X_full, y_true_issue, y_true_sub, parent_issue_name: str):
    """
    Plots Confusion Matrix for Sub-Issues of a specific Parent (e.g., 'AP').
    """
    # 1. Get Encoders
    le_issue = artifacts["encoders"]["issue"]
    le_sub = artifacts["encoders"]["sub_issue"]
    
    # 2. Get Parent ID
    try:
        parent_id = int(le_issue.transform([parent_issue_name])[0])
    except Exception:
        print(f"❌ Issue '{parent_issue_name}' not found in encoder.")
        return

    # 3. Retrieve the specific Sub-Model
    if parent_id not in artifacts["sub_issue_models"]:
        print(f"⚠️ No sub-model found for '{parent_issue_name}' (maybe it has no sub-issues?).")
        return
        
    model_data = artifacts["sub_issue_models"][parent_id]
    model_sub, le_local = model_data
    
    # 4. Filter Data (Find rows where ACTUAL Issue == Parent)
    # Ensure y_true_issue is transformed to ID for matching
    if hasattr(y_true_issue, 'iloc') and isinstance(y_true_issue.iloc[0], str):
         y_true_issue_ids = le_issue.transform(y_true_issue)
    elif isinstance(y_true_issue, pd.Series) and y_true_issue.dtype == object:
         y_true_issue_ids = le_issue.transform(y_true_issue)
    else:
         y_true_issue_ids = y_true_issue
         
    indices = np.where(y_true_issue_ids == parent_id)[0]
    
    if len(indices) == 0:
        print(f"⚠️ No data found for '{parent_issue_name}'.")
        return

    # Filter the matrix and the true sub-labels
    X_subset = X_full[indices]
    y_sub_true_global = y_true_sub.iloc[indices] if hasattr(y_true_sub, 'iloc') else y_true_sub[indices]

    # 5. Predict
    if isinstance(model_sub, int):
        # Constant value case (only 1 sub-issue exists)
        print(f"ℹ️ '{parent_issue_name}' has only one sub-issue type. Matrix skipped.")
        return
    else:
        y_sub_pred_local = model_sub.predict(X_subset).astype(int)

    # 6. Convert Preds (Local ID -> Global ID -> Text)
    y_sub_pred_global = le_local.inverse_transform(y_sub_pred_local)
    pred_names = le_sub.inverse_transform(y_sub_pred_global)
    
    # 7. Convert True Labels (Global ID/Text -> Text)
    # If they are already text, use them. If IDs, decode them.
    if np.issubdtype(np.array(y_sub_true_global).dtype, np.number):
        true_names = le_sub.inverse_transform(y_sub_true_global.astype(int))
    else:
        true_names = y_sub_true_global

    # 8. Plot
    labels = np.unique(np.concatenate((true_names, pred_names)))
    
    cm = confusion_matrix(true_names, pred_names, labels=labels)
    
    # Normalize with safety check for division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_norm, 
        annot=True, 
        fmt='.0%', 
        cmap='Greens',
        xticklabels=labels, 
        yticklabels=labels
    )
    
    plt.title(f"Sub-Issue Accuracy: {parent_issue_name}")
    plt.xlabel("Predicted Sub Issue")
    plt.ylabel("Actual Sub Issue")
    
    # Rotate x-labels for readability
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()