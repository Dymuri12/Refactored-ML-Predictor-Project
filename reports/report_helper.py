import scipy
import scipy.stats as ss
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from typing import List, Dict, Any, Union

# =============================================================================
# 1. FEATURE IMPORTANCE UTILITIES
# =============================================================================

def get_feature_importance(
    model: Any, 
    tfidf_vectorizer: Any, 
    numeric_cols: List[str], 
    top_n: int = 20
) -> pd.DataFrame:
    """
    Extracts feature importances from an XGBoost (or RF) model.
    Handles matching feature names from TF-IDF and Numeric columns.
    """
    # 1. Get feature names from TF-IDF (handle sklearn versions)
    try:
        tfidf_features = tfidf_vectorizer.get_feature_names_out()
    except AttributeError:
        tfidf_features = tfidf_vectorizer.get_feature_names()
    
    # 2. Combine with numeric feature names
    # CRITICAL: This order must match the order in hstack() -> [Text, Numeric]
    all_features = np.concatenate([tfidf_features, numeric_cols])
    
    # 3. Get importances
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame()
        
    importances = model.feature_importances_
    
    # 4. Verify lengths
    if len(all_features) != len(importances):
        # Fallback: XGBoost sometimes drops unused features in raw JSON dumps
        print(f"Warning: Feature length mismatch ({len(all_features)} names vs {len(importances)} values). Returning empty.")
        return pd.DataFrame()

    df_imp = pd.DataFrame({
        "Feature": all_features,
        "Importance": importances
    })
    
    return df_imp.sort_values(by="Importance", ascending=False).head(top_n)


def print_hierarchical_importance(artifacts: Dict[str, Any], top_n: int = 15):
    """
    Prints feature importance for Level 1 (Issue), Level 2 (Sub-Issue), and Level 3 (Resolution).
    Includes logic to handle 'Single-Class Optimized' models.
    """
    
    # Helper to decode class names from the specific encoder used by that model
    def get_class_names(model, encoder):
        if hasattr(model, "classes_"):
            # XGBoost classes_ might be [0, 1, 2], we need to map them back to strings
            return encoder.inverse_transform(model.classes_)
        return ["Unknown"]

    # =========================================================================
    # LEVEL 1: Main Issue Type
    # =========================================================================
    print(f"\n{'#'*80}")
    print("### LEVEL 1: ISSUE TYPE MODEL")
    print(f"{'#'*80}")

    main_tuple = artifacts["model_issue"]
    # Unpack (model, encoder)
    main_model = main_tuple[0] if isinstance(main_tuple, tuple) else main_tuple
    main_encoder = main_tuple[1] if isinstance(main_tuple, tuple) else artifacts["encoders"]["issue"]

    # Print Predictable Classes
    class_names = get_class_names(main_model, main_encoder)
    print(f"Predicting {len(class_names)} Classes: {', '.join(map(str, class_names))}\n")

    df_l1 = get_feature_importance(
        model=main_model,
        tfidf_vectorizer=artifacts["tfidf"],
        numeric_cols=artifacts["numeric_feature_names"],
        top_n=top_n
    )
    print(df_l1.to_string(index=False))

    # =========================================================================
    # LEVEL 2: Sub-Issue Type
    # =========================================================================
    sub_models = artifacts["sub_issue_models"]
    le_issue = artifacts["encoders"]["issue"]

    if sub_models:
        print(f"\n\n{'#'*80}")
        print(f"### LEVEL 2: SUB-ISSUE MODELS ({len(sub_models)} models)")
        print(f"{'#'*80}")

        for issue_idx, stored_item in sub_models.items():
            # Decode parent name: 11 -> "Switch"
            try:
                parent_name = le_issue.inverse_transform([issue_idx])[0]
            except Exception:
                parent_name = f"Issue_ID_{issue_idx}"

            # Unpack
            model_or_val = stored_item[0] if isinstance(stored_item, tuple) else stored_item
            local_encoder = stored_item[1] if isinstance(stored_item, tuple) else None

            print(f"\n>>> Parent: '{parent_name}'")

            if hasattr(model_or_val, "feature_importances_"):
                # It's a real model
                classes = get_class_names(model_or_val, local_encoder)
                print(f"    Classes: {classes}")
                
                df = get_feature_importance(
                    model=model_or_val,
                    tfidf_vectorizer=artifacts["tfidf"],
                    numeric_cols=artifacts["numeric_feature_names"],
                    top_n=10  # Show fewer for sub-models to keep log readable
                )
                print(df.to_string(index=False))
            else:
                # It's an integer (Optimization)
                target_class = local_encoder.inverse_transform([model_or_val])[0] if local_encoder else model_or_val
                print(f"    [Single Class Optimization] Always predicts: '{target_class}'")

    # =========================================================================
    # LEVEL 3: Resolution Code
    # =========================================================================
    res_models = artifacts.get("resolution_models", {})
    le_sub = artifacts["encoders"]["sub_issue"]

    if res_models:
        print(f"\n\n{'#'*80}")
        print(f"### LEVEL 3: RESOLUTION MODELS ({len(res_models)} models)")
        print(f"{'#'*80}")

        for (issue_idx, sub_idx), stored_item in res_models.items():
            # Decode parent names
            try:
                issue_name = le_issue.inverse_transform([issue_idx])[0]
                sub_name = le_sub.inverse_transform([sub_idx])[0]
            except Exception:
                issue_name, sub_name = str(issue_idx), str(sub_idx)

            # Unpack
            model_or_val = stored_item[0] if isinstance(stored_item, tuple) else stored_item
            local_encoder = stored_item[1] if isinstance(stored_item, tuple) else None

            print(f"\n>>> Context: '{issue_name}' -> '{sub_name}'")

            if hasattr(model_or_val, "feature_importances_"):
                # Real Model
                classes = get_class_names(model_or_val, local_encoder)
                print(f"    Classes: {classes}")

                df = get_feature_importance(
                    model=model_or_val,
                    tfidf_vectorizer=artifacts["tfidf"],
                    numeric_cols=artifacts["numeric_feature_names"],
                    top_n=10
                )
                print(df.to_string(index=False))
            else:
                # Optimization
                target_class = local_encoder.inverse_transform([model_or_val])[0] if local_encoder else model_or_val
                print(f"    [Single Class Optimization] Always predicts: '{target_class}'")


def cramers_v(x, y, data=None):
    """
    Calculates Cramér's V statistic for categorical-categorical association.
    Range: [0, 1] -> 0 = No association, 1 = Perfect association.
    """
    # Allow calling with series or within a dataframe
    if data is not None:
        confusion_matrix = pd.crosstab(data[x], data[y])
    else:
        confusion_matrix = pd.crosstab(x, y)
    
    # If there's no data or single value, return 0
    if confusion_matrix.size == 0:
        return 0.0
        
    chi2 = ss.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    
    # Correction for bias (makes it more accurate for small data)
    with np.errstate(divide='ignore', invalid='ignore'):
        phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
        rcorr = r - ((r-1)**2)/(n-1)
        kcorr = k - ((k-1)**2)/(n-1)
        
        if min((kcorr-1), (rcorr-1)) == 0:
            return 0.0
            
        return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))


# =============================================================================
# 2. SHAP EXPLAINABILITY
# =============================================================================

def plot_shap_summary(artifacts, X_sample, class_index=0):
    """
    Plots the SHAP summary. Handles both Binary (single matrix) and Multiclass (list) outputs.
    Includes fix for Sparse Matrix compatibility.
    """
    # 1. Unpack Model & Tools
    model = artifacts["model_issue"]
    model = model[0] if isinstance(model, tuple) else model
    
    # 2. Get Feature Names
    numeric_feats = artifacts.get("numeric_feature_names", [])
    tfidf = artifacts["tfidf"]
    
    # Handle different sklearn versions
    if hasattr(tfidf, "get_feature_names_out"):
        tfidf_feats = list(tfidf.get_feature_names_out())
    else:
        tfidf_feats = list(tfidf.get_feature_names())
        
    feature_names = numeric_feats + tfidf_feats

    # 3. SAFETY: Convert Sparse Matrix to Dense DataFrame
    # This fixes the "Shape" errors by ensuring X is exactly what SHAP expects.
    if scipy.sparse.issparse(X_sample):
        X_sample = X_sample.toarray()
        
    # Create a DataFrame so the plot shows real column names
    X_df = pd.DataFrame(X_sample, columns=feature_names)

    # 4. Calculate SHAP
    print(f"Generating Summary Plot for Class Index {class_index}...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # 5. Handle Binary vs Multiclass Formats
    # CASE A: Multiclass (Returns a list of matrices: [Class0, Class1, ...])
    if isinstance(shap_values, list):
        print(f"    Detected Multiclass SHAP output (Classes: {len(shap_values)}).")
        # Safety check for index
        if class_index >= len(shap_values):
            print(f"    Error: Class Index {class_index} out of bounds. Using 0.")
            class_index = 0
        class_shap_values = shap_values[class_index]
        
    # CASE B: Binary (Returns a single matrix for the positive class)
    else:
        print("    Detected Binary SHAP output.")
        class_shap_values = shap_values

    # 6. Plot
    
    plt.figure(figsize=(10, 6))
    
    shap.summary_plot(
        class_shap_values, 
        X_df, # Pass the DataFrame, not the raw array
        plot_type="dot", 
        show=True
    )

    
def plot_single_prediction_force(artifacts: Dict[str, Any], X_sample, row_index=0, class_index=0):
    """
    Explains ONE single ticket using an interactive Force Plot.
    Note: This creates an HTML file/visualization.
    """
    # 1. Unpack
    model = artifacts["model_issue"]
    model = model[0] if isinstance(model, tuple) else model
    
    # 2. Feature Names
    numeric_feats = artifacts.get("numeric_feature_names", [])
    tfidf = artifacts["tfidf"]
    
    if hasattr(tfidf, "get_feature_names_out"):
        tfidf_feats = list(tfidf.get_feature_names_out())
    else:
        tfidf_feats = list(tfidf.get_feature_names())
        
    feature_names = numeric_feats + tfidf_feats
    
    # 3. Calculate
    # Ensure X_sample is dense
    if scipy.sparse.issparse(X_sample):
        X_sample = X_sample.toarray()
        
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # 4. Handle Binary vs Multiclass Selection
    if isinstance(shap_values, list):
        # Multiclass: Select the specific class matrix
        shap_values_matrix = shap_values[class_index]
        base_value = explainer.expected_value[class_index]
    else:
        # Binary: Single matrix
        shap_values_matrix = shap_values
        # expected_value might be a list [v0, v1] or scalar depending on version
        if isinstance(explainer.expected_value, list) or isinstance(explainer.expected_value, np.ndarray):
             base_value = explainer.expected_value[1] if len(explainer.expected_value) > 1 else explainer.expected_value[0]
        else:
             base_value = explainer.expected_value

    # 5. Plot
    print(f"Generating Force Plot for Ticket #{row_index}, Class Index {class_index}...")
    
    
    shap.force_plot(
        base_value,                         # Base value (average probability)
        shap_values_matrix[row_index],      # Impact of features for this row
        X_sample[row_index],                # The actual feature values
        feature_names=feature_names,
        matplotlib=True,                    # Render as static image
        show=True
    )