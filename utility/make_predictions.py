
import numpy as np
import pandas as pd
from typing import Any, Dict, Tuple
from utility.feature_extraction import preprocess_new_data

def hierarchical_predict_hybrid_xgboost(new_data: pd.DataFrame, artifacts: Dict[str, Any]) -> pd.DataFrame:
    """
    Hybrid Prediction for XGBoost.
    
    Logic Strategy:
    1. Uses INTEGERS for internal logic flow (matching training dictionary keys).
    2. Uses STRINGS for final DataFrame output (readability).
    3. Handles both Model-based predictions and Constant-value optimizations.
    """
    print(">>> Starting Hierarchical Prediction...")
    
    # 1. Load Encoders
    le_issue = artifacts["encoders"]["issue"]
    le_sub = artifacts["encoders"]["sub_issue"]
    le_res = artifacts["encoders"]["resolution"]
    
    # 2. Preprocess Data
    # Returns df_pred (copy of data) and X_new (Sparse Matrix aligned with training vocab)
    df_pred, X_new = preprocess_new_data(new_data.copy(), artifacts)
    
    # Initialize Output Columns
    df_pred["Predicted Issue Type"] = ""
    df_pred["Predicted Sub Issue Type"] = ""
    df_pred["Predicted Resolution Code"] = ""

    # =========================================================================
    # LEVEL 1: ISSUE TYPE
    # =========================================================================
    print("    Predicting Level 1 (Issue Type)...")
    
    if len(df_pred) == 0: 
        return df_pred

    # Get the model (artifacts["model_issue"] is a tuple: (model, encoder))
    model_issue, _ = artifacts["model_issue"] 
    
    # A. Predict INTEGERS (Global IDs)
    # The model predicts the encoded integers directly (0, 1, 2...)
    preds_L1_int = model_issue.predict(X_new).astype(int)
    
    # B. Convert to String for DataFrame (Display only)
    df_pred["Predicted Issue Type"] = le_issue.inverse_transform(preds_L1_int)

    # =========================================================================
    # LEVEL 2: SUB ISSUE TYPE
    # =========================================================================
    print("    Predicting Level 2 (Sub Issue)...")
    
    # Placeholder for Global Integer IDs (Used as keys for Level 3 lookup)
    preds_L2_int_global = np.full(len(df_pred), -1) 
    
    # Iterate through unique Predicted Issue IDs (Integers)
    unique_issue_ids = np.unique(preds_L1_int)
    
    for issue_id in unique_issue_ids:
        # Find rows where we predicted this specific Issue ID
        idxs = np.where(preds_L1_int == issue_id)[0]
        
        # Dictionary Lookup: Use the INTEGER key directly (matches training keys)
        if issue_id in artifacts["sub_issue_models"]:
            model_data = artifacts["sub_issue_models"][issue_id]
            model_or_val, le_local_sub = model_data
            
            # A. Predict Local ID (0..N for this specific subset)
            if hasattr(model_or_val, "predict"):
                p_local = model_or_val.predict(X_new[idxs])
            else:
                # Constant value case (only 1 class existed in training)
                p_local = np.full(len(idxs), model_or_val)
            
            p_local = p_local.astype(int)
            
            # B. Transform Local ID -> Global ID (Integer)
            # This aligns with data["Sub Issue Type Encoded"] from training
            p_global_int = le_local_sub.inverse_transform(p_local)
            preds_L2_int_global[idxs] = p_global_int
            
            # C. Convert to String for DataFrame (Display)
            df_pred.iloc[idxs, df_pred.columns.get_loc("Predicted Sub Issue Type")] = le_sub.inverse_transform(p_global_int)
            
        else:
            df_pred.iloc[idxs, df_pred.columns.get_loc("Predicted Sub Issue Type")] = "Unknown Issue Logic"

    # =========================================================================
    # LEVEL 3: RESOLUTION CODE (Closed Only)
    # =========================================================================
    print("    Predicting Level 3 (Resolution)...")
    
    # Only predict for closed tickets (where missing_notes == 0)
    mask_closed = (df_pred["missing_notes"] == 0)
    
    if mask_closed.any():
        # Create helper to group by (Issue ID, Sub Issue ID) - ALL INTEGERS
        df_helper = pd.DataFrame({
            "issue_id": preds_L1_int,
            "sub_id": preds_L2_int_global,
            "is_closed": mask_closed.values,
            "idx": range(len(df_pred))
        })
        
        # Filter: Closed tickets AND Valid Sub Issue predictions (not -1)
        df_active = df_helper[(df_helper["is_closed"] == True) & (df_helper["sub_id"] != -1)]
        
        # Group by Integer Keys
        for (iss_id, sub_id), group in df_active.groupby(["issue_id", "sub_id"]):
            target_idxs = group["idx"].values
            
            # Dictionary Lookup: Use Tuple of INTEGERS (matches training keys)
            key = (iss_id, sub_id)
            
            if key in artifacts["resolution_models"]:
                model_data = artifacts["resolution_models"][key]
                model_or_val, le_local_res = model_data
                
                # A. Predict Local ID
                if hasattr(model_or_val, "predict"):
                    p_local = model_or_val.predict(X_new[target_idxs])
                else:
                    # Constant value optimization
                    p_local = np.full(len(target_idxs), model_or_val)
                
                p_local = p_local.astype(int)
                
                # B. Transform Local ID -> Global ID (Integer)
                p_global_int = le_local_res.inverse_transform(p_local)
                
                # C. Convert to String for DataFrame
                decoded_res = le_res.inverse_transform(p_global_int)
                df_pred.iloc[target_idxs, df_pred.columns.get_loc("Predicted Resolution Code")] = decoded_res
                
            else:
                df_pred.iloc[target_idxs, df_pred.columns.get_loc("Predicted Resolution Code")] = "Unknown Pattern"

    print(">>> Prediction Complete.")
    return df_pred


def check_smart_match(row: pd.Series) -> str:
    """
    Validates prediction accuracy. 
    Returns 'Correctly Predicted' only if Issue and Sub-Issue match exactly,
    and Resolution matches OR is effectively 'open'.
    """
    # Helper to clean strings (handle NaN from empty Excel cells)
    def clean(val):
        return str(val).strip().lower().replace("nan", "")

    p_iss = clean(row.get("Predicted Issue Type", ""))
    a_iss = clean(row.get("Issue Type", ""))
    
    p_sub = clean(row.get("Predicted Sub Issue Type", ""))
    a_sub = clean(row.get("Sub Issue Type", ""))
    
    p_res = clean(row.get("Predicted Resolution Code", ""))
    a_res = clean(row.get("Resolution code", ""))

    # Logic: Issue & Sub MUST match. Resolution MUST match OR be "Ticket Open".
    # (Assuming "ticket open" implies the resolution isn't final yet)
    if p_iss == a_iss and p_sub == a_sub and (p_res == a_res or "ticket open" in p_res):
        return "Correctly Predicted"
    
    return "Incorrectly Predicted"

