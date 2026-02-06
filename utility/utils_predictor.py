
import re
import math
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Union

from sklearn.model_selection import train_test_split 
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from utility.config_loader import load_config

# =============================================================================
# 1. CONFIGURATION & CONSTANTS
# =============================================================================
config = load_config("settings.yaml")

UPTIME_PARSER = re.compile(
    config.get("UPTIME_PARSER", r'(\d+)\s+(weeks?|days?|hours?|minutes?)'), 
    re.IGNORECASE
)


# =============================================================================
# 2. DATA AUGMENTATION & SPLITTING
# =============================================================================

def handle_rare_classes(df: pd.DataFrame, target_col: str, min_samples: int = 2) -> pd.DataFrame:
    """
    Identifies classes in 'target_col' that have fewer than 'min_samples' 
    and duplicates them until they meet the minimum requirement.
    """
    df = df.copy()
    
    # 1. Count instances per class
    class_counts = df[target_col].value_counts()
    
    # 2. Find classes that need boosting
    rare_classes = class_counts[class_counts < min_samples].index
    
    if len(rare_classes) > 0:
        print(f"Warning: Found {len(rare_classes)} rare classes with < {min_samples} samples. Augmenting...")
        
        rows_to_add = []
        
        for cls in rare_classes:
            current_count = class_counts[cls]
            needed = min_samples - current_count
            
            # Get the actual data row(s) for this class
            class_data = df[df[target_col] == cls]
            
            # Duplicate the row(s) 'needed' times
            # We use .sample() with replace=True to handle cases where we need 
            # to multiply the existing rows multiple times
            duplicates = class_data.sample(n=needed, replace=True, random_state=42)
            rows_to_add.append(duplicates)
            
        # 3. Append all duplicates to the main dataframe
        if rows_to_add:
            df = pd.concat([df] + rows_to_add, ignore_index=True)
            
    return df


def safe_stratified_train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Attempts a stratified split, falling back to random shuffle if rare classes
    (n < 2) prevent stratification.
    """
    # Fallback logic for rare classes (n < 2)
    vals, counts = np.unique(y, return_counts=True)
    
    if len(counts) > 0 and np.min(counts) < 2:
        print("[WARN] Rare class detected (n=1). Switching to random shuffle.")
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=True, stratify=None
        )
    
    try:
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        print("[WARN] Stratified split failed. Falling back to random shuffle.")
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=True
        )


# =============================================================================
# 3. CLASS WEIGHTS & METRICS
# =============================================================================

def get_class_weight_dict(y: np.ndarray, mode: str = "balanced", min_weight=None, max_weight=None):
    """Computes class weights for imbalanced datasets."""
    if mode is None or mode.lower() == "none": 
        return None
    if mode == "balanced_subsample": 
        return "balanced_subsample"
    
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    weights_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    
    if min_weight or max_weight:
        for k in weights_dict:
            if min_weight: 
                weights_dict[k] = max(min_weight, weights_dict[k])
            if max_weight: 
                weights_dict[k] = min(max_weight, weights_dict[k])
                
    return weights_dict


def describe_class_distribution(y: np.ndarray, class_names: List[str], label_name: str = "label"):
    """Prints a summary of class counts and percentages."""
    vals, counts = np.unique(y, return_counts=True)
    total = counts.sum()
    
    print(f"[Distribution] {label_name} — total={total}")
    
    for v, c in zip(vals, counts):
        # Look up the name using the integer index 'v'
        idx = int(v)
        name = class_names[idx] if idx < len(class_names) else "Unknown"
        
        print(f"  Class {idx} ({name}): count={int(c)} ({c/total:.2%})")


def print_confusion_matrix(y_true, y_pred, encoder, title="Confusion Matrix"):
    """Prints a labelled confusion matrix as a DataFrame."""
    labels = np.arange(len(encoder.classes_))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    idx = [f"true:{i}-{name}" for i, name in enumerate(encoder.classes_)]
    cols = [f"pred:{i}-{name}" for i, name in enumerate(encoder.classes_)]
    
    print(f"\n{title}\n", pd.DataFrame(cm, index=idx, columns=cols))


# =============================================================================
# 4. TEXT PARSING UTILS
# =============================================================================

def parse_uptime_to_minutes(uptime_text: str) -> Optional[int]:
    """
    Convert uptime text to minutes. Returns None if nothing matches.
    Supports tokens: weeks, days, hours, minutes.
    Example: '3 days, 2 hours, 5 minutes' -> 3*1440 + 2*60 + 5
    """
    if not uptime_text:
        return None
        
    time_map = {
        'week': 7 * 24 * 60, 'weeks': 7 * 24 * 60,
        'day': 24 * 60,      'days': 24 * 60,
        'hour': 60,          'hours': 60,
        'minute': 1,         'minutes': 1,
    }
    
    total = 0
    matched = False
    
    for number, unit in re.findall(UPTIME_PARSER, uptime_text):
        matched = True
        total += int(number) * time_map[unit.lower()]
        
    return total if matched else None

