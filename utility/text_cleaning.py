import math
import regex as re
from typing import Any, Optional, List, Set, Union
from utility.config_loader import load_config

# =============================================================================
# 1. CONFIGURATION & PATTERN COMPILATION
# =============================================================================
config = load_config()

# --- Network Speed Pattern ---
SPEED_PATTERN = re.compile(
    config.get("SPEED_PATTERN", r"(\d+(?:\.\d+)?)\s*(g|m)?\s*?bps"), 
    re.IGNORECASE
)

# --- NA / Null Value Patterns ---
NA_VALUES: Set[str] = set(config.get("NA_VALUES", []))

# Dynamically build: \b(n/a|n\.a\.|na|nan|none)\b based on YAML list
na_pattern_str = r"\b(" + "|".join([re.escape(x) for x in NA_VALUES]) + r")\b"
NA_PATTERN = re.compile(na_pattern_str, flags=re.IGNORECASE)

# --- Label / Template Patterns ---
# Removes headers like "Resolution Notes:", "Start Resolution Information", etc.
TEMPLATE_PATTERNS_LIST: List[str] = config.get("LABEL_PATTERNS", {}).get("LABEL_PATTERNS", [])
TEMPLATE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in TEMPLATE_PATTERNS_LIST]

# --- "No Needed" Patterns ---
# Joins the list into one big OR regex: (thd|st\d+|c\d+|...)
NO_NEEDED_PATTERNS_LIST: List[str] = config.get("NO_NEEDED_PATTERNS", [])
NO_NEEDED_PATTERNS = re.compile(r"|".join(NO_NEEDED_PATTERNS_LIST), flags=re.IGNORECASE)

# --- Punctuation Pattern ---
# Standard set of characters to strip out
PUNCT_PATTERN = re.compile(r"[|/\*\\~`^=<>\[\]\{\}\(\):;\"',!?#$%&+\-]")


# =============================================================================
# 2. HELPER FUNCTIONS
# =============================================================================

def _ensure_text(x: Any) -> str:
    """Safely converts input to a string, handling None and NaN."""
    try:
        if x is None:
            return ""
        if isinstance(x, float):
            return "" if math.isnan(x) else str(x)
        return str(x)
    except Exception:
        return ""


def _normalize_na(value: Any) -> Optional[str]:
    """Normalizes empty or NA strings to None."""
    # 1. Handle None immediately
    if value is None: 
        return None
    
    # 2. Safety Cast: Prevents "AttributeError: 'tuple' object has no attribute 'strip'"
    s_value = str(value) 
    
    # 3. Clean
    v = s_value.strip().lower().strip(". ")
    
    # 4. Check against NA set
    if v in NA_VALUES or v == "":
        return None
    return v


def _to_bool(value: Optional[str]) -> Optional[int]:
    """Converts string 'yes'/'no' patterns to 1/0."""
    v = _normalize_na(value)
    if v is None:
        return None
    if v.startswith("y"):
        return 1
    if v.startswith("n"):
        return 0
    return None


# =============================================================================
# 3. MAIN CLEANING LOGIC
# =============================================================================

def _clean_free_text(text: str) -> str:
    """
    Aggressive text cleaning for NLP. 
    Removes NO needed patterns, labels, punctuation, and normalizes technical terms.
    """
    # Safety check for non-string inputs (NaNs, floats, etc.)
    if not isinstance(text, str) or not text:
        return ""
        
    # Convert to lowercase for consistent processing
    cleaned = text.lower()

    # --- 1. Remove "No Needed" Artifacts ---
    # Efficiently removes all IDs/Noise defined in YAML in one pass
    cleaned = NO_NEEDED_PATTERNS.sub(" ", cleaned)

    # --- 2. Remove Labels/Headers ---
    # Iterates through complex patterns like "Start Resolution Info"
    for pat in TEMPLATE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)

    # --- 3. Normalize NA/Null Values ---
    # Replaces 'n/a', 'nan', 'none' with whitespace
    cleaned = NA_PATTERN.sub(" ", cleaned)

    # --- 4. Remove Punctuation ---
    # Replaces special characters with whitespace
    cleaned = PUNCT_PATTERN.sub(" ", cleaned)

    # --- 5. Normalize Network Speeds ---
    # Standardizes "100 m bps" -> "100 mbps", "1 g" -> "1 gbps"
    cleaned = SPEED_PATTERN.sub(
        lambda m: f"{m.group(1)} {'gbps' if (m.group(2) or '').lower()=='g' else 'mbps' if (m.group(2) or '').lower()=='m' else 'mbps'}",
        cleaned
    )

    # --- 6. Final Formatting ---
    # Reduce repeated dots/punctuation (e.g., ".." -> ".")
    cleaned = re.sub(r"[.,;:]{2,}", lambda m: m.group(0)[0], cleaned)
    
    # Collapse multiple spaces into one and trim edges
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # --- 7. Deduplicate Adjacent Tokens ---
    # Fixes stuttering like "cable cable check" -> "cable check"
    tokens = cleaned.split()
    dedup = []
    prev = None
    for t in tokens:
        if t != prev:
            dedup.append(t)
        prev = t

    return " ".join(dedup) if dedup else ""


def clean_text(raw: Any) -> str:
    """Public wrapper for text cleaning."""
    s = _ensure_text(raw)
    return _clean_free_text(s) if s else ""