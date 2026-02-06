import numpy as np
import pandas as pd
import regex as re
from typing import Any, Dict, List, Optional, Union
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import text
from sklearn.feature_extraction.text import TfidfVectorizer

# Local Imports
from utility.config_loader import load_config
from utility.text_cleaning import (
    _clean_free_text, 
    _ensure_text, 
    _normalize_na, 
    _to_bool
)
from utility.utils_predictor import parse_uptime_to_minutes

# =============================================================================
# 1. CONFIGURATION & CONSTANTS
# =============================================================================
config = load_config()

# Numeric Thresholds
LOW_UPTIME_THRESHOLD_MINUTES = config.get("LOW_UPTIME_THRESHOLD_MINUTES", 1440)

# Topology & Network Patterns
TOPOLOGY_LIST = config.get("TOPOLOGY_ORDER", ["MDF", "IDF-A", "IDF-B", "IDF-C", "IDF-D"])
# Escape special chars to prevent regex errors
topology_pattern = "|".join(re.escape(item) for item in TOPOLOGY_LIST)
SWITCHES_PATTERN = re.compile(topology_pattern, re.IGNORECASE)

SPEED_PATTERN = re.compile(
    config.get("SPEED_PATTERN", r"(\d+(?:\.\d+)?)\s*(g|m)?\s*?bps"), 
    re.IGNORECASE
)

# Command Categorization
COMMAND_GROUPS = config.get("COMMAND_GROUPS", {})
COMPILED_COMMAND_GROUPS: Dict[str, List[re.Pattern]] = {
    category: [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for category, patterns in COMMAND_GROUPS.items()
}

# Stop Words
CUSTOM_STOP_WORDS_LIST = config.get("CUSTOM_STOP_WORDS", [])
FINAL_STOP_WORDS = list(text.ENGLISH_STOP_WORDS.union(CUSTOM_STOP_WORDS_LIST))

# Extraction Patterns (Vendor, Action, etc.)
EXTRACT_PATTERNS = config.get("EXTRACTION_PATTERNS", {})

VENDOR_STR = EXTRACT_PATTERNS.get("VENDOR_ENGAGED", "")
VENDOR_ENGAGED_PATTERN = re.compile(VENDOR_STR, re.IGNORECASE) if VENDOR_STR else None

ACTION_STR = EXTRACT_PATTERNS.get("ACTION_TAKEN", "")
ACTION_RE = re.compile(ACTION_STR, re.IGNORECASE | re.DOTALL) if ACTION_STR else None

ACTION_SYNONYMS = config.get("ACTION_SYNONYMS", {})

# Keyword Lists & Overrides
KEYWORD_LIST = config.get("KEYWORD_LIST", [])
if KEYWORD_LIST:
    pattern_str = r"\b(" + "|".join(re.escape(k) for k in KEYWORD_LIST) + r")\b"
    KEYWORD_PATTERN = re.compile(pattern_str, re.IGNORECASE)
else:
    KEYWORD_PATTERN = None

ENV_POWER_KEYWORDS = config.get("OVERRIDE_FLAGS", {}).get("ENV_POWER", [])
PHYSICAL_KEYWORDS = config.get("OVERRIDE_FLAGS", {}).get("PHYSICAL", [])

NO_NEEDED_PATTERNS_LIST = config.get("NO_NEEDED_PATTERNS", [])
if NO_NEEDED_PATTERNS_LIST:
    no_needed_str = r"|".join(NO_NEEDED_PATTERNS_LIST)
    NO_NEEDED_PATTERNS = re.compile(no_needed_str, flags=re.IGNORECASE)
else:
    NO_NEEDED_PATTERNS = None


# =============================================================================
# 2. BASIC FEATURE EXTRACTION HELPER FUNCTIONS
# =============================================================================

def _extract_vendor_info(text: str) -> Optional[str]:
    if not VENDOR_ENGAGED_PATTERN or not text:
        return None

    match = VENDOR_ENGAGED_PATTERN.search(text)
    if match:
        # Group 1 is the status (Yes/No)
        return match.group(1).strip().lower()
        
    return None


def _extract_action(text: str) -> Optional[str]:
    if not ACTION_RE or not text:
        return None
        
    m = ACTION_RE.search(text)
    return m.group(1).strip() if m else None


def _extract_speeds(text: str) -> Optional[List[float]]:
    if not SPEED_PATTERN or not text:
        return None
    
    speeds = []
    for m in SPEED_PATTERN.finditer(text):
        val = float(m.group(1))
        unit = (m.group(2) or "m").lower()
        speeds.append(val * (1000.0 if unit == "g" else 1.0))
    return speeds


def _normalize_action(action: str) -> Optional[str]:
    if not ACTION_SYNONYMS or not action:
        return None
    
    v = _normalize_na(action)
    if v is None: 
        return None
        
    v_low = v.lower().strip().strip(". ")
    return ACTION_SYNONYMS.get(v_low, re.sub(r"[^a-z0-9]+", "_", v_low).strip("_"))


def get_stop_words():
    return FINAL_STOP_WORDS


# =============================================================================
# 3. MATRIX GENERATION
# =============================================================================

def compute_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds the numeric feature matrix.
    Includes: Override Flags, Keyword Flags, Speed Data.
    """
    n = len(df)
    
    def _safe_str(s): 
        return "" if pd.isna(s) else str(s)

    vend_eng = df.get("external_vendor_engaged")
    max_speed = df.get("max_speed_mbps")
    speeds = df.get("speeds_mbps")
    comb = df.get("combined_text", pd.Series([""] * n))
    comb_str = comb.astype(str).str.lower()
    missing_notes = df.get("missing_notes", pd.Series([0] * n))

    # Construct numeric columns
    features = pd.DataFrame({
        "missing_notes": missing_notes.astype(int),
        "external_vendor_engaged_num": pd.Series([
            -1 if (x is None or (isinstance(x, float) and np.isnan(x))) else int(x) 
            for x in (vend_eng if vend_eng is not None else [None] * n)
        ]),
        "max_speed_mbps": pd.Series([
            0.0 if pd.isna(x) else float(x) 
            for x in (max_speed if max_speed is not None else [0.0] * n)
        ]),
        "speed_tokens_count": pd.Series([
            0 if (x is None or (isinstance(x, float) and np.isnan(x))) else len(x) 
            for x in (speeds if speeds is not None else [None] * n)
        ]),
        "numeric_token_count": pd.Series([
            len(re.findall(r"\b\d+(?:\.\d+)?\b", _safe_str(x))) 
            for x in comb
        ]),
    })

    # --- Override Flags ---
    env_pattern = "|".join(ENV_POWER_KEYWORDS)
    features["flag_env_power_issue"] = comb_str.str.contains(env_pattern, regex=True).astype(int)
    
    phys_pattern = "|".join(PHYSICAL_KEYWORDS)
    features["flag_physical_cabling"] = comb_str.str.contains(phys_pattern, regex=True).astype(int)
    
    has_switch = comb_str.str.contains("switch", regex=False)
    has_power = features["flag_env_power_issue"].astype(bool)
    features["interact_switch_plus_power"] = (has_switch & has_power).astype(int)

    # --- Keyword Flags ---
    for kw in KEYWORD_LIST:
        col_name = f"kw_{kw.replace(' ', '_')}"
        features[col_name] = comb_str.str.contains(re.escape(kw), regex=True).astype(int)

    return features


def _make_feature_matrix(text_series, numeric_df, fit_tfidf=True, max_features=1500, vectorizer=None):
    """
    Creates the final sparse matrix for training or prediction.
    """
    
    # --- SAFETY FIX: Force text to be strings ---
    text_series = text_series.fillna("").astype(str)
    
    # Handle TF-IDF Logic
    if fit_tfidf:
        # TRAINING MODE: Create a new learner
        print("    [TF-IDF] Learning vocabulary from scratch...")
        tfidf_used = TfidfVectorizer(
            stop_words=CUSTOM_STOP_WORDS_LIST, 
            max_features=max_features,
            ngram_range=(1, 2)
        )
        X_text = tfidf_used.fit_transform(text_series)
    else:
        # PREDICTION/VIZ MODE: Use the existing learner
        if vectorizer is None:
            raise ValueError("You must provide a 'vectorizer' object when fit_tfidf=False!")
        
        print("    [TF-IDF] Transforming using existing vocabulary...")
        tfidf_used = vectorizer
        X_text = tfidf_used.transform(text_series)

    # Combine Text + Numbers
    X_numeric = csr_matrix(numeric_df.values)
    X_combined = hstack([X_numeric, X_text])
    
    return X_combined, tfidf_used


# =============================================================================
# 4. PREPROCESSING WRAPPERS
# =============================================================================

def preprocess_case_with_short_desc_and_resolution(short_description: Any, resolution_notes: Any) -> Dict[str, Any]:
    short_desc_text = _ensure_text(short_description)
    notes_text = _ensure_text(resolution_notes)

    yn = _extract_vendor_info(notes_text)
    action_raw = _extract_action(notes_text)

    features = {
        "external_vendor_engaged": _to_bool(yn),
        "action_taken": _normalize_action(action_raw)
    }

    speeds_mbps = _extract_speeds(notes_text)
    if speeds_mbps:
        features["speeds_mbps"] = speeds_mbps
        features["max_speed_mbps"] = max(speeds_mbps)

    cleaned_short_desc = _clean_free_text(short_desc_text) or ""
    cleaned_notes = _clean_free_text(notes_text) or ""
    combined = (cleaned_short_desc + " " + cleaned_notes).strip()
    
    features["combined_text"] = re.sub(r"\s+", " ", combined)
    features["cleaned_short_description"] = cleaned_short_desc
    features["cleaned_resolution_notes"] = cleaned_notes

    return features


def preprocess_new_data(new_data: pd.DataFrame, artifacts: Dict[str, Any]):
    """Prepare new data for prediction (matches training pipeline)."""
    short_desc_col = artifacts.get("short_desc_col", "Short description")
    notes_col = artifacts.get("notes_col", "Resolution notes")
    
    if short_desc_col not in new_data.columns: new_data[short_desc_col] = ""
    if notes_col not in new_data.columns: new_data[notes_col] = ""

    # --- 1. CRITICAL SAFETY FIX: Force String Type ---
    new_data[short_desc_col] = new_data[short_desc_col].fillna("").astype(str)
    new_data[notes_col] = new_data[notes_col].fillna("").astype(str)

    # 2. Text Preprocessing
    features_df = new_data.apply(
        lambda row: preprocess_case_with_short_desc_and_resolution(
            row.get(short_desc_col), 
            row.get(notes_col)
        ), 
        axis=1
    ).pipe(pd.json_normalize)
    
    new_data = pd.concat([new_data.reset_index(drop=True), features_df.reset_index(drop=True)], axis=1)

    # 3. Missing Notes Flag
    null_vals = {"", "on hold—no resolution notes", "n/a", "na", "nan"}
    new_data["missing_notes"] = new_data[notes_col].apply(
        lambda x: 1 if pd.isna(x) or str(x).strip().lower() in null_vals else 0
    )

    # 4. Numeric Features
    numeric_df_new = compute_numeric_features(new_data)
    
    # Align columns (Fill missing numeric cols with 0)
    expected_cols = artifacts["numeric_feature_names"]
    for c in expected_cols:
        if c not in numeric_df_new.columns: 
            numeric_df_new[c] = 0
    numeric_df_new = numeric_df_new[expected_cols]

    # 5. Feature Matrix (Transform Only)
    X_features_new, _ = _make_feature_matrix(
        new_data["combined_text"],
        numeric_df_new,
        fit_tfidf=False,
        vectorizer=artifacts["tfidf"]
    )
    
    return new_data, X_features_new


# =============================================================================
# 5. ADVANCED LOG PARSING (WORK NOTES)
# =============================================================================

def extract_worknote_blocks(text: str) -> List[Dict[str, Any]]:
    """
    Finds blocks starting with lines like: YYYY-MM-DD HH:MM:SS - <Author> (Work notes)
    Returns: list of {timestamp, author, block}
    """
    pattern = re.compile(
        r'(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) - (?P<author>.+?) \(Work notes\)',
        re.MULTILINE
    )
    matches = list(pattern.finditer(text))
    blocks: List[Dict[str, Any]] = []
    
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        blk = text[start:end].strip()
        blocks.append({"timestamp": m.group("timestamp"), "author": m.group("author"), "block": blk})

    if not blocks and text.strip():
        # If the notes don't have labeled headers, treat all as one block
        blocks = [{"timestamp": None, "author": None, "block": text.strip()}]

    return blocks


def infer_switches_from_hostname(hostname: str) -> str:
    """Map hostname to a switch label based on SWITCHES_PATTERN and common logic."""
    hn = (hostname or '').upper()

    # Direct contains (MDF/IDF-A/... exact tokens) via regex
    for site in TOPOLOGY_LIST:
        if site in hn:
            return site

    # Common IDF patterns: IDF_A, IDF-A, IDF B, etc.
    m = re.search(r'\bIDF[-_\s]?([A-D])\b', hn)
    if m:
        candidate = f'IDF-{m.group(1)}'
        return candidate if candidate in TOPOLOGY_LIST else 'UNKNOWN'

    # MDF or CORE fallback
    if 'MDF' in hn or 'CORE' in hn:
        return 'MDF'

    return 'UNKNOWN'


def extract_commands_with_output(block_text: str) -> List[Dict[str, str]]:
    """
    Finds occurrences of '<hostname># <command>' and captures text until next prompt.
    Returns: list of {hostname, site, command, output}
    """
    prompt_re = re.compile(r'^([A-Za-z0-9._:-]+)#\s*(.+)$', re.MULTILINE)
    results: List[Dict[str, str]] = []
    matches = list(prompt_re.finditer(block_text))

    for i, m in enumerate(matches):
        hostname = m.group(1).strip()
        command = m.group(2).strip()
        site = infer_switches_from_hostname(hostname)
        start_out = m.end()
        end_out = matches[i + 1].start() if i + 1 < len(matches) else len(block_text)
        output = block_text[start_out:end_out].strip('')
        results.append({"hostname": hostname, "site": site, "command": command, "output": output})

    return results


def parse_all_commands(raw_text: str) -> List[Dict[str, str]]:
    """Splits raw notes into blocks, extracts commands + outputs for all blocks."""
    all_cmds: List[Dict[str, str]] = []
    for blk in extract_worknote_blocks(raw_text):
        all_cmds.extend(extract_commands_with_output(blk['block']))
    return all_cmds


def categorize_command(cmd: str) -> Optional[str]:
    """Return category name for a command string, or None if no match."""
    for category, patterns in COMPILED_COMMAND_GROUPS.items():
        if any(p.search(cmd) for p in patterns):
            return category
    return None


def aggregate_site_outputs(commands: List[Dict]) -> Dict:
    """
    Returns a dict: site -> {vsf_outputs, psu_mcu_outputs, poe_logs, temperature_outputs}
    """
    data: Dict[str, Dict[str, List[str]]] = dict(lambda: {
        'vsf_outputs': [],
        'psu_mcu_outputs': [],
        'poe_logs': [],
        'temperature_outputs': [],
    })

    for c in commands:
        site = c['site']
        cmd = c['command']
        out = c['output']
        category = categorize_command(cmd)
        if category:
            data[site][category].append(out)

    return data


# =============================================================================
# 6. METRIC EXTRACTION FROM RAW OUTPUTS
# =============================================================================

def extract_vsf_uptimes_from_text(text: str) -> List[int]:
    up_strs = re.findall(r'Uptime\s*:\s*([^\n]+)', text)
    uptimes = [parse_uptime_to_minutes(s) for s in up_strs]
    return [u for u in uptimes if u is not None]


def extract_psu_mcu_metrics(text: str) -> Dict[str, Any]:
    input_faults = len(re.findall(r'\bInput fault\b', text, flags=re.IGNORECASE))
    voltages = [float(v) for v in re.findall(r'Input Voltage:\s*([\d.]+)\s*Volts', text)]
    v_min = min(voltages) if voltages else np.nan
    v_last = voltages[-1] if voltages else np.nan
    
    return {
        'psu_input_fault_events': int(input_faults),
        'psu_input_voltage_min': v_min,
        'psu_input_voltage_last': v_last,
    }


def extract_poe_metrics(text: str) -> Dict[str, int]:
    deliveries = re.findall(r'Powered device power delivery on interface\s+(\S+)', text)
    unique_ports = set(deliveries)
    return {
        'poe_power_delivery_events': int(len(deliveries)),
        'poe_unique_ports': int(len(unique_ports)),
    }


def extract_temperature_metrics(text: str) -> Dict[str, float]:
    temps = [float(x) for x in re.findall(r'\b(\d{1,3}\.\d{1,2})\s*C\b', text)]
    max_temp = max(temps) if temps else np.nan
    
    asic_temps = [float(x) for x in re.findall(
        r'Switch-ASIC-(?:Internal|Remote)\s+\w+\s+(\d{1,3}\.\d{1,2})\s*C', text)
    ]
    asic_max = max(asic_temps) if asic_temps else np.nan
    
    return {
        'max_temp_c': max_temp,
        'asic_max_temp_c': asic_max,
    }


def build_vsf_uptime_features_from_outputs(outputs: List[str], low_thresh_min: int = LOW_UPTIME_THRESHOLD_MINUTES) -> Dict:
    uptimes: List[int] = []
    for txt in outputs:
        uptimes.extend(extract_vsf_uptimes_from_text(txt))

    if not uptimes:
        return {
            'members_count': 0,
            'min_uptime_min': np.nan,
            'max_uptime_min': np.nan,
            'uptime_std': np.nan,
            'members_with_low_uptime_24h': 0,
            'any_members_rebooted_24h': 0,
            'all_members_rebooted_24h': 0,
        }

    arr = np.array(uptimes, dtype=float)
    low = arr < low_thresh_min

    return {
        'members_count': int(len(arr)),
        'min_uptime_min': int(np.nanmin(arr)),
        'max_uptime_min': int(np.nanmax(arr)),
        'uptime_std': float(np.nanstd(arr)),
        'members_with_low_uptime_24h': int(np.sum(low)),
        'any_members_rebooted_24h': int(np.any(low)),
        'all_members_rebooted_24h': int(np.all(low)),
    }


def build_psu_features_from_outputs(outputs: List[str]) -> Dict:
    if not outputs:
        return {
            'psu_input_fault_events': 0,
            'psu_input_voltage_min': np.nan,
            'psu_input_voltage_last': np.nan,
        }
    merged = ''.join(outputs)
    return extract_psu_mcu_metrics(merged)


def build_poe_features_from_outputs(outputs: List[str]) -> Dict:
    if not outputs:
        return {
            'poe_power_delivery_events': 0,
            'poe_unique_ports': 0,
        }
    merged = ''.join(outputs)
    return extract_poe_metrics(merged)


def build_temp_features_from_outputs(outputs: List[str]) -> Dict:
    if not outputs:
        return {
            'max_temp_c': np.nan,
            'asic_max_temp_c': np.nan,
        }
    merged = ''.join(outputs)
    return extract_temperature_metrics(merged)


# =============================================================================
# 7. MAIN FEATURE VECTOR BUILDER
# =============================================================================

def build_feature_vector_from_work_notes(raw_text: str) -> pd.Series:
    """
    Processes one raw work-notes string -> a flat vector with symmetric
    columns for each site (MDF/IDFs), plus global metrics.
    """
    commands = parse_all_commands(raw_text)
    site_data = aggregate_site_outputs(commands)

    # Initialize per-site features with defaults (ensure symmetric columns)
    # Using 'SWITCHES_PATTERN' logic indirectly via TOPOLOGY_LIST iteration
    site_features: Dict[str, Dict[str, Any]] = {
        site: {
            'members_count': 0,
            'min_uptime_min': np.nan,
            'max_uptime_min': np.nan,
            'uptime_std': np.nan,
            'members_with_low_uptime_24h': 0,
            'any_members_rebooted_24h': 0,
            'all_members_rebooted_24h': 0,
            'psu_input_fault_events': 0,
            'psu_input_voltage_min': np.nan,
            'psu_input_voltage_last': np.nan,
            'poe_power_delivery_events': 0,
            'poe_unique_ports': 0,
            'max_temp_c': np.nan,
            'asic_max_temp_c': np.nan,
        } for site in TOPOLOGY_LIST
    }

    # Fill from parsed outputs
    for site, buckets in site_data.items():
        if site not in site_features:
            # Unknown/extra sites not listed in Topology are ignored (keeps symmetry)
            continue

        vsf = build_vsf_uptime_features_from_outputs(buckets['vsf_outputs'])
        psu = build_psu_features_from_outputs(buckets['psu_mcu_outputs'])
        poe = build_poe_features_from_outputs(buckets['poe_logs'])
        tmp = build_temp_features_from_outputs(buckets['temperature_outputs'])

        site_features[site].update(vsf)
        site_features[site].update(psu)
        site_features[site].update(poe)
        site_features[site].update(tmp)

    # Flatten to a single dictionary
    feat: Dict[str, Any] = {}

    # Per-site columns
    for site in TOPOLOGY_LIST:
        slug = site.lower().replace('-', '_')
        for k, v in site_features[site].items():
            feat[f'{slug}_{k}'] = v

    # ---------------------------
    # Global chain/outage metrics
    # ---------------------------

    # How many sites show any member rebooted <24h?
    low_flags = [site_features[s]['any_members_rebooted_24h'] for s in TOPOLOGY_LIST if s in site_features]
    feat['sites_with_any_reboot_24h_count'] = int(sum(low_flags))

    # Longest consecutive chain from MDF with any reboot <24h
    chain_len = 0
    for s in TOPOLOGY_LIST:
        if s not in site_features:
            break
        if site_features[s]['any_members_rebooted_24h']:
            chain_len += 1
        else:
            break
    feat['consecutive_chain_from_mdf_24h'] = int(chain_len)

    # ---------------------------
    # Unified Power Event Scoring
    # ---------------------------

    score = 0

    # Localized reboot (exactly one site with recent reboot)
    if feat['sites_with_any_reboot_24h_count'] == 1:
        score += 4

    # Members with low uptime (<24h) on each site
    for site in TOPOLOGY_LIST:
        slug = site.lower().replace('-', '_')
        score += 2 * int(feat[f'{slug}_members_with_low_uptime_24h'])

    # PSU Input Faults
    for site in TOPOLOGY_LIST:
        slug = site.lower().replace('-', '_')
        score += 3 * int(feat[f'{slug}_psu_input_fault_events'])

    # PoE re-delivery bursts (normalize by 20 events)
    for site in TOPOLOGY_LIST:
        slug = site.lower().replace('-', '_')
        poe_burst = int(feat[f'{slug}_poe_power_delivery_events']) // 20
        score += poe_burst

    # If only the first hop (MDF) did NOT reboot, but the first IDF did (chain=1)
    if feat['consecutive_chain_from_mdf_24h'] == 1:
        score += 2

    feat['power_event_score'] = int(score)
    feat['is_power_event'] = int(score > 0)

    # Optional: binary any recent reboot anywhere
    feat['any_site_any_members_rebooted_24h'] = int(feat['sites_with_any_reboot_24h_count'] > 0)

    return pd.Series(feat)