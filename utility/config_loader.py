
# Imports
import yaml
import os
from pathlib import Path

# Function to load settings from settings.yaml
def load_config(filename="settings.yaml"):
    """
    Loads a YAML configuration file from the 'configs' directory.
    Returns: dict
    """
    # 1. Get the directory of the current script (utils/)
    current_dir = Path(__file__).resolve().parent
    
    # 2. Go up one level to project root, then down into configs/
    project_root = current_dir.parent
    config_path = project_root / "configs" / filename

    # 3. Load and return the dictionary
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
            return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    except yaml.YAMLError as exc:
        raise ValueError(f"Error parsing YAML file: {exc}")