# Imports
import pandas as pd 
from utility.config_loader import load_config

# Get CONSTANTS from yaml
config = load_config()

training_data_path = config.get("TRAINING_DATA_PATH"," ")

unseen_data_path = config.get("UNSEEN_DATA_PATH"," ")


def load_training_data() -> pd.DataFrame:
    return pd.read_excel(training_data_path)
    

def load_unseen_data() -> pd.DataFrame:
    return pd.read_excel(unseen_data_path)