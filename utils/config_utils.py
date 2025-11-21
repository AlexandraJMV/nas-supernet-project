# utils/config_utils.py
import yaml
from pathlib import Path

def load_config(path="configs/default.yaml"):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg
