# utils/io.py
from __future__ import annotations
import os
import time
import yaml
from dataclasses import dataclass
from typing import Any, Dict

def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def make_run_dir(out_dir: str, run_name: str) -> str:
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(out_dir, f"{run_name}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def save_yaml(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)