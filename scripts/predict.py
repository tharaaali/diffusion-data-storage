# scripts/predict.py
# to run " python -m scripts.predict --config configs/ssd_random.yaml --run_dir results/ssd_random_YYYYMMDD-HHMMSS --n 2000
from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd
import torch
import joblib

from utils.io import load_yaml
from utils.model import BaseDiffusion
from utils.data import prepare_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_dir", required=True, help="results/<run_name_timestamp>")
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    feats_scaler = joblib.load(os.path.join(args.run_dir, "feats_scaler.joblib"))
    target_scaler = joblib.load(os.path.join(args.run_dir, "target_scaler.joblib"))

    # load test features
    test_feats, test_target, _ = prepare_data(
        cfg["paths"]["test_csv"],
        contamination=float(cfg["preprocess"]["contamination"]),
        target_cols=cfg["preprocess"]["target_cols"],
        feature_cols=cfg["preprocess"]["feature_cols"],
        io_type_read_value=cfg["preprocess"].get("io_type_read_value", "read"),
    )

    # pick n conditions (or use all)
    n = min(args.n, test_feats.shape[0])
    cond = feats_scaler.transform(test_feats[:n])

    model = BaseDiffusion(
        num_features=int(cfg["model"]["num_features"]),
        max_period=int(cfg["model"]["max_period"]),
        scheduler_kwargs=cfg["model"].get("scheduler_kwargs", None),
        cond_emb_size=int(cfg["model"]["cond_emb_size"]),
        time_emb_size=int(cfg["model"]["time_emb_size"]),
        body_kwargs=cfg["model"].get("body_kwargs", None),
    )
    state = torch.load(os.path.join(args.run_dir, "model.pt"), map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        samples_scaled = model.sample(torch.tensor(cond, dtype=torch.float32), show_progress=True).cpu().numpy()

    # inverse transform targets back to original scale
    samples = target_scaler.inverse_transform(samples_scaled)

    out_path = os.path.join(args.run_dir, "predictions.csv")
    pd.DataFrame(samples, columns=cfg["preprocess"]["target_cols"]).to_csv(out_path, index=False)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()