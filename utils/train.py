# utils/train.py
from __future__ import annotations
import os
import json
import numpy as np
import torch
import joblib

from utils.data import prepare_data, fit_preprocessors, transform_all, save_preprocessors
from utils.model import BaseDiffusion


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_from_config(cfg: dict, run_dir: str) -> dict:
    set_seed(int(cfg["training"]["seed"]))

    # 1) load + outlier filtering
    pre_train_feats, pre_train_target, inliers = prepare_data(
        cfg["paths"]["train_csv"],
        contamination=float(cfg["preprocess"]["contamination"]),
        target_cols=cfg["preprocess"]["target_cols"],
        feature_cols=cfg["preprocess"]["feature_cols"],
        io_type_read_value=cfg["preprocess"].get("io_type_read_value", "read"),
    )
    train_feats = pre_train_feats[inliers == 1]
    train_target = pre_train_target[inliers == 1]

    # 2) fit scalers on inliers only
    feats_scaler, target_scaler = fit_preprocessors(
        train_feats=train_feats,
        train_target=train_target,
        target_log=bool(cfg["preprocess"].get("target_log", True)),
    )
    save_preprocessors(run_dir, feats_scaler, target_scaler)

    # 3) transform
    train_feats_s, train_target_s = transform_all(feats_scaler, target_scaler, train_feats, train_target)

    # 4) model
    wandb_cfg = cfg.get("wandb", {})
    wandb_project = wandb_cfg.get("project") if wandb_cfg.get("enabled", False) else None

    model = BaseDiffusion(
        num_features=int(cfg["model"]["num_features"]),
        max_period=int(cfg["model"]["max_period"]),
        scheduler_kwargs=cfg["model"].get("scheduler_kwargs", None),
        cond_emb_size=int(cfg["model"]["cond_emb_size"]),
        time_emb_size=int(cfg["model"]["time_emb_size"]),
        body_kwargs=cfg["model"].get("body_kwargs", None),
        wandb_project=wandb_project,
    )

    model.fit(
        X=train_target_s,           # NOTE: X = target (2 dims)
        y=train_feats_s,            # NOTE: y = condition (scaled features)
        epochs=int(cfg["training"]["epochs"]),
        batch_size=int(cfg["training"]["batch_size"]),
        learning_rate=float(cfg["training"]["learning_rate"]),
    )

    # 5) save
    ckpt_path = os.path.join(run_dir, "model.pt")
    torch.save(model.state_dict(), ckpt_path)

    loss_hist = [float(x) for x in model.loss_history]
    with open(os.path.join(run_dir, "loss_history.json"), "w", encoding="utf-8") as f:
        json.dump(loss_hist, f)

    metrics = {
        "last_loss": loss_hist[-1] if loss_hist else None,
        "min_loss": min(loss_hist) if loss_hist else None,
        "min_loss_epoch": int(np.argmin(loss_hist)) if loss_hist else None,
        "ckpt_path": ckpt_path,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics