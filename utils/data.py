# utils/data.py
from __future__ import annotations
from functools import reduce
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd

from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
import joblib


def prepare_data(
    data_path: str,
    contamination: float,
    target_cols: list[str],
    feature_cols: list[str],
    io_type_read_value: str = "read",
    **read_csv_options: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reads CSV, builds feature matrix, target matrix and outlier mask (inliers=1, outliers=-1).
    Outliers are detected per unique feature-group (same as your notebook).
    """
    detector = EllipticEnvelope(contamination=contamination)

    data = pd.read_csv(data_path, **read_csv_options)
    data_target = data[target_cols].copy()

    feats_df = data[feature_cols].copy()
    if "io_type" in feats_df.columns:
        feats_df["io_type"] = data["io_type"].apply(lambda x: int(x == io_type_read_value))

    inliers = pd.Series(None, index=data.index, dtype="Float64")

    # Per unique feature combination
    for _, row in feats_df.drop_duplicates().iterrows():
        mask = reduce(lambda a, b: a & b, [(feats_df[col] == row[col]) for col in row.keys()])
        tmp_target = data_target[mask]
        inliers.loc[tmp_target.index] = detector.fit_predict(tmp_target)

    return feats_df.to_numpy(), data_target.to_numpy(), inliers.to_numpy(dtype=np.int32)


def build_target_scaler(target_log: bool = True) -> Pipeline:
    """
    If target_log=True: apply log then standardize.
    WARNING: requires positive targets (iops, lat should be > 0). If not, disable or shift.
    """
    steps = []
    if target_log:
        steps.append(("log", FunctionTransformer(np.log, inverse_func=np.exp)))
    steps.append(("std", StandardScaler()))
    return Pipeline(steps=steps)


def fit_preprocessors(
    train_feats: np.ndarray,
    train_target: np.ndarray,
    target_log: bool,
) -> Tuple[StandardScaler, Pipeline]:
    feats_scaler = StandardScaler()
    target_scaler = build_target_scaler(target_log=target_log)

    feats_scaler.fit(train_feats)
    target_scaler.fit(train_target)

    return feats_scaler, target_scaler


def transform_all(
    feats_scaler: StandardScaler,
    target_scaler: Pipeline,
    feats: np.ndarray,
    target: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    return feats_scaler.transform(feats), target_scaler.transform(target)


def save_preprocessors(run_dir: str, feats_scaler: StandardScaler, target_scaler: Pipeline) -> None:
    joblib.dump(feats_scaler, f"{run_dir}/feats_scaler.joblib")
    joblib.dump(target_scaler, f"{run_dir}/target_scaler.joblib")