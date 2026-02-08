# scripts/train.py
from __future__ import annotations
import argparse
import os

from utils.io import load_yaml, make_run_dir, save_yaml
from utils.train import train_from_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to yaml config, e.g. configs/ssd_random.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    run_name = cfg["run"]["name"]
    out_dir = cfg["run"]["out_dir"]
    run_dir = make_run_dir(out_dir, run_name)

    # snapshot config
    save_yaml(cfg, os.path.join(run_dir, "config.yaml"))

    metrics = train_from_config(cfg, run_dir)
    print("Done. Run dir:", run_dir)
    print("Metrics:", metrics)


if __name__ == "__main__":
    main()