#!/usr/bin/env python3
"""
Verify dataset paths and optionally load one sample batch.

Usage:
    python scripts/verify_data.py --config configs/baseline/yolov10n_baseline.yaml
    python scripts/verify_data.py --config configs/baseline/yolov10n_baseline.yaml --load-batch
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.config_loader import find_project_root, load_config, save_config_snapshot
from src.data.dataset_factory import build_dataloaders, verify_dataset_paths
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify dataset configuration and paths")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML config",
    )
    parser.add_argument(
        "--load-batch",
        action="store_true",
        help="Attempt to load one training batch (requires dataset on disk)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = find_project_root(PROJECT_ROOT)
    config = load_config(args.config, project_root=project_root)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config, config.output_dir / "config_snapshot.yaml")

    logger = setup_logger(
        log_file=config.output_dir / "verify_data.log",
        verbose=True,
    )

    set_seed(config.experiment.seed)
    summary = verify_dataset_paths(config)
    logger.info("Dataset verification summary:\n%s", json.dumps(summary, indent=2))

    if not summary["all_exist"]:
        logger.error("One or more dataset paths are missing. See summary above.")
        sys.exit(1)

    logger.info("All configured dataset paths exist.")

    if args.load_batch:
        train_loader, val_loader = build_dataloaders(config)
        batch = next(iter(train_loader))
        logger.info(
            "Loaded train batch: images=%s, num_label_tensors=%d",
            tuple(batch["images"].shape),
            len(batch["labels"]),
        )
        val_batch = next(iter(val_loader))
        logger.info(
            "Loaded val batch: images=%s, num_label_tensors=%d",
            tuple(val_batch["images"].shape),
            len(val_batch["labels"]),
        )


if __name__ == "__main__":
    main()
