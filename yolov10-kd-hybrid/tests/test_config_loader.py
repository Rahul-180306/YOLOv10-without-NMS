"""
Config loader tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config.config_loader import (
    find_project_root,
    load_config,
    load_dataset_config,
    validate_config,
)


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent.parent)


def test_find_project_root():
    root = find_project_root(PROJECT_ROOT)
    assert (root / "pyproject.toml").exists()
    assert (root / "README.md").exists()


def test_load_baseline_config():
    config_path = PROJECT_ROOT / "configs" / "baseline" / "yolov10n_baseline.yaml"
    config = load_config(config_path, project_root=PROJECT_ROOT)

    assert config.experiment.name == "yolov10n_baseline"
    assert config.experiment.mode == "baseline"
    assert config.model.student.architecture == "yolov10n.pt"
    assert config.model.teacher is None
    assert config.dataset.name == "coco"
    assert config.dataset.is_coco is True
    assert config.dataset.nc == 80
    assert config.hybrid.enabled is False
    assert config.distillation.enabled is False
    assert config.training.batch_size == 16


def test_load_kd_config():
    config_path = PROJECT_ROOT / "configs" / "distillation" / "yolov10n_kd_hybrid.yaml"
    config = load_config(config_path, project_root=PROJECT_ROOT)

    assert config.experiment.mode == "hybrid_kd"
    assert config.hybrid.enabled is True
    assert config.distillation.enabled is True
    assert config.model.teacher is not None
    assert config.model.teacher.architecture == "yolov10l.pt"
    assert config.distillation.alpha == 0.5
    assert config.distillation.feature_layers == ["P3", "P4", "P5"]


def test_load_dataset_config_coco():
    dataset_yaml = PROJECT_ROOT / "configs" / "dataset" / "coco.yaml"
    dataset = load_dataset_config(dataset_yaml, PROJECT_ROOT)

    assert dataset.name == "coco"
    assert dataset.nc == 80
    assert dataset.is_coco is True
    assert dataset.train.name == "train2017"
    assert dataset.val_annotations.name == "instances_val2017.json"


def test_config_path_resolution():
    config = load_config(
        PROJECT_ROOT / "configs" / "baseline" / "yolov10n_baseline.yaml",
        project_root=PROJECT_ROOT,
    )
    assert config.experiment.output_dir.is_absolute()
    assert config.dataset.path.is_absolute()
    assert str(config.project_root) == str(PROJECT_ROOT)


def test_invalid_mode_raises():
    config = load_config(
        PROJECT_ROOT / "configs" / "baseline" / "yolov10n_baseline.yaml",
        project_root=PROJECT_ROOT,
    )
    config.experiment.mode = "invalid_mode"
    with pytest.raises(ValueError, match="Invalid experiment.mode"):
        validate_config(config)


def test_hybrid_kd_requires_teacher():
    config = load_config(
        PROJECT_ROOT / "configs" / "distillation" / "yolov10n_kd_hybrid.yaml",
        project_root=PROJECT_ROOT,
    )
    config.model.teacher = None
    with pytest.raises(ValueError, match="requires model.teacher"):
        validate_config(config)
