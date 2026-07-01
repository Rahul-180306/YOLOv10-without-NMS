"""
Configuration loader for experiment YAML files.

Loads experiment configs, merges dataset YAML, validates schema,
and resolves relative paths against the project root.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


class ExperimentMode(str, Enum):
    """Supported training experiment modes."""

    BASELINE = "baseline"
    HYBRID = "hybrid"
    HYBRID_KD = "hybrid_kd"


VALID_MODES = {m.value for m in ExperimentMode}


@dataclass
class ExperimentConfig:
    """Top-level experiment metadata."""

    name: str
    mode: str
    seed: int
    output_dir: Path


@dataclass
class ModelSpec:
    """Single model specification (student or teacher)."""

    architecture: str
    num_classes: int
    pretrained: bool = True
    freeze: bool = False


@dataclass
class ModelConfig:
    """Student and optional teacher model configs."""

    student: ModelSpec
    teacher: Optional[ModelSpec] = None


@dataclass
class DataConfigRef:
    """Reference to an external dataset YAML file."""

    config: Path


@dataclass
class DatasetConfig:
    """Fully resolved dataset configuration."""

    name: str
    task: str
    nc: int
    path: Path
    train: Path
    val: Path
    test: Path
    train_annotations: Optional[Path]
    val_annotations: Optional[Path]
    names: Dict[int, str]
    config_path: Path

    @property
    def is_coco(self) -> bool:
        """True when COCO JSON annotations are configured."""
        return self.train_annotations is not None and self.val_annotations is not None

    @property
    def is_yolo_format(self) -> bool:
        """True when using YOLO txt label directories."""
        return not self.is_coco

    def to_ultralytics_dict(self) -> Dict[str, Any]:
        """Export dataset metadata in Ultralytics-compatible format."""
        return {
            "path": str(self.path),
            "train": str(self.train.relative_to(self.path)),
            "val": str(self.val.relative_to(self.path)),
            "test": str(self.test.relative_to(self.path)),
            "nc": self.nc,
            "names": self.names,
        }


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    epochs: int
    batch_size: int
    imgsz: int
    workers: int
    optimizer: str
    lr0: float
    lrf: float
    weight_decay: float
    warmup_epochs: int
    amp: bool
    distributed: bool
    device: Union[int, str]


@dataclass
class HybridConfig:
    """Hybrid One-to-Many / One-to-One supervision settings."""

    enabled: bool
    o2m_weight: float
    o2o_weight: float


@dataclass
class DistillationConfig:
    """Knowledge distillation loss settings."""

    enabled: bool
    alpha: float = 0.0
    beta: float = 0.0
    gamma: float = 0.0
    temperature: float = 4.0
    feature_layers: List[str] = field(default_factory=lambda: ["P3", "P4", "P5"])
    feature_loss: str = "mse"
    layer_weights: Dict[str, float] = field(default_factory=dict)
    warmup_epochs: int = 0
    bbox_loss: str = "giou"


@dataclass
class ValidationConfig:
    """Validation settings."""

    interval: int
    conf_threshold: float
    iou_threshold: float


@dataclass
class CheckpointConfig:
    """Checkpoint saving settings."""

    save_period: int = 10
    save_best: bool = True
    save_last: bool = True


@dataclass
class LoggingConfig:
    """Logging and TensorBoard settings."""

    tensorboard: bool
    log_interval: int
    verbose: bool


@dataclass
class Config:
    """Root configuration object passed through the training pipeline."""

    experiment: ExperimentConfig
    model: ModelConfig
    data: DataConfigRef
    dataset: DatasetConfig
    training: TrainingConfig
    hybrid: HybridConfig
    distillation: DistillationConfig
    validation: ValidationConfig
    checkpoint: CheckpointConfig
    logging: LoggingConfig
    project_root: Path
    config_path: Path

    @property
    def mode(self) -> str:
        return self.experiment.mode

    @property
    def output_dir(self) -> Path:
        return self.experiment.output_dir

    @property
    def log_dir(self) -> Path:
        return self.output_dir / "logs"

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def tensorboard_dir(self) -> Path:
        return self.output_dir / "tensorboard"


def find_project_root(start: Optional[Path] = None) -> Path:
    """
    Walk upward from *start* to locate the project root.

    The root is identified by the presence of ``pyproject.toml`` or ``README.md``.
    """
    current = (start or Path.cwd()).resolve()
    markers = ("pyproject.toml", "README.md")
    for path in (current, *current.parents):
        if any((path / marker).exists() for marker in markers):
            return path
    return current


def _resolve_path(value: Union[str, Path, None], base: Path) -> Optional[Path]:
    """Resolve *value* to an absolute path relative to *base*."""
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (base / path).resolve()


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def _parse_names(raw_names: Any) -> Dict[int, str]:
    """Normalize class names to ``{index: name}`` regardless of YAML layout."""
    if raw_names is None:
        return {}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    raise ValueError(f"Unsupported names format: {type(raw_names)}")


def load_dataset_config(dataset_yaml: Path, project_root: Path) -> DatasetConfig:
    """Load and resolve a dataset YAML file."""
    raw = _load_yaml(dataset_yaml)
    dataset_root = _resolve_path(raw.get("path"), project_root)
    if dataset_root is None:
        raise ValueError(f"Dataset 'path' is required in {dataset_yaml}")

    def split_path(key: str) -> Path:
        rel = raw.get(key)
        if rel is None:
            raise ValueError(f"Dataset key '{key}' is required in {dataset_yaml}")
        return _resolve_path(rel, dataset_root)

    names = _parse_names(raw.get("names"))
    nc = int(raw.get("nc", len(names) or 0))
    if nc <= 0:
        raise ValueError(f"Dataset must define nc > 0: {dataset_yaml}")
    if names and len(names) != nc:
        raise ValueError(
            f"Dataset nc={nc} does not match number of class names ({len(names)}) "
            f"in {dataset_yaml}"
        )

    return DatasetConfig(
        name=str(raw.get("name", dataset_yaml.stem)),
        task=str(raw.get("task", "detect")),
        nc=nc,
        path=dataset_root,
        train=split_path("train"),
        val=split_path("val"),
        test=split_path("test"),
        train_annotations=_resolve_path(raw.get("train_annotations"), dataset_root),
        val_annotations=_resolve_path(raw.get("val_annotations"), dataset_root),
        names=names,
        config_path=dataset_yaml.resolve(),
    )


def _parse_model_spec(raw: Dict[str, Any]) -> ModelSpec:
    """Parse a student/teacher model block."""
    return ModelSpec(
        architecture=str(raw["architecture"]),
        num_classes=int(raw.get("num_classes", 80)),
        pretrained=bool(raw.get("pretrained", True)),
        freeze=bool(raw.get("freeze", False)),
    )


def _parse_distillation(raw: Dict[str, Any]) -> DistillationConfig:
    """Parse distillation config with defaults for disabled mode."""
    enabled = bool(raw.get("enabled", False))
    layer_weights = raw.get("layer_weights") or {}
    return DistillationConfig(
        enabled=enabled,
        alpha=float(raw.get("alpha", 0.0)),
        beta=float(raw.get("beta", 0.0)),
        gamma=float(raw.get("gamma", 0.0)),
        temperature=float(raw.get("temperature", 4.0)),
        feature_layers=list(raw.get("feature_layers", ["P3", "P4", "P5"])),
        feature_loss=str(raw.get("feature_loss", "mse")),
        layer_weights={str(k): float(v) for k, v in layer_weights.items()},
        warmup_epochs=int(raw.get("warmup_epochs", 0)),
        bbox_loss=str(raw.get("bbox_loss", "giou")),
    )


def validate_config(config: Config) -> None:
    """
    Validate cross-field consistency.

    Raises:
        ValueError: If configuration is inconsistent or invalid.
    """
    mode = config.experiment.mode
    if mode not in VALID_MODES:
        raise ValueError(
            f"Invalid experiment.mode '{mode}'. Expected one of: {sorted(VALID_MODES)}"
        )

    if mode == ExperimentMode.HYBRID.value and not config.hybrid.enabled:
        raise ValueError("experiment.mode is 'hybrid' but hybrid.enabled is false")

    if mode == ExperimentMode.HYBRID_KD.value:
        if not config.hybrid.enabled:
            raise ValueError("experiment.mode is 'hybrid_kd' but hybrid.enabled is false")
        if not config.distillation.enabled:
            raise ValueError("experiment.mode is 'hybrid_kd' but distillation.enabled is false")
        if config.model.teacher is None:
            raise ValueError("experiment.mode is 'hybrid_kd' requires model.teacher")

    if config.distillation.enabled and config.model.teacher is None:
        raise ValueError("distillation.enabled requires model.teacher")

    if config.model.student.num_classes != config.dataset.nc:
        raise ValueError(
            "model.student.num_classes "
            f"({config.model.student.num_classes}) must match dataset.nc ({config.dataset.nc})"
        )

    if config.training.batch_size <= 0:
        raise ValueError("training.batch_size must be positive")

    if config.training.imgsz <= 0:
        raise ValueError("training.imgsz must be positive")


def load_config(
    config_path: Union[str, Path],
    project_root: Optional[Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Config:
    """
    Load an experiment YAML, merge dataset config, and return a ``Config`` object.

    Args:
        config_path: Path to experiment YAML (e.g. configs/baseline/yolov10n_baseline.yaml).
        project_root: Project root for resolving relative paths. Auto-detected if omitted.
        overrides: Optional nested dict of values to merge into the raw experiment YAML.

    Returns:
        Fully resolved and validated ``Config`` instance.
    """
    project_root = (project_root or find_project_root()).resolve()
    config_path = _resolve_path(config_path, project_root)
    raw = _load_yaml(config_path)

    if overrides:
        merged = copy.deepcopy(raw)
        _deep_update(merged, overrides)
        raw = merged

    experiment_raw = raw.get("experiment", {})
    model_raw = raw.get("model", {})
    data_raw = raw.get("data", {})
    training_raw = raw.get("training", {})
    hybrid_raw = raw.get("hybrid", {})
    distillation_raw = raw.get("distillation", {})
    validation_raw = raw.get("validation", {})
    checkpoint_raw = raw.get("checkpoint", {})
    logging_raw = raw.get("logging", {})

    dataset_yaml = _resolve_path(data_raw.get("config"), project_root)
    if dataset_yaml is None:
        raise ValueError("'data.config' must point to a dataset YAML file")

    dataset = load_dataset_config(dataset_yaml, project_root)

    teacher_raw = model_raw.get("teacher")
    teacher = _parse_model_spec(teacher_raw) if teacher_raw else None

    experiment = ExperimentConfig(
        name=str(experiment_raw.get("name", config_path.stem)),
        mode=str(experiment_raw.get("mode", ExperimentMode.BASELINE.value)),
        seed=int(experiment_raw.get("seed", 42)),
        output_dir=_resolve_path(
            experiment_raw.get("output_dir", f"outputs/{config_path.stem}"),
            project_root,
        ),
    )

    config = Config(
        experiment=experiment,
        model=ModelConfig(
            student=_parse_model_spec(model_raw.get("student", {})),
            teacher=teacher,
        ),
        data=DataConfigRef(config=dataset_yaml),
        dataset=dataset,
        training=TrainingConfig(
            epochs=int(training_raw.get("epochs", 300)),
            batch_size=int(training_raw.get("batch_size", 16)),
            imgsz=int(training_raw.get("imgsz", 640)),
            workers=int(training_raw.get("workers", 8)),
            optimizer=str(training_raw.get("optimizer", "AdamW")),
            lr0=float(training_raw.get("lr0", 0.001)),
            lrf=float(training_raw.get("lrf", 0.01)),
            weight_decay=float(training_raw.get("weight_decay", 0.0005)),
            warmup_epochs=int(training_raw.get("warmup_epochs", 3)),
            amp=bool(training_raw.get("amp", True)),
            distributed=bool(training_raw.get("distributed", False)),
            device=training_raw.get("device", 0),
        ),
        hybrid=HybridConfig(
            enabled=bool(hybrid_raw.get("enabled", False)),
            o2m_weight=float(hybrid_raw.get("o2m_weight", 1.0)),
            o2o_weight=float(hybrid_raw.get("o2o_weight", 1.0)),
        ),
        distillation=_parse_distillation(distillation_raw),
        validation=ValidationConfig(
            interval=int(validation_raw.get("interval", 1)),
            conf_threshold=float(validation_raw.get("conf_threshold", 0.001)),
            iou_threshold=float(validation_raw.get("iou_threshold", 0.7)),
        ),
        checkpoint=CheckpointConfig(
            save_period=int(checkpoint_raw.get("save_period", 10)),
            save_best=bool(checkpoint_raw.get("save_best", True)),
            save_last=bool(checkpoint_raw.get("save_last", True)),
        ),
        logging=LoggingConfig(
            tensorboard=bool(logging_raw.get("tensorboard", True)),
            log_interval=int(logging_raw.get("log_interval", 50)),
            verbose=bool(logging_raw.get("verbose", True)),
        ),
        project_root=project_root,
        config_path=config_path,
    )

    validate_config(config)
    return config


def _deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> None:
    """Recursively merge *overrides* into *base* in place."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


def save_config_snapshot(config: Config, destination: Path) -> None:
    """Save a resolved copy of the experiment config for reproducibility."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "experiment": {
            "name": config.experiment.name,
            "mode": config.experiment.mode,
            "seed": config.experiment.seed,
            "output_dir": str(config.experiment.output_dir),
        },
        "model": {
            "student": {
                "architecture": config.model.student.architecture,
                "num_classes": config.model.student.num_classes,
                "pretrained": config.model.student.pretrained,
            },
            "teacher": (
                {
                    "architecture": config.model.teacher.architecture,
                    "num_classes": config.model.teacher.num_classes,
                    "pretrained": config.model.teacher.pretrained,
                    "freeze": config.model.teacher.freeze,
                }
                if config.model.teacher
                else None
            ),
        },
        "data": {"config": str(config.data.config)},
        "dataset": {
            "name": config.dataset.name,
            "path": str(config.dataset.path),
            "nc": config.dataset.nc,
            "is_coco": config.dataset.is_coco,
        },
        "training": config.training.__dict__.copy(),
        "hybrid": config.hybrid.__dict__.copy(),
        "distillation": config.distillation.__dict__.copy(),
    }
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(snapshot, handle, sort_keys=False)
