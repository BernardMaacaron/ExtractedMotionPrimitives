"""Andy prescient-teleoperation dataset loading helpers used by SOC training code."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from motion_primitives.paths import ANDY_DATA_ROOT, resolve_dataset_root


ANDY_SUBJECT = "iCub"
ANDY_SAMPLING_RATE = 250
ICUB_32_DOF_NAMES = tuple(f"iCub_DOF_{index:02d}" for index in range(32))
ICUB_POSITION_NAMES = (
    "waist_z", "right_hand_x", "right_hand_y", "right_hand_z",
    "left_hand_x", "left_hand_y", "left_hand_z")
ICUB_CENTER_OF_MASS_NAMES = ("center_of_mass_x", "center_of_mass_y", "center_of_mass_z")
_MODALITIES = {
    "joints": ("", ICUB_32_DOF_NAMES),
    "positions": ("p", ICUB_POSITION_NAMES),
    "center_of_mass": ("c", ICUB_CENTER_OF_MASS_NAMES),
}


def get_available_subjects(dataset_path: str | os.PathLike[str] | None = None) -> list[str]:
    """Return the single robot subject represented in the Andy dataset."""
    resolve_dataset_root(dataset_path, ANDY_DATA_ROOT)
    return [ANDY_SUBJECT]


def get_available_tasks(
    subject: str, dataset_path: str | os.PathLike[str] | None = None,
) -> list[str]:
    """List the goal, obstacle and named multi-task recordings for the robot."""
    if subject != ANDY_SUBJECT:
        raise KeyError(f"Unknown Andy dataset subject: {subject}")
    dataset_root = resolve_dataset_root(dataset_path, ANDY_DATA_ROOT)
    multiple_tasks = dataset_root / "datasetMultipleTasks"
    return ["Goals", "Obstacles", *sorted(path.name for path in multiple_tasks.iterdir() if path.is_dir())]


def _task_directory(dataset_root: Path, task: str) -> Path:
    """Resolve a task name to its directory of recorded trials."""
    if task in ("Goals", "Obstacles"):
        task_dir = dataset_root / f"dataset{task}"
    else:
        task_dir = dataset_root / "datasetMultipleTasks" / task
    if not task_dir.is_dir():
        raise KeyError(f"Unknown Andy dataset task: {task}")
    return task_dir


def _joint_trial_paths(dataset_root: Path, task: str) -> list[Path]:
    """List joint CSV trials in numerical repetition order, excluding position files."""
    task_dir = _task_directory(dataset_root, task)
    return sorted(
        (path for path in task_dir.glob("*.csv") if path.stem.isdigit()),
        key=lambda path: int(path.stem))


def get_repetition_count(
    subject: str, task: str, dataset_path: str | os.PathLike[str] | None = None,
) -> int:
    """Count recorded joint trajectories for the selected subject and task."""
    if subject != ANDY_SUBJECT:
        raise KeyError(f"Unknown Andy dataset subject: {subject}")
    return len(_joint_trial_paths(resolve_dataset_root(dataset_path, ANDY_DATA_ROOT), task))


def load_movements(
    subject: str, task: str, dataset_path: str | os.PathLike[str] | None = None,
    *, modality: str = "joints",
) -> list[tuple[np.ndarray, pd.DataFrame, dict[str, Any]]]:
    """Load the dataset's already-segmented CSV movement trials."""
    if subject != ANDY_SUBJECT:
        raise KeyError(f"Unknown Andy dataset subject: {subject}")
    prefix, column_names = _MODALITIES[modality]
    dataset_root = resolve_dataset_root(dataset_path, ANDY_DATA_ROOT)
    joint_paths = _joint_trial_paths(dataset_root, task)
    repetitions = []
    for joint_path in joint_paths:
        path = joint_path.with_name(f"{prefix}{joint_path.name}")
        trajectory = pd.read_csv(path, header=None, names=column_names)
        time_values = np.arange(len(trajectory), dtype=float) / ANDY_SAMPLING_RATE
        repetitions.append((time_values, trajectory, {
            "sampling_rate": ANDY_SAMPLING_RATE,
            "n_joints": len(trajectory.columns),
            "duration": float(time_values[-1]),
            "subject": subject,
            "task": task,
            "dataset_path": os.fspath(dataset_root),
            "source_file": os.fspath(path),
            "repetition": int(joint_path.stem),
            "modality": modality,
            "units": "unspecified",
        }))
    return repetitions
