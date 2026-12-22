"""ReachGrasp Vicon recordings and movement repetitions."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from reachgrasp.data_loading import (
    get_arm_joints,
    get_available_subjects as reachgrasp_get_available_subjects,
    get_available_tasks as reachgrasp_get_available_tasks,
    get_hand_joints,
    get_joint_groups,
    get_task_time_cuts,
    load_joint_angles_with_labels,
    load_time_cuts,
)
from motion_primitives.paths import REACHGRASP_ROOT, resolve_dataset_root


ARM_REGION_NAMES = ("Thorax_Left", "Thorax_Right", "Shoulder", "Elbow", "Wrist")
ARM_7_JOINT_NAMES = (
    "RShoulder_X",
    "RShoulder_Y",
    "RShoulder_Z",
    "RElbow_X",
    "RWrist_X",
    "RWrist_Y",
    "RWrist_Z",
)
RIGHT_ARM_9_JOINT_NAMES = (
    "RShoulder_X", "RShoulder_Y", "RShoulder_Z",
    "RElbow_X", "RElbow_Y", "RElbow_Z",
    "RWrist_X", "RWrist_Y", "RWrist_Z",
)
HAND_16_JOINT_NAMES = tuple(get_hand_joints())
ARM_HAND_23_JOINT_NAMES = ARM_7_JOINT_NAMES + HAND_16_JOINT_NAMES


def _default_randg_root() -> Path:
    """Resolve the environment override or conventional ReachGrasp data directory."""
    environment_path = os.getenv("ARC_IIT_RANDG_DIR")
    if environment_path:
        return Path(environment_path).expanduser().resolve()
    return REACHGRASP_ROOT.resolve()


RandG_dir = os.fspath(_default_randg_root())


def get_available_subjects(dataset_path: str | os.PathLike[str] | None = None) -> list[str]:
    """List subjects using the original ReachGrasp dataset index."""
    dataset_root = resolve_dataset_root(dataset_path, RandG_dir)
    return reachgrasp_get_available_subjects(base_path=os.fspath(dataset_root))


def get_available_tasks(
    subject: str, dataset_path: str | os.PathLike[str] | None = None,
    *, modality: str = "motion",
) -> list[str]:
    """List tasks for the requested subject and recording modality."""
    dataset_root = resolve_dataset_root(dataset_path, RandG_dir)
    return reachgrasp_get_available_tasks(
        str(subject), modality=modality, base_path=os.fspath(dataset_root))


def get_repetition_count(
    subject: str, task: str, dataset_path: str | os.PathLike[str] | None = None,
    extract_movements: bool = True,
) -> int:
    """Count repetitions from the recorded segmentation time cuts."""
    dataset_root = resolve_dataset_root(dataset_path, RandG_dir)
    time_cuts = get_task_time_cuts(
        load_time_cuts(os.fspath(dataset_root)), str(subject), str(task))
    if not time_cuts:
        raise KeyError(f"No time cuts found for {subject} {task}.")
    if len(time_cuts) % 2:
        raise ValueError(f"Expected paired time cuts for {subject} {task}, got {len(time_cuts)} values.")
    task_periods = len(time_cuts) // 2
    return task_periods - 1 if extract_movements else task_periods


@lru_cache(maxsize=16)
def _load_arm_joint_data_cached(
    subject: str, task: str, dataset_root_str: str, return_all_joints: bool,
    split_repetitions: bool, extract_movements: bool,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]] | list[tuple[np.ndarray, pd.DataFrame, dict[str, Any]]]:
    """Cache Vicon joint trajectories and their metadata for repeated training loads."""
    result = load_joint_angles_with_labels(
        subject, task, acquisition="vicon", base_path=dataset_root_str,
        split_repetitions=split_repetitions, extract_movements=extract_movements,
        clamp_near_zero=False, verbose=False)
    joint_groups = get_joint_groups()

    if return_all_joints:
        selected_regions = list(joint_groups)
        selected_groups = joint_groups
        selected_joint_names = None
    else:
        selected_regions = list(ARM_REGION_NAMES)
        selected_groups = {region: joint_groups[region] for region in selected_regions}
        selected_joint_names = get_arm_joints()

    def with_metadata(time_values, joint_angles_full):
        joint_angles = (joint_angles_full if selected_joint_names is None
                        else joint_angles_full[selected_joint_names])
        return time_values, joint_angles, {
            "groups": selected_groups,
            "regions": selected_regions,
            "sampling_rate": 100,
            "n_joints": len(joint_angles.columns),
            "duration": float(time_values[-1]) if len(time_values) > 0 else 0.0,
            "subject": subject,
            "task": task,
            "dataset_path": dataset_root_str,
        }

    if isinstance(result, list):
        return [with_metadata(time, joints) for time, joints in result]
    return with_metadata(*result)


def load_arm_joint_data(
    subject: str, task: str, dataset_path: str | os.PathLike[str] | None = None,
    return_all_joints: bool = False, split_repetitions: bool = True,
    extract_movements: bool = True, verbose: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]] | list[tuple[np.ndarray, pd.DataFrame, dict[str, Any]]]:
    """Load Vicon arm trajectories and attach the metadata used by SOC."""
    dataset_root = resolve_dataset_root(dataset_path, RandG_dir)
    result = _load_arm_joint_data_cached(
        str(subject), str(task), os.fspath(dataset_root), bool(return_all_joints),
        bool(split_repetitions), bool(extract_movements))
    if split_repetitions and not isinstance(result, list):
        raise RuntimeError(f"Could not split repetitions for {subject} {task}.")
    if verbose and isinstance(result, list):
        period_type = "movements" if extract_movements else "task execution periods"
        print(f"Split data into {len(result)} {period_type}")
    return result


def load_movements(subject, task, dataset_path=None):
    """Load extracted Vicon movements with all recorded joint channels."""
    return load_arm_joint_data(subject, task, dataset_path, return_all_joints=True,
                               split_repetitions=True, extract_movements=True, verbose=False)
