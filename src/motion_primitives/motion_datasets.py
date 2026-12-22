"""Standalone movement loading and physical interpolation, using ARC's dataset interface."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

from motion_primitives.datasets import andy_data, arm_gaze, kit_motions, randg
from motion_primitives.paths import ANDY_DATA_ROOT, ARM_GAZE_ROOT, KIT_MOTIONS_ROOT


DATASET_SPECS = {
    "RandG": {
        "module": randg,
        "default_path": randg.RandG_dir,
        "source_id": "ReachGrasp",
        "joint_names": randg.ARM_HAND_23_JOINT_NAMES,
        "units": "degrees",
        # Original 100 Hz reference: a 0.50 s cubic smoothing window.
        "preprocessing": dict(window_length=51, polyorder=3, noise_threshold=0.5, interpolation="cubic"),
    },
    "KITMotions": {
        "module": kit_motions,
        "default_path": os.fspath(KIT_MOTIONS_ROOT),
        "source_id": "KITMotions",
        "joint_names": kit_motions.KIT_RIGHT_ARM_7_JOINT_NAMES,
        "units": "radians",
        # Same native rate as RandG; express its threshold in radians.
        "preprocessing": dict(window_length=51, polyorder=3, noise_threshold=0.008726646259971648, interpolation="cubic"),
    },
    "AndyData": {
        "module": andy_data,
        "default_path": os.fspath(ANDY_DATA_ROOT),
        "source_id": "AndyData",
        "joint_names": andy_data.ICUB_32_DOF_NAMES,
        "units": "unspecified",
        # 250 Hz: 125 samples span 0.496 s. Units unconfirmed; retain the native numerical tolerance.
        "preprocessing": dict(window_length=125, polyorder=3, noise_threshold=1e-4, interpolation="cubic"),
    },
    "3D-ARM-Gaze": {
        "module": arm_gaze,
        "default_path": os.fspath(ARM_GAZE_ROOT),
        "source_id": "3D-ARM-Gaze",
        "joint_names": arm_gaze.ARM_7_JOINT_NAMES,
        "units": "radians",
        # Irregular timestamps: no sample-index filter or cubic overshoot across gaps.
        "preprocessing": dict(window_length=None, polyorder=3, noise_threshold=0.008726646259971648, interpolation="linear"),
    },
}


def loadMovements(source, subject, task, datasetPath=None):
    """Load extracted movements with native timestamps, joint channels and metadata."""
    spec = DATASET_SPECS[source]
    root = spec["default_path"] if datasetPath is None else datasetPath
    return spec["module"].load_movements(subject, task, root)


def interpolateJoints(time, joints, dt, *, window_length=None, polyorder=3,
                       noise_threshold=None, interpolation="cubic",
                       phase_normalize_duration=None):
    """Clean and resample physical joint trajectories, without target scaling.

    Parameters
    ----------
    time : array_like
        Recorded timestamps in seconds, shape (samples,).
    joints : array_like
        Native joint coordinates, shape (samples, joints).
    dt : float
        Simulation sample interval in seconds.
    window_length : int or None
        Fixed odd Savitzky-Golay window in native samples.
        None disables smoothing. Shorter recordings are not silently refiltered.
    polyorder : int
        Polynomial order of the smoothing filter.
    noise_threshold : float or None
        Peak-to-peak amplitude in native units below which a whole joint
        trajectory is replaced by its mean. None disables suppression.
    interpolation : str
        Interpolation method on the simulation grid.
    phase_normalize_duration : float or None
        Optional duration in seconds; changes timing, not joint coordinates.

    Returns a (time_steps, joints) array on the endpoint-exclusive SOC grid.
    The measured timestamps define the interval; extrapolation is prohibited.
    """
    time = np.asarray(time, dtype=float)
    time = time - time[0]
    joints = np.asarray(joints, dtype=float).copy()

    # Smooth in native sample time, before changing movement duration.
    if window_length is not None:
        joints = savgol_filter(joints, window_length, polyorder, axis=0)

    # Suppress only channels with insignificant variation over the whole movement.
    if noise_threshold is not None:
        quiet = np.ptp(joints, axis=0) < noise_threshold
        joints[:, quiet] = joints[:, quiet].mean(axis=0)

    if phase_normalize_duration is not None:
        if not np.isfinite(phase_normalize_duration) or phase_normalize_duration <= 0:
            raise ValueError("phase_normalize_duration must be finite and positive.")
        time = time / time[-1] * phase_normalize_duration

    sim_time = np.arange(0, time[-1], dt)
    return interp1d(time, joints, kind=interpolation, axis=0,
                    bounds_error=True)(sim_time)


def loadMovement(source, subject, task, repetitionIndex=0, datasetPath=None):
    """Select a zero-based repetition, or the unsplit RandG recording with None."""
    if repetitionIndex is None:
        if source != "RandG":
            raise ValueError(f"{source} does not support unsplit movement targets.")
        root = DATASET_SPECS[source]["default_path"] if datasetPath is None else datasetPath
        return randg.load_arm_joint_data(
            subject, task, dataset_path=root, return_all_joints=True,
            split_repetitions=False, extract_movements=False, verbose=False)
    if repetitionIndex < 0:
        raise IndexError("repetitionIndex must be non-negative.")
    return loadMovements(source, subject, task, datasetPath)[repetitionIndex]


def loadCollections(paths, joint_names=None, view="all"):
    """Read exported movement collections without importing extraction code.

    Each directory contains manifest.json, movements.csv and phase.npz.
    Returns physical trajectories q, endpoint baselines h, residuals f,
    ordered joint names, trial metadata and source manifests. Stored trajectories
    are already processed: no smoothing, suppression or scaling is repeated.
    """
    if view not in ("all", "successful"):
        raise ValueError("view must be 'all' or 'successful'.")

    targets, baselines, residuals, rows, manifests = [], [], [], [], []
    for path in map(Path, paths):
        manifest = json.loads((path / "manifest.json").read_text())
        if joint_names is None:
            joint_names = manifest["joint_names"]
        indices = [manifest["joint_names"].index(name) for name in joint_names]
        if manifests:
            for key in ("units", "coordinates", "phase_samples", "preprocessing"):
                if manifest[key] != manifests[0][key]:
                    raise ValueError(f"Incompatible {key}: {path}")

        metadata = pd.read_csv(path / "movements.csv")
        # Existing exports use either movement_id or trial_id as the row identity.
        if "trial_id" not in metadata:
            metadata["trial_id"] = metadata["movement_id"]
        if "movement_id" not in metadata:
            metadata["movement_id"] = metadata["trial_id"]

        with np.load(path / "phase.npz") as data:
            id_key = "trial_ids" if "trial_ids" in data.files else "movement_ids"
            if metadata["trial_id"].astype(str).tolist() != data[id_key].astype(str).tolist():
                raise ValueError(f"Trial order differs between metadata and arrays: {path}")
            q, h, f = (data[key][..., indices] for key in ("q", "h", "f"))

        if view == "successful" and "success" in metadata:
            selected = metadata["success"].fillna(False).to_numpy(dtype=bool)
            metadata = metadata.loc[selected].reset_index(drop=True)
            q, h, f = q[selected], h[selected], f[selected]

        metadata["collection"] = str(path.resolve())
        rows.append(metadata)
        targets.append(q)
        baselines.append(h)
        residuals.append(f)
        manifests.append(manifest)

    metadata = pd.concat(rows, ignore_index=True)
    if metadata["trial_id"].duplicated().any():
        raise ValueError("A trial occurs in more than one input collection.")
    q = np.concatenate(targets)
    return dict(q=q, h=np.concatenate(baselines), f=np.concatenate(residuals),
                q_start=q[:, 0], q_end=q[:, -1], metadata=metadata,
                joint_names=list(joint_names), manifests=manifests)
