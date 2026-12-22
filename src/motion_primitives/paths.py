from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_ROOT = PROJECT_ROOT.parent
REACHGRASP_ROOT = DATASETS_ROOT / 'ReachGrasp'
KIT_MOTIONS_ROOT = DATASETS_ROOT / 'KIT Motions'
ANDY_DATA_ROOT = DATASETS_ROOT / 'AndyData-lab-prescientTeleopICub'
ARM_GAZE_ROOT = DATASETS_ROOT / '3D-ARM-Gaze'


def resolve_dataset_root(dataset_path, default_path):
    """Resolve a dataset directory, preserving an explicit path override."""
    root = Path(dataset_path or default_path).expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    return root
