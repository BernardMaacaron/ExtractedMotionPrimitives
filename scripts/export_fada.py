"""Turn one saved spatiotemporal FADA fit into an ARC movement library."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from motion_primitives.paths import PROJECT_ROOT


def export_fada(fit_path, output, duration_s):
    """Export physical primitive curves, not trial-weighted reconstructions or SOC-scaled targets."""
    fit_path, output = Path(fit_path).resolve(), Path(output)
    if not re.fullmatch(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", output.name):
        raise ValueError("Use letters, digits and single hyphens for the library ID.")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Specify a positive finite playback duration in seconds.")
    if not fit_path.match("fada/spatiotemporal/[qf]/k*/fit.npz"):
        raise ValueError("Expected a spatiotemporal FADA q or f fit, not a stability run.")

    run = fit_path.parents[4]
    provenance = json.loads((run / "provenance.json").read_text())
    settings = provenance["fada"]
    collection = Path(provenance["collection"])
    manifest = collection / "manifest.json"
    split = run / f"split_{provenance['split_method']}.csv"
    hashes = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest()}
    for key, digest in hashes.items():
        if key in provenance and provenance[key] != digest:
            raise ValueError(f"Discovery input changed: {key}")

    source = json.loads(manifest.read_text())
    joints = provenance["joint_names"]
    samples, pad = source["phase_samples"], settings["pad"]
    count = int(fit_path.parent.name[1:])
    if (settings["model"] != "spatiotemporal" or settings["input_centering"] != "none"
            or not set(joints).issubset(source["joint_names"]) or len(set(joints)) != len(joints)):
        raise ValueError("Expected uncentered spatiotemporal primitives in the recorded coordinates.")
    with np.load(fit_path) as fit:
        if bool(fit["input_centered"]) or str(fit["algorithm"]) != settings["algorithm"]:
            raise ValueError("FADA fit does not match its discovery provenance.")
        spectrum = fit["library_primitive_hat"]
    n = samples + 2 * pad
    if (spectrum.ndim != 3 or spectrum.shape[:2] != (count, len(joints))
            or not 0 < spectrum.shape[2] <= n // 2 + 1 or not np.isfinite(spectrum).all()):
        raise ValueError(f"Invalid primitive spectra: {spectrum.shape}")

    # Undo the fitted padding before assigning a physical playback clock.
    curves = np.fft.irfft(spectrum, n=n)[..., pad:pad + samples].transpose(0, 2, 1)
    time = np.linspace(0, duration_s, samples)
    tasks = [f"P{i:02d}" for i in range(1, count + 1)]
    output.mkdir(parents=True, exist_ok=False)
    payload = output / "primitives.npz"
    np.savez_compressed(payload, time=time, **dict(zip(tasks, curves)))
    metadata = dict(library_id=output.name, tasks=tasks, joint_names=joints, units=source["units"],
                    duration_s=duration_s, method="FADA", representation=fit_path.parents[1].name,
                    collection=collection.name, datasets=source["datasets"], view=provenance["view"],
                    split_method=provenance["split_method"], seed=provenance["seed"], settings=settings,
                    fit_sha256=hashlib.sha256(fit_path.read_bytes()).hexdigest(),
                    primitives_sha256=hashlib.sha256(payload.read_bytes()).hexdigest(), **hashes)
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--library-id", required=True)
    parser.add_argument("--duration-s", type=float, required=True)
    args = parser.parse_args()
    export_fada(args.fit, PROJECT_ROOT / "datasets" / args.library_id, args.duration_s)
