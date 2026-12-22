"""Exercise the actual exporter with a synthetic fit archive and saved trial split."""
import hashlib
import json
from pathlib import Path

import numpy as np

from motion_primitives.fada import MATCHING_PURSUIT
from scripts.export_fada import export_fada


def test_export_records_alignment_and_crop_distortion(tmp_path):
    collection = tmp_path / "collection"
    collection.mkdir()
    manifest = collection / "manifest.json"
    manifest.write_text(json.dumps(dict(phase_samples=20, joint_names=["a"], units="degrees",
                                        datasets=["synthetic"])))
    run = tmp_path / "run"
    fit = run / "fada/spatiotemporal/f/k01/fit.npz"
    fit.parent.mkdir(parents=True)
    split = run / "split_random_trial.csv"
    split.write_text("trial_id,split\na,discovery\nb,validation\nc,test\n")
    provenance = dict(collection=str(collection), joint_names=["a"], view="all",
                      split_method="random_trial", seed=42,
                      fada=dict(model="spatiotemporal", input_centering="none",
                                algorithm=MATCHING_PURSUIT, pad=10),
                      manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                      split_sha256=hashlib.sha256(split.read_bytes()).hexdigest())
    (run / "provenance.json").write_text(json.dumps(provenance))
    curves = np.zeros((1, 1, 40))
    curves[0, 0, 2:7] = [1, 2, 3, 2, 1]
    np.savez(fit, library_primitive_hat=np.fft.rfft(curves),
             coefficients=np.ones((3, 1)), delays=np.array([[10], [12], [15]]),
             algorithm=MATCHING_PURSUIT, input_centered=False)
    original = fit.read_bytes()
    output = tmp_path / "library"
    export_fada(fit, output, 1.0)
    metadata = json.loads((output / "manifest.json").read_text())
    with np.load(output / "primitives.npz") as payload:
        np.testing.assert_allclose(payload["P01"].ravel().max(), 3)
        np.testing.assert_allclose(payload["time"], np.linspace(0, 1, 20))
    np.testing.assert_allclose(metadata["retained_energy_fraction"], [1.0])
    assert all(x["rmse"] < 1e-12 for x in metadata["crop_reconstruction_distortion"].values())
    assert fit.read_bytes() == original
