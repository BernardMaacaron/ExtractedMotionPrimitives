"""Check irregular native timing, exact endpoint separation, and collection identity."""
import json

import numpy as np
import pandas as pd
import pytest

from motion_primitives.preprocessing import endpoint_decomposition, load_collections, phase_normalize


def test_phase_and_endpoint_decomposition():
    time = np.array([5., 6., 9.])
    q = np.array([[0., 2.], [4., 3.], [0., 6.]])
    aligned = phase_normalize(time, q, 5)
    np.testing.assert_allclose(aligned[:, 0], [0, 4, 8 / 3, 4 / 3, 0])
    np.testing.assert_allclose(aligned[:, 1], [2, 3, 4, 5, 6])
    h, f = endpoint_decomposition(aligned[None])
    np.testing.assert_allclose(h + f, aligned[None])
    np.testing.assert_allclose(f[:, [0, -1]], 0)
    np.testing.assert_allclose(f[0, :, 1], 0)
    with pytest.raises(ValueError, match='strictly increasing'):
        phase_normalize([0, 1, 1], q)


def test_mix_compatible_collections(tmp_path):
    paths = [tmp_path / 'A', tmp_path / 'B']
    for index, path in enumerate(paths):
        path.mkdir()
        manifest = dict(joint_names=['x', 'y'], units='degrees', coordinates='same-model',
                        phase_samples=3, preprocessing={'interpolation': 'linear'})
        (path / 'manifest.json').write_text(json.dumps(manifest))
        pd.DataFrame([dict(movement_id=f'{path.name}/s/reach/rep-00', dataset=path.name)]).to_csv(
            path / 'movements.csv', index=False)
        np.savez(path / 'phase.npz', q=np.arange(6).reshape(1, 3, 2) + index,
                 movement_ids=[f'{path.name}/s/reach/rep-00'])
    mixed = load_collections(paths, joint_names=['y', 'x'])
    assert mixed['metadata'].dataset.tolist() == ['A', 'B']
    np.testing.assert_array_equal(mixed['q'][0, 0], [1, 0])
    np.testing.assert_allclose(mixed['q'], mixed['h'] + mixed['f'])
    with pytest.raises(ValueError, match='more than one'):
        load_collections([paths[0], paths[0]])
    manifest['units'] = 'radians'
    (paths[1] / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Incompatible units'):
        load_collections(paths)


def test_successful_trial_selection_from_metadata(tmp_path):
    path = tmp_path / 'A'
    path.mkdir()
    manifest = dict(joint_names=['x'], units='degrees', coordinates='same-model',
                    phase_samples=3, preprocessing={'interpolation': 'linear'})
    (path / 'manifest.json').write_text(json.dumps(manifest))
    metadata = pd.DataFrame([
        dict(trial_id='A/t0', movement_id='A/t0', dataset='A', success=True),
        dict(trial_id='A/t1', movement_id='A/t1', dataset='A', success=False),
        dict(trial_id='A/t2', movement_id='A/t2', dataset='A', success=True),
    ])
    metadata.to_csv(path / 'movements.csv', index=False)
    q = np.arange(9).reshape(3, 3, 1)
    np.savez(path / 'phase.npz', q=q, trial_ids=metadata.trial_id.to_numpy(dtype=str))

    assert len(load_collections([path], view='all')['q']) == 3
    loaded = load_collections([path], view='successful')
    assert loaded['metadata'].trial_id.tolist() == ['A/t0', 'A/t2']
    np.testing.assert_array_equal(loaded['q'], q[[0, 2]])
    np.testing.assert_array_equal(loaded['q_start'], q[[0, 2], 0])
    np.testing.assert_array_equal(loaded['q_end'], q[[0, 2], -1])

def test_successful_view_keeps_collections_without_success_flag(tmp_path):
    path = tmp_path / 'ReachGrasp'
    path.mkdir()
    manifest = dict(joint_names=['x'], units='degrees', coordinates='same-model',
                    phase_samples=3, preprocessing={'interpolation': 'linear'})
    (path / 'manifest.json').write_text(json.dumps(manifest))
    pd.DataFrame([dict(movement_id='ReachGrasp/a'), dict(movement_id='ReachGrasp/b')]).to_csv(
        path / 'movements.csv', index=False)
    q = np.arange(6).reshape(2, 3, 1)
    np.savez(path / 'phase.npz', q=q, movement_ids=['ReachGrasp/a', 'ReachGrasp/b'])

    loaded = load_collections([path], view='successful')
    np.testing.assert_array_equal(loaded['q'], q)
    assert loaded['metadata'].trial_id.tolist() == ['ReachGrasp/a', 'ReachGrasp/b']
    np.testing.assert_allclose(loaded['q'], loaded['h'] + loaded['f'])

    with pytest.raises(ValueError, match='view must be'):
        load_collections([path], view='unknown')


@pytest.mark.parametrize("source", ["RandG", "KITMotions", "AndyData", "3D-ARM-Gaze"])
def test_reference_preprocessing_matches_physical_interpolation(source):
    from scipy.interpolate import interp1d
    from scipy.signal import savgol_filter
    from motion_primitives.preprocessing import PREPROCESSING

    settings = PREPROCESSING[source]
    time = np.linspace(2., 3., 251)
    if source == "3D-ARM-Gaze":
        time = 2. + (time - 2.)**1.4
    q = np.column_stack((np.sin(8 * time),
                         7. + settings["noise_threshold"] * .1 * np.cos(time)))
    original = q.copy()
    smooth = (savgol_filter(q, settings["window_length"], settings["polyorder"], axis=0)
              if settings["window_length"] is not None else q.copy())
    smooth[:, 1] = smooth[:, 1].mean()
    expected = interp1d(time - time[0], smooth, kind=settings["interpolation"], axis=0)(
        np.linspace(0., time[-1] - time[0], 101))
    actual = phase_normalize(time, q, 101, **settings)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(q, original)
    np.testing.assert_allclose(actual[[0, -1]], smooth[[0, -1]])
    h, f = endpoint_decomposition(actual)
    np.testing.assert_allclose(h + f, actual)
    np.testing.assert_allclose(f[[0, -1]], 0.)


@pytest.mark.parametrize("source, cutoff", [("RandG", .5), ("KITMotions", np.deg2rad(.5)), ("3D-ARM-Gaze", np.deg2rad(.5))])
def test_phase_preprocessing_uses_physical_amplitude_cutoff(source, cutoff):
    from motion_primitives.preprocessing import PREPROCESSING

    settings = PREPROCESSING[source]
    assert settings["noise_threshold"] == pytest.approx(cutoff)
    time = np.linspace(0., 1., 251)
    q = np.column_stack((2. + .8 * cutoff * time, 2. + 1.2 * cutoff * time))
    actual = phase_normalize(time, q, 101, **settings)
    np.testing.assert_allclose(actual[:, 0], q[:, 0].mean(), atol=1e-12)
    np.testing.assert_allclose(actual[:, 1], 2. + 1.2 * cutoff * np.linspace(0., 1., 101), atol=1e-12)
