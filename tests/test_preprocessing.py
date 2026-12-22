"""Check irregular native timing, exact endpoint separation, and collection identity."""
import json

import numpy as np
import pandas as pd
import pytest

from motion_primitives.preprocessing import endpoint_decomposition, phase_normalize
from motion_primitives.motion_datasets import loadCollections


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
        q = np.arange(6).reshape(1, 3, 2) + index
        h, f = endpoint_decomposition(q)
        np.savez(path / 'phase.npz', q=q, h=h, f=f,
                 movement_ids=[f'{path.name}/s/reach/rep-00'])
    mixed = loadCollections(paths, joint_names=['y', 'x'])
    assert mixed['metadata'].dataset.tolist() == ['A', 'B']
    np.testing.assert_array_equal(mixed['q'][0, 0], [1, 0])
    np.testing.assert_allclose(mixed['q'], mixed['h'] + mixed['f'])
    with pytest.raises(ValueError, match='more than one'):
        loadCollections([paths[0], paths[0]])
    manifest['units'] = 'radians'
    (paths[1] / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Incompatible units'):
        loadCollections(paths)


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
    q[:, 1] += 1
    h, f = endpoint_decomposition(q)
    np.savez(path / 'phase.npz', q=q, h=h, f=f, trial_ids=metadata.trial_id.to_numpy(dtype=str))

    assert len(loadCollections([path], view='all')['q']) == 3
    loaded = loadCollections([path], view='successful')
    assert loaded['metadata'].trial_id.tolist() == ['A/t0', 'A/t2']
    np.testing.assert_array_equal(loaded['q'], q[[0, 2]])
    np.testing.assert_array_equal(loaded['f'], f[[0, 2]])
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
    np.savez(path / 'phase.npz', q=q, h=q, f=np.zeros_like(q), movement_ids=['ReachGrasp/a', 'ReachGrasp/b'])

    loaded = loadCollections([path], view='successful')
    np.testing.assert_array_equal(loaded['q'], q)
    assert loaded['metadata'].trial_id.tolist() == ['ReachGrasp/a', 'ReachGrasp/b']
    np.testing.assert_allclose(loaded['q'], loaded['h'] + loaded['f'])

    with pytest.raises(ValueError, match='view must be'):
        loadCollections([path], view='unknown')
