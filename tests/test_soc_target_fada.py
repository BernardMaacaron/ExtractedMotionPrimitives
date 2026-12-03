"""Bounded integration checks for the external phase2 ST FADA fitter."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from motion_primitives.fada import FADA, align_primitives, pair_basis, prepare_spectra, reconstruct


path = Path(__file__).resolve().parents[1] / 'scripts/run_fada_soc_targets.py'
spec = importlib.util.spec_from_file_location('run_fada', path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_fourier_projection_and_bounds():
    rng = np.random.default_rng(4)
    library = {'primitive_hat': np.fft.rfft(rng.normal(size=(2, 3, 64)))[..., :7]}
    c = rng.normal(size=(10, 2))
    zero = FADA(64, 6, 0)
    target = reconstruct(library, c, np.zeros_like(c), zero.omega)
    fitted_c, delays, fitted = zero.project(target, library)
    assert np.allclose(fitted_c, c, atol=1e-8)
    assert np.allclose(fitted, target, atol=1e-8)
    assert np.count_nonzero(delays) == 0

    engine = FADA(64, 6, 4, iterations=2, delay_steps=20, power_steps=100, phase_steps=10)
    delays = rng.uniform(-1, 1, size=c.shape)
    target = reconstruct(library, c, delays, engine.omega)
    # Known exact initialization checks the projection contract, not global convergence.
    fitted_c, fitted_delays, fitted = engine.project(target, library, delays=delays, coefficients=c)
    assert np.allclose(fitted, target, atol=1e-8)
    assert np.max(np.abs(fitted_delays)) <= engine.max_delay
    parallel = FADA(64, 6, 4, workers=2, delay_steps=20)
    pc, pd_, pf = parallel.project(target, library, delays=delays, coefficients=c)
    assert np.allclose(pf, fitted) and np.allclose(pc, fitted_c) and np.allclose(pd_, fitted_delays)

    initial = engine.initialize(target, (2,), rng)
    result = engine.fit(target, (2,), restarts=1, initial=initial)
    assert result['library']['primitive_hat'].shape == (2, 3, 7)
    assert np.allclose(np.abs(result['library']['primitive_hat']), initial[3])
    assert np.max(np.abs(result['delays'])) <= engine.max_delay
    fitted = reconstruct(result['library'], result['coefficients'], result['delays'], engine.omega)
    objective = np.mean(np.abs((target - fitted) * engine.weights) ** 2)
    assert np.isfinite(result['history']).all()
    assert np.isclose(result['objective'], objective)


def test_unsupported_legacy_fitting_modes():
    with pytest.raises(ValueError, match='scipy'):
        FADA(32, 4, 2, backend='torch')
    with pytest.raises(NotImplementedError):
        pair_basis({'temporal_hat': np.zeros((2, 5)), 'spatial': np.zeros((2, 3))})
    engine = FADA(32, 4, 2)
    target = np.ones((8, 3, 5), complex)
    with pytest.raises(NotImplementedError):
        engine.initialize(target, (2, 2), np.random.default_rng(1))
    with pytest.raises(NotImplementedError):
        engine.initialize(target, (2,), np.random.default_rng(1), warm={})


def test_grouped_split_spectra_and_alignment():
    rng = np.random.default_rng(3)
    metadata = pd.DataFrame([dict(dataset='synthetic', subject='s', action=a, repetition=r)
                             for a in ('a', 'b', 'c') for r in range(8)])
    duplicated = pd.concat((metadata, metadata), ignore_index=True)
    labels = runner.split_trials(duplicated, seed=42)
    assert np.array_equal(labels[:24], labels[24:])
    assert np.array_equal(labels[:24], runner.split_trials(metadata, seed=42))
    assert set(labels) == {'discovery', 'validation', 'test'}
    for action in metadata.action.unique():
        assert set(labels[:24][metadata.action == action]) == {'discovery', 'validation', 'test'}

    target = rng.normal(size=(24, 32, 3)) + 2.0
    discovery = labels[:24] == 'discovery'
    x, mean, energy = prepare_spectra(target, discovery, 8, max_k=6)
    changed = target.copy()
    changed[~discovery] += 100
    x2, mean2, energy2 = prepare_spectra(changed, discovery, 8, max_k=6)
    assert np.array_equal(mean, np.zeros(3))
    assert np.array_equal(mean, mean2) and np.array_equal(x[discovery], x2[discovery])
    assert np.array_equal(energy, energy2)
    assert np.allclose(x[..., 0].real, target.sum(axis=1))  # DC is preserved.

    primitives = rng.normal(size=(3, 2, 48))
    candidate = -np.roll(primitives[[2, 0, 1]], 3, axis=-1)
    rows, columns, scores, shifts, signs = align_primitives(primitives, candidate, 4)
    assert np.allclose(scores, 1) and np.all(shifts == -3) and np.all(signs == -1)
    assert np.array_equal(columns, [1, 2, 0])


def test_experiment_pipeline(tmp_path):
    rng = np.random.default_rng(2)
    metadata = pd.DataFrame([dict(gain_id=f'{a}-{r}', dataset='synthetic', subject='s', action=a, repetition=r)
                             for a in ('a', 'b', 'c') for r in range(6)])
    metadata['split'] = runner.split_trials(metadata, seed=42)
    target = rng.normal(size=(18, 24, 3))
    discovery = metadata.split.eq('discovery').to_numpy()
    x, mean, _ = prepare_spectra(target, discovery, 6, max_k=5)
    engine = FADA(36, x.shape[-1] - 1, 2, iterations=1, delay_steps=2,
                  power_steps=50, phase_steps=3)
    args = SimpleNamespace(model='st', samples=24, seed=42, st_start=1, st_max=2, search_restarts=1,
                           min_gain=0.005, patience=3, ceiling=0.99,
                           tests=['all'], final_restarts=1, delay_bounds=[0.1, 0.15],
                           stability_splits=[41, 42], stability_seeds=[41, 42])
    output = tmp_path / 'st'
    output.mkdir()
    order, selected = runner.search_orders(args, output, target, metadata, x, mean, engine, 6)
    runner.scientific_tests(args, output, target, metadata, ['a', 'b', 'c'], x, mean,
                            engine, 6, order, selected)
    assert len(pd.read_csv(output / 'loao_actions.csv')) == 3
    assert len(pd.read_csv(output / 'stability.csv')) > 0
    assert len(pd.read_csv(output / 'ablation_trials.csv')) > 0
    assert set(pd.read_csv(output / 'repetition_summary.csv').split) == {'discovery', 'validation', 'test'}
    assert np.count_nonzero(np.load(output / 'delay_0.00_projection.npz')['delays']) == 0

    # Same-rank refinement uses the selected state's fixed magnitudes for one restart.
    refined = runner.fit_checkpoint(output / 'refined.npz', engine, x[discovery], order, 1, 42, selected)
    assert np.allclose(np.abs(refined['library']['primitive_hat']),
                       np.abs(selected['library']['primitive_hat']))
    # A completed fit is reused without optimization.
    engine.fit = lambda *a, **kw: (_ for _ in ()).throw(AssertionError('Recomputed checkpoint'))
    checkpoint = output / f'search_{"_".join(map(str, order))}.npz'
    restored = runner.fit_checkpoint(checkpoint, engine, x[discovery], order, 1, 42)
    assert restored['objective'] == selected['objective']
