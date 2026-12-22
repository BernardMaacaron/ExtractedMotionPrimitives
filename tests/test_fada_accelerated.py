"""Check accelerated CPU operations against the unchanged FADA reference."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from motion_primitives.fada import FADA, MATCHING_PURSUIT, reconstruct
from motion_primitives.fada_accelerated import AcceleratedFADA, fit_parallel


@pytest.mark.parametrize('batch_size', [1, 7, 64])
def test_batched_pursuit_matches_reference(batch_size):
    rng = np.random.default_rng(4)
    n, k = 80, 8
    library = {'primitive_hat': np.fft.rfft(rng.normal(size=(3, 5, n)))[..., :k+1]}
    ref = FADA(n, k, 20, algorithm=MATCHING_PURSUIT)
    fast = AcceleratedFADA(n, k, 20, algorithm=MATCHING_PURSUIT, batch_size=batch_size)
    coefficients = rng.normal(size=(19, 3))
    delays = rng.integers(0, n, size=(19, 3))
    target = reconstruct(library, coefficients, delays, ref.omega)
    target += 0.01*np.fft.rfft(rng.normal(size=(19, 5, n)))[..., :k+1]
    with threadpool_limits(limits=1):
        c0, t0, y0 = ref.project(target, library)
        c1, t1, y1 = fast.project(target, library)
    np.testing.assert_array_equal(t0, t1)
    np.testing.assert_allclose(c0, c1, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(y0, y1, rtol=1e-11, atol=1e-11)


def test_parallel_restarts_match_serial_accelerated_fit():
    rng = np.random.default_rng(13)
    n, k = 40, 4
    engine = AcceleratedFADA(n, k, 10, algorithm=MATCHING_PURSUIT,
                             iterations=2, power_steps=30, phase_steps=10, batch_size=8)
    x = np.fft.rfft(rng.normal(size=(16, 3, n)))[..., :k+1]
    with threadpool_limits(limits=1):
        expected = engine.fit(x, (2,), restarts=2, seed=42)
    actual = fit_parallel(engine, x, (2,), restarts=2, seed=42, jobs=2, progress=False)
    np.testing.assert_allclose(actual['history'], expected['history'], rtol=1e-9)
    np.testing.assert_allclose(actual['objective'], expected['objective'], rtol=1e-9)
    np.testing.assert_allclose(actual['library']['primitive_hat'],
                               expected['library']['primitive_hat'], rtol=1e-8, atol=1e-9)
    np.testing.assert_array_equal(actual['delays'], expected['delays'])
    np.testing.assert_array_equal(actual['restart_timings'][:, 0], [42, 43])


def test_zero_energy_atoms_do_not_break_batch():
    rng = np.random.default_rng(7)
    library = {'primitive_hat': np.fft.rfft(rng.normal(size=(3, 2, 40)))[..., :5]}
    library['primitive_hat'][1] = 0
    x = np.fft.rfft(rng.normal(size=(5, 2, 40)))[..., :5]
    ref = FADA(40, 4, 10, algorithm=MATCHING_PURSUIT)
    fast = AcceleratedFADA(40, 4, 10, algorithm=MATCHING_PURSUIT, batch_size=3)
    for expected, actual in zip(ref.project(x, library), fast.project(x, library)):
        np.testing.assert_allclose(actual, expected, atol=1e-10)
