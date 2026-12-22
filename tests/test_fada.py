"""Numerical checks independent of external movement datasets."""
import numpy as np

from motion_primitives.fada import FADA, MATCHING_PURSUIT, reconstruct, reconstruction_metrics


def test_signed_integer_pursuit_recovers_known_library():
    n, k = 40, 5
    rng = np.random.default_rng(7)
    primitive = np.zeros((2, 2, k+1), dtype=complex)
    primitive[0, 0, 1:] = rng.normal(size=k) + 1j*rng.normal(size=k)
    primitive[1, 1, 1:] = rng.normal(size=k) + 1j*rng.normal(size=k)
    library = {'primitive_hat': primitive}
    model = FADA(n_time=n, k=k, max_delay=20, algorithm=MATCHING_PURSUIT)
    expected_weights = np.array([[1.2, -0.7], [-2., 0.4]])
    expected_delays = np.array([[7, 39], [22, 15]])
    spectra = reconstruct(library, expected_weights, expected_delays, model.omega)
    weights, delays, estimate = model.project(spectra, library)
    np.testing.assert_array_equal(delays, expected_delays)
    np.testing.assert_allclose(weights, expected_weights, atol=1e-12)
    np.testing.assert_allclose(estimate, spectra, atol=1e-12)


def test_metrics_distinguish_between_trial_offsets():
    actual = np.array([[[0.], [2.]], [[10.], [12.]]])
    predicted = actual + 1
    scores = reconstruction_metrics(actual, predicted)
    np.testing.assert_allclose(scores['nmse'], 1/26)
    np.testing.assert_allclose(scores['trial_centered_r2'], 0)
    np.testing.assert_allclose(scores['rmse'], 1)
