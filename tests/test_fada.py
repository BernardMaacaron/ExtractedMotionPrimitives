"""Numerical checks independent of external movement datasets."""
import numpy as np

from motion_primitives.fada import (FADA, MATCHING_PURSUIT, reconstruct, reconstruction_metrics,
                                    align_primitive_window, crop_reconstruction_error)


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



def test_alignment_preserves_mixture_and_compensates_delays():
    n, pad = 40, 10
    curves = np.zeros((2, 2, n))
    curves[0, 0, 2:7] = [1, 2, 3, 2, 1]
    curves[1, 1, 32:37] = [-1, -2, -3, -2, -1]
    spectrum = np.fft.rfft(curves, axis=-1)
    omega = 2*np.pi*np.arange(spectrum.shape[-1])/n
    coefficients = np.array([[1., -2.], [-0.5, 1.]])
    delays = np.array([[12, 7], [8, 39]])
    aligned, adjusted, shifts, retained = align_primitive_window(spectrum, delays, n, pad)
    before = reconstruct({"primitive_hat": spectrum}, coefficients, delays, omega)
    after = reconstruct({"primitive_hat": aligned}, coefficients, adjusted, omega)
    np.testing.assert_allclose(after, before, atol=1e-12)
    np.testing.assert_allclose(retained, 1)
    np.testing.assert_array_equal(adjusted, (delays-shifts) % n)
    error, _ = crop_reconstruction_error(aligned, coefficients, adjusted, n, pad)
    np.testing.assert_allclose(error, 0, atol=1e-22)


def test_crop_error_is_measured_without_refitting():
    n, pad = 40, 10
    # A constant primitive cannot be localized by shifting.
    spectrum = np.fft.rfft(np.ones((1, 1, n)), axis=-1)
    coefficients, delays = np.array([[2.]]), np.array([[10]])
    aligned, adjusted, shifts, retained = align_primitive_window(spectrum, delays, n, pad)
    np.testing.assert_allclose(retained, 0.5)
    np.testing.assert_array_equal(shifts, [0])
    error, energy = crop_reconstruction_error(aligned, coefficients, adjusted, n, pad)
    np.testing.assert_allclose(error, [40.])
    np.testing.assert_allclose(energy, [80.])
