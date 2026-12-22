import numpy as np
import pytest

def test_vectorized_riemannian_preprocessing_and_connection():
    pytest.importorskip("rbdl")  # Riemannian package imports its native dynamics backend.
    from scipy.signal import savgol_filter
    from motion_primitives.riemannian.preprocessing import smooth_and_differentiate
    from motion_primitives.riemannian.metric import christoffel_first_kind

    rng = np.random.default_rng(4)
    values = rng.normal(size=(100, 9))
    times = np.arange(100) * 0.01
    smooth, velocity = smooth_and_differentiate(values, times)
    for i in range(9):
        np.testing.assert_allclose(smooth[:, i], savgol_filter(values[:, i], 31, 2), atol=1e-13)
        np.testing.assert_allclose(velocity[:, i], savgol_filter(
            values[:, i], 31, 2, deriv=1, delta=np.median(np.diff(times))), atol=1e-13)

    # G(q) = diag(1 + q**2) has only Gamma[i,i,i] = q[i] in the first-kind connection.
    class DiagonalMetric:
        def grad(self, q):
            derivative = np.zeros((len(q),) * 3)
            indices = np.arange(len(q))
            derivative[indices, indices, indices] = 2 * q
            return derivative

    q = np.array([0.2, -0.3, 0.7])
    expected = np.zeros((3, 3, 3))
    expected[np.arange(3), np.arange(3), np.arange(3)] = q
    np.testing.assert_array_equal(christoffel_first_kind(DiagonalMetric(), q), expected)

