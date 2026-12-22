"""Shared preprocessing on the endpoint-inclusive phase grid."""
import numpy as np
import pytest
from motion_primitives.preprocessing import phase_normalize, endpoint_decomposition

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
