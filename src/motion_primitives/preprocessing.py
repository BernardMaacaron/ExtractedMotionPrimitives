"""Phase interpolation and endpoint decomposition in physical units."""
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

# Match SOCnet's DATASET_SPECS in native units and samples.
# Suppress peak-to-peak excursions below 0.5 degrees in known angular units.
# AndyData retains its numerical tolerance until its CSV units are confirmed.
PREPROCESSING = {
    "RandG": dict(window_length=51, polyorder=3, noise_threshold=0.5, interpolation="cubic"),
    "KITMotions": dict(window_length=51, polyorder=3, noise_threshold=0.008726646259971648, interpolation="cubic"),
    "AndyData": dict(window_length=125, polyorder=3, noise_threshold=1e-4, interpolation="cubic"),
    "3D-ARM-Gaze": dict(window_length=None, polyorder=3, noise_threshold=0.008726646259971648, interpolation="linear"),
}


def preprocess_joints(q, *, window_length=None, polyorder=3, noise_threshold=None):
    """Smooth native samples and replace whole quiet channels with their means."""
    q = np.asarray(q, dtype=float).copy()
    if window_length is not None:
        q = savgol_filter(q, window_length, polyorder, axis=0)
    if noise_threshold is not None:
        quiet = np.ptp(q, axis=0) < noise_threshold
        q[:, quiet] = q[:, quiet].mean(axis=0)
    return q



def phase_normalize(time, q, samples=200, *, window_length=None, polyorder=3,
                    noise_threshold=None, interpolation='linear'):
    """Endpoint-inclusive phase grid; optional physical preprocessing before interpolation."""
    time, q = np.asarray(time, dtype=float), np.asarray(q, dtype=float)
    if time.ndim != 1 or q.ndim != 2 or len(time) != len(q) or len(time) < 2:
        raise ValueError('Expected time (T,) and q (T,D), with T >= 2.')
    if not np.isfinite(time).all() or not np.isfinite(q).all() or np.any(np.diff(time) <= 0):
        raise ValueError('Trajectories must be finite and time strictly increasing.')
    if samples < 2:
        raise ValueError('At least two phase samples are required.')
    q = preprocess_joints(q, window_length=window_length, polyorder=polyorder,
                          noise_threshold=noise_threshold)
    phase = (time - time[0]) / (time[-1] - time[0])
    grid = np.linspace(0, 1, samples)
    if interpolation == 'linear':
        return np.column_stack([np.interp(grid, phase, joint) for joint in q.T])
    return interp1d(phase, q, kind=interpolation, axis=0, bounds_error=True)(grid)


def endpoint_decomposition(q):
    """Return h and f for q (..., time, joint) = h + f, with f zero at both endpoints."""
    phase = np.linspace(0, 1, q.shape[-2])[:, None]
    h = q[..., :1, :] + phase * (q[..., -1:, :] - q[..., :1, :])
    return h, q - h
