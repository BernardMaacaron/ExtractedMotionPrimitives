"""CPU acceleration of the existing signed integer matching-pursuit FADA.

Keep the original NMF, SciPy phase solver, restart seeds, stopping rule and
least-squares coefficient estimator. Batch trial correlations and residual
updates, and run independent restarts in separate processes.
"""
from time import perf_counter

import numpy as np
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from motion_primitives.fada import FADA, MATCHING_PURSUIT, pair_basis, reconstruct


class AcceleratedFADA(FADA):
    def project(self, target, library, delays=None, coefficients=None):
        """Same pursuit as FADA.project, vectorized over independent trials."""
        if self.algorithm != MATCHING_PURSUIT:
            raise ValueError("Accelerated projection supports integer matching pursuit only")
        x = self._validate(target)
        primitive = pair_basis(library)
        p = len(primitive)
        norms = np.sqrt(np.sum(np.abs(primitive * self.weights) ** 2, axis=(1, 2))
                        / self.n_time)
        conjugate = primitive.conj()
        phase = np.exp(-1j * np.arange(self.n_time)[:, None] * self.omega)
        all_weights = np.empty((len(x), p))
        all_delays = np.zeros((len(x), p), dtype=int)

        for start in range(0, len(x), self.batch_size):
            sl = slice(start, start + self.batch_size)
            batch = x[sl]
            residual = batch.copy()
            rows = np.arange(len(batch))
            available = np.broadcast_to(norms > 0, (len(batch), p)).copy()
            tau = all_delays[sl]

            for _ in range(np.count_nonzero(norms > 0)):
                cross = np.einsum('bmf,pmf->bpf', residual, conjugate)
                corr = np.fft.irfft(cross, n=self.n_time, axis=-1)
                scores = np.full_like(corr, -np.inf)
                np.divide(np.abs(corr), norms[None, :, None], out=scores,
                          where=available[..., None])
                choice = np.argmax(scores.reshape(len(batch), -1), axis=1)
                atom, shift = np.divmod(choice, self.n_time)
                tau[rows, atom] = shift
                shifted = primitive[atom] * phase[shift, None, :]
                amplitude = corr[rows, atom, shift] / norms[atom] ** 2
                residual -= amplitude[:, None, None] * shifted
                available[rows, atom] = False

            # Retain the reference SVD-based least-squares solve for each trial,
            # including its rank cutoff. Do not replace it with normal equations.
            shifted = primitive[None, ...] * phase[tau][:, :, None, :]
            design = (shifted * self.weights).reshape(len(batch), p, -1).transpose(0, 2, 1)
            design = np.concatenate((design.real, design.imag), axis=1)
            y = (batch * self.weights).reshape(len(batch), -1)
            y = np.concatenate((y.real, y.imag), axis=1)
            all_weights[sl] = np.stack([
                np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(design, y)
            ])

        return all_weights, all_delays, reconstruct(library, all_weights, all_delays, self.omega)


def _one_restart(engine, target, order, seed):
    start = perf_counter()
    with threadpool_limits(limits=1):
        result = engine.fit(target, order, restarts=1, seed=seed)
    return seed, result, perf_counter() - start


def fit_parallel(engine, target, order, *, restarts, seed, jobs=6, progress=True):
    """Run the reference single-restart fit with the same seeds as serial FADA.

    Return the lowest final objective; break exact ties by the earliest seed,
    as in the sequential fitter. Each process uses one BLAS thread.
    """
    if jobs < 1 or restarts < 1:
        raise ValueError("jobs and restarts must be positive")
    with parallel_config(backend='loky', inner_max_num_threads=1):
        results = Parallel(n_jobs=min(jobs, restarts), return_as='generator_unordered')(
            delayed(_one_restart)(engine, target, order, seed + r)
            for r in range(restarts)
        )
        best = None
        timings = []
        with tqdm(total=restarts, desc='FADA restarts', unit='restart', leave=False,
                  disable=not progress) as bar:
            for run_seed, result, seconds in results:
                if best is None or (result['objective'], run_seed) < (best[1]['objective'], best[0]):
                    best = (run_seed, result)
                timings.append((run_seed, seconds, result['objective'], len(result['history'])))
                bar.set_postfix(best=f"{best[1]['objective']:.4g}", refresh=False)
                bar.update(1)
    result = best[1]
    result['restart_timings'] = np.array(sorted(timings))
    result['selected_seed'] = best[0]
    return result
