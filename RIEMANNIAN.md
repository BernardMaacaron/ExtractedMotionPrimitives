# Riemannian ReachGrasp Tools

The reusable Riemannian implementation lives in `src/motion_primitives/riemannian/` in ExtractedMotionPrimitives.

The package uses one metric path:

```text
G(q) = M(q)
```

`M(q)` is evaluated directly from the RBDL right-arm model. Metric derivatives are estimated by finite differences of that same mass-matrix function:

```text
partial M / partial q_k ~= (M(q + eps e_k) - M(q - eps e_k)) / (2 eps)
```

## Files

- `src/motion_primitives/riemannian/metric.py`: RBDL model construction, mass-matrix evaluation, finite-difference metric derivatives, and metric operations.
- `src/motion_primitives/riemannian/preprocessing.py`: SciPy Savitzky-Golay smoothing and derivative estimation.
- `src/motion_primitives/riemannian/segmentation.py`: Riemannian velocity-direction segmentation.
- `src/motion_primitives/riemannian/geodesics.py`: geodesic integration and shooting.
- `src/motion_primitives/riemannian/extraction.py`: array-to-primitive extraction.
- `scripts/extract_riemannian_primitives.py`: ReachGrasp runner using `motion_primitives.datasets.randg`.
- `notebooks/4 - Riemannian/reach_grasp_geodesics.ipynb`: comparison, diagnostics, and plots using
  the shared package implementation.
- `scripts/ExtractRiemannianFull.py`: full ReachGrasp primitive extraction jobs.
