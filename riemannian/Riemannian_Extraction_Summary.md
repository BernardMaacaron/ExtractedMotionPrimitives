# Riemannian Human Movement Analysis

This document summarizes the ReachGrasp Riemannian workflow. Extraction code and its kinematic
notebooks now live in `~/Documents/Datasets/ExtractedMotionPrimitives/`; paths below refer to that root.

## 1. Metric Model

The analysis uses one metric:

```text
G(q) = M(q)
```

`M(q)` is evaluated directly from the RBDL right-arm model whenever the segmentation, parallel transport, geodesic integration, or validation code needs the metric.

- **Model**: 9-DoF right arm with 3 revolute coordinates each at the shoulder, elbow, and wrist.
- **Tool**: Rigid Body Dynamics Library (RBDL) with the Composite Rigid Body Algorithm.
- **Scaling**: Standard anthropometrics, currently $1.75\\text{m}$ and $75\\text{kg}$.

The metric derivatives used in Christoffel-symbol terms are estimated by central finite differences:

```text
partial M / partial q_k ~= (M(q + eps e_k) - M(q - eps e_k)) / (2 eps)
```

## 2. Workflow

The notebook loads ReachGrasp right-arm joint trajectories, converts the selected 9 joint coordinates to radians, smooths the trajectory, estimates velocities, segments by Riemannian velocity-direction change, and reconstructs each segment by geodesic shooting.

The geodesic solver evaluates `M(q)` at the intermediate configurations produced by the numerical integration.

## 3. Current Files

- `riemannian/metric.py`: RBDL model construction, `M(q)` evaluation, and finite-difference
  metric derivatives.
- `notebooks/reach_grasp_geodesics.ipynb`: Riemannian segmentation, geodesic
  reconstruction, validation, and plots.

## 4. Next Improvements

- Replace finite-difference metric derivatives with analytical derivatives from a dynamics library if available.
- Wire Cartesian hand-marker positions into `ReachGraspTrial` if the raw marker stream becomes available.
- Cache geodesic shooting results for large batches.
- Tune the segmentation threshold using reconstruction error, endpoint error, and primitive-count stability.
