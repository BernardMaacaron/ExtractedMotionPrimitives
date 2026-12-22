"""External common-base Riemannian geometry contracts using an analytic Euclidean metric. These controlled identities do not validate a mass-matrix metric or path-dependent transport on real movements."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip('rbdl')

from motion_primitives.riemannian.primitive_space import (
    build_candidate_edges,
    compute_exact_edge_distances,
    compute_local_edge_distances,
    evaluate_path_metrics,
    riemannian_frechet_mean,
    riemannian_path_distance,
    save_common_base_library,
    transport_primitives_to_reference,
)


class EuclideanMetric:
    def __call__(self, q: np.ndarray) -> np.ndarray:
        return np.eye(len(q))

    def grad(self, q: np.ndarray) -> np.ndarray:
        return np.zeros((len(q), len(q), len(q)))


def test_common_base_geometry(tmp_path) -> None:
    metric = EuclideanMetric()
    starts = np.array([
        [-1.0, 0.0],
        [0.0, 0.0],
        [1.0, 0.0],
    ])
    q_ref, info = riemannian_frechet_mean(starts, metric)
    np.testing.assert_allclose(q_ref, [0.0, 0.0], atol=1e-9)
    assert info["update_norm"] < 1e-6

    phase = np.linspace(0.0, 1.0, 5)[:, None]
    tangents = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])
    paths = starts[:, None, :] + phase[None, :, :] * tangents[:, None, :]
    velocity_paths = np.repeat(tangents[:, None, :], len(phase), axis=1)
    transported_paths, _, transported_tangents, diagnostics = transport_primitives_to_reference(
        paths, velocity_paths, q_ref, metric, path_samples=len(phase), show_progress=False)

    np.testing.assert_allclose(
        transported_paths[:, 0], np.broadcast_to(q_ref, transported_paths[:, 0].shape), atol=1e-12)
    np.testing.assert_allclose(transported_tangents, tangents, atol=1e-8)
    np.testing.assert_allclose(
        diagnostics["source_tangent_norm"], diagnostics["transported_tangent_norm"], atol=1e-8)
    path_metrics = evaluate_path_metrics(transported_paths, metric, show_progress=False)
    assert path_metrics.shape == (3, 5, 2, 2)
    np.testing.assert_allclose(path_metrics, np.broadcast_to(np.eye(2), path_metrics.shape))

    distance = riemannian_path_distance(transported_paths[0], transported_paths[2], metric)
    expected = np.sqrt(np.trapezoid((2.0 * phase[:, 0]) ** 2, phase[:, 0]))
    np.testing.assert_allclose(distance, expected, rtol=1e-5)

    candidate_tangents = np.column_stack([np.arange(6, dtype=float), np.zeros(6)])
    edges = build_candidate_edges(candidate_tangents, q_ref, metric, neighbours=4)
    assert edges.ndim == 2
    assert edges.shape[1] == 2
    assert np.all(edges[:, 0] < edges[:, 1])

    validation_edge = np.array([[0, 2]])
    local_distance = compute_local_edge_distances(
        transported_paths, path_metrics, validation_edge)
    exact_distance = compute_exact_edge_distances(
        transported_paths, validation_edge, metric, show_progress=False)
    np.testing.assert_allclose(local_distance, exact_distance, rtol=1e-5)

    metadata = [
        {
            "subject": "sub-01",
            "task": "Cyl",
            "repetition": 0,
            "primitive_index": index,
        }
        for index in range(len(transported_paths))
    ]
    diagnostics = {
        "source_tangent_norm": diagnostics["source_tangent_norm"],
        "transported_tangent_norm": diagnostics["transported_tangent_norm"],
        "transport_endpoint_error": diagnostics["transport_endpoint_error"],
    }
    output_dir = save_common_base_library(
        tmp_path / "common-base-01", source_root=tmp_path, metadata=metadata,
        paths=transported_paths, velocity_paths=velocity_paths,
        tangents=transported_tangents, q_ref=q_ref, path_metrics=path_metrics,
        diagnostics=diagnostics, edges=validation_edge, local_distances=local_distance,
        train_mask=np.array([False]), exact_validation_mask=np.array([True]),
        exact_distances=exact_distance, frechet_info=info, joint_names=("q0", "q1"))
    manifest = json.loads((output_dir / "common_base.json").read_text())
    assert manifest["training_distance"] == "symmetric_local_riemannian_quadratic"
    assert manifest["evaluation_distance"] == "shooting_based_l2_path_distance"
    with np.load(output_dir / "distance_edges.npz") as edge_artifact:
        np.testing.assert_allclose(edge_artifact["local_distance"], local_distance)
        np.testing.assert_allclose(edge_artifact["exact_distance"], exact_distance)
