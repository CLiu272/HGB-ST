from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from scipy import sparse
import yaml

from HGB_ST.granular_ball import (
    build_ball_representations,
    build_hierarchical_graphs,
    build_hierarchy,
)
from HGB_ST.models import (
    ClusterResult,
    build_hierarchical_consensus,
    potts_refine_probabilities,
)
from HGB_ST.preprocessing import load_spatial_data, preprocess_data
from HGB_ST.propagation import (
    expression_spot_ball_assignments,
    graph_boundary_score,
    posterior_guided_probability_diffusion,
    spatial_label_diffusion,
    spatial_probability_diffusion,
)
from HGB_ST.train import make_synthetic_data, run_pipeline


class DemoTests(unittest.TestCase):
    def test_hierarchical_consensus_aligns_permuted_coarse_labels(self):
        fine = ClusterResult(
            labels=np.asarray([0, 0, 1, 1, 1, 0]),
            probabilities=np.asarray(
                [
                    [0.90, 0.10],
                    [0.85, 0.15],
                    [0.49, 0.51],
                    [0.10, 0.90],
                    [0.15, 0.85],
                    [0.51, 0.49],
                ],
                dtype=np.float32,
            ),
            centers=np.zeros((2, 2), dtype=np.float32),
            representation_name="fine",
            selection_scores={},
        )
        # Coarse cluster ids are deliberately reversed: 1 means fine class 0.
        medium = ClusterResult(
            labels=np.asarray([1, 0]),
            probabilities=np.asarray([[0.02, 0.98], [0.98, 0.02]], dtype=np.float32),
            centers=np.zeros((2, 2), dtype=np.float32),
            representation_name="medium",
            selection_scores={},
        )
        result = build_hierarchical_consensus(
            {1: fine, 2: medium},
            {1: np.asarray([0, 0, 0, 1, 1, 1])},
            np.ones(6),
            hierarchy_weight=1.0,
        )
        np.testing.assert_array_equal(result.aligned_level_labels[2], [0, 1])
        np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0, atol=1e-6)
        self.assertGreater(result.mean_probability_shift, 0.0)
        self.assertEqual(result.hierarchy_weight, 1.0)
        self.assertGreaterEqual(
            result.final_level_agreement[2], result.level_agreement[2]
        )
        np.testing.assert_array_equal(result.labels, [0, 0, 0, 1, 1, 1])

    def test_preprocessing_shapes(self):
        data = make_synthetic_data(seed=1, n_spots=120, n_genes=30)
        processed = preprocess_data(data, n_components=10, spatial_neighbors=4, seed=1)
        self.assertEqual(processed.features.shape, (120, 10))
        self.assertEqual(processed.spot_edge_index.shape[0], 2)
        self.assertTrue(np.isfinite(processed.features).all())

    def test_gwep_residual_anchor_and_attention_normalization(self):
        data = make_synthetic_data(seed=7, n_spots=120, n_genes=30)
        processed = preprocess_data(
            data,
            n_components=10,
            spatial_neighbors=4,
            diffusion_steps=0,
            seed=7,
        )
        hierarchy = build_hierarchy(
            processed.features,
            processed.spatial_scaled,
            target_counts=[30, 12, 5],
            spatial_neighbors=4,
            expression_weight=0.03,
        )
        graphs = build_hierarchical_graphs(hierarchy, n_neighbors=4, alpha=0.7)
        result = build_ball_representations(
            hierarchy,
            graphs,
            processed.pca_features,
            processed.spot_edge_index,
            processed.spot_edge_weight,
            mode="gwep",
            message_weight=0.0,
            neighbor_weight=0.5,
            temperature=0.2,
        )
        for level, representation in result.features.items():
            expected = np.stack(
                [
                    processed.pca_features[hierarchy.assignments[level] == ball_id].mean(
                        axis=0
                    )
                    for ball_id in range(len(hierarchy.levels[level]))
                ]
            )
            np.testing.assert_allclose(representation, expected, atol=1e-6)
            self.assertTrue(np.isfinite(result.attention_weights[level]).all())
            child_to_parent = (
                hierarchy.assignments[1]
                if level == 1
                else hierarchy.parent_maps[level - 1]
            )
            for parent in range(len(hierarchy.levels[level])):
                self.assertAlmostEqual(
                    float(result.attention_weights[level][child_to_parent == parent].sum()),
                    1.0,
                    places=6,
                )

    def test_sparse_preprocessing_selects_genes_before_densifying(self):
        data = make_synthetic_data(seed=3, n_spots=80, n_genes=120)
        data.expression = sparse.csr_matrix(data.expression)
        processed = preprocess_data(
            data,
            n_components=8,
            max_input_genes=25,
            spatial_gene_fraction=0.4,
            spatial_neighbors=3,
            seed=3,
        )
        self.assertEqual(processed.expression.shape, (80, 25))
        self.assertEqual(processed.features.shape, (80, 8))
        self.assertTrue(np.isfinite(processed.expression).all())
        self.assertEqual(processed.spatial_gene_count, 10)
        self.assertEqual(len(processed.selected_gene_indices), 25)
        self.assertTrue(np.isfinite(processed.selected_gene_moran).any())

    def test_potts_refinement_removes_an_isolated_ball_label(self):
        probabilities = np.asarray(
            [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.1]],
            dtype=np.float32,
        )
        pairs = [(i, i) for i in range(5)]
        pairs += [(i, i + 1) for i in range(4)]
        pairs += [(i + 1, i) for i in range(4)]
        refined = potts_refine_probabilities(
            probabilities,
            np.asarray(pairs, dtype=np.int64).T,
            iterations=5,
            strength=4.0,
        )
        self.assertEqual(int(refined[2].argmax()), 0)
        np.testing.assert_allclose(refined.sum(axis=1), 1.0, atol=1e-6)

    def test_graph_boundary_score_peaks_at_a_probability_cut(self):
        probabilities = np.asarray(
            [[0.95, 0.05]] * 3 + [[0.05, 0.95]] * 3, dtype=np.float32
        )
        features = np.asarray(
            [[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3, dtype=np.float32
        )
        pairs = [(i, i) for i in range(6)]
        pairs += [(i, i + 1) for i in range(5)]
        pairs += [(i + 1, i) for i in range(5)]
        result = graph_boundary_score(
            probabilities,
            features,
            np.asarray(pairs, dtype=np.int64).T,
            np.ones(len(pairs), dtype=np.float32),
        )
        self.assertGreater(float(result.scores[2]), float(result.scores[0]))
        self.assertGreater(float(result.scores[3]), float(result.scores[5]))
        self.assertTrue(np.all((result.scores >= 0) & (result.scores <= 1)))

    def test_raw_visium_directory_loader(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            matrix = sparse.csc_matrix(
                np.asarray(
                    [[1, 0, 2], [0, 3, 1], [4, 0, 0], [0, 1, 5]],
                    dtype=np.int32,
                )
            )
            with h5py.File(root / "filtered_feature_bc_matrix.h5", "w") as handle:
                group = handle.create_group("matrix")
                group.create_dataset("data", data=matrix.data)
                group.create_dataset("indices", data=matrix.indices)
                group.create_dataset("indptr", data=matrix.indptr)
                group.create_dataset("shape", data=np.asarray(matrix.shape))
                group.create_dataset("barcodes", data=np.asarray([b"a", b"b", b"c"]))
            (root / "metadata.tsv").write_text(
                "ID\tscaled_x\tscaled_y\tground_truth\n"
                "a\t0\t0\tA\n"
                "b\t1\t0\tB\n"
                "c\t2\t0\tA\n",
                encoding="utf-8",
            )
            data = load_spatial_data(root, label_key="ground_truth")
            self.assertTrue(sparse.issparse(data.expression))
            self.assertEqual(data.expression.shape, (3, 4))
            self.assertEqual(data.spatial.shape, (3, 2))
            self.assertEqual(len(np.unique(data.labels)), 2)

    def test_end_to_end_smoke(self):
        config_path = Path(__file__).parents[1] / "HGB_ST" / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            config["output_dir"] = str(output)
            config["clustering"]["dec_iterations"] = 1
            config["visualization"]["dpi"] = 60
            config["visualization"]["enabled"] = True
            config["visualization"]["use_umap"] = False
            metrics = run_pipeline(config, synthetic=True)
            self.assertGreater(metrics["ARI"], 0.5)
            self.assertEqual(metrics["pipeline_mode"], "hierarchical_expression")
            self.assertEqual(
                metrics["representation"], "hierarchical_expression_consensus"
            )
            self.assertEqual(metrics["ball_representation_mode"], "mean")
            self.assertEqual(metrics["diffusion_mode"], "isotropic")
            self.assertFalse(metrics["gat_used"])
            self.assertTrue(metrics["hierarchical_consensus"])
            self.assertTrue((output / "spatial_cluster_map.png").exists())
            self.assertTrue((output / "metrics.txt").exists())
            self.assertTrue((output / "hierarchical_consensus.json").exists())
            self.assertTrue((output / "ball_representation.json").exists())
            self.assertFalse((output / "level_1_gwep_attention.npy").exists())
            self.assertTrue((output / "boundary_evaluation.png").exists())
            self.assertTrue((output / "spot_probabilities.npy").exists())
            self.assertFalse((output / "spot_diffusion_edge_gate.npy").exists())
            self.assertFalse((output / "spot_posterior_confidence.npy").exists())
            self.assertFalse((output / "hgb_st_encoder.pt").exists())

    def test_expression_assignment_uses_candidate_similarity(self):
        ball_expression = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        spot_features = np.asarray([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        coordinates = np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        result = expression_spot_ball_assignments(
            spot_features,
            ball_expression,
            coordinates,
            coordinates,
            n_candidates=2,
            temperature=0.1,
        )
        np.testing.assert_allclose(
            result.assignment_matrix.sum(axis=1), 1.0, atol=1e-6
        )
        np.testing.assert_array_equal(
            result.assignment_matrix.argmax(axis=1), np.asarray([0, 1])
        )

    def test_soft_probability_diffusion_keeps_probabilities(self):
        probabilities = np.asarray(
            [[0.9, 0.1], [0.6, 0.4], [0.1, 0.9]], dtype=np.float32
        )
        pairs = [(i, i) for i in range(3)] + [(0, 1), (1, 0), (1, 2), (2, 1)]
        edge_index = np.asarray(pairs, dtype=np.int64).T
        edge_weight = np.ones(len(pairs), dtype=np.float32)
        labels, refined = spatial_probability_diffusion(
            probabilities,
            edge_index,
            edge_weight,
            iterations=2,
            restart_probability=0.25,
        )
        self.assertEqual(refined.shape, probabilities.shape)
        self.assertEqual(labels.shape, (3,))
        np.testing.assert_allclose(refined.sum(axis=1), 1.0, atol=1e-6)

    def test_posterior_guided_diffusion_is_exact_at_zero_strength(self):
        probabilities = np.asarray(
            [[0.95, 0.05], [0.85, 0.15], [0.15, 0.85], [0.05, 0.95]],
            dtype=np.float32,
        )
        pairs = [(i, i) for i in range(4)]
        pairs += [(i, i + 1) for i in range(3)]
        pairs += [(i + 1, i) for i in range(3)]
        edge_index = np.asarray(pairs, dtype=np.int64).T
        edge_weight = np.ones(len(pairs), dtype=np.float32)
        _, expected = spatial_probability_diffusion(
            probabilities,
            edge_index,
            edge_weight,
            iterations=5,
            restart_probability=0.25,
        )
        result = posterior_guided_probability_diffusion(
            probabilities,
            edge_index,
            edge_weight,
            iterations=5,
            restart_probability=0.25,
            warmup_iterations=2,
            edge_strength=0.0,
        )
        np.testing.assert_allclose(result.probabilities, expected, atol=1e-7)
        np.testing.assert_allclose(result.edge_gate, 1.0, atol=1e-7)

    def test_posterior_guided_diffusion_suppresses_cross_posterior_edges(self):
        probabilities = np.asarray(
            [[0.98, 0.02], [0.95, 0.05], [0.05, 0.95], [0.02, 0.98]],
            dtype=np.float32,
        )
        pairs = [(i, i) for i in range(4)]
        pairs += [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)]
        edge_index = np.asarray(pairs, dtype=np.int64).T
        result = posterior_guided_probability_diffusion(
            probabilities,
            edge_index,
            np.ones(len(pairs), dtype=np.float32),
            iterations=4,
            warmup_iterations=1,
            edge_strength=2.0,
            min_edge_gate=0.05,
        )
        edge_to_gate = {
            tuple(edge): float(gate)
            for edge, gate in zip(edge_index.T.tolist(), result.edge_gate)
        }
        self.assertLess(edge_to_gate[(1, 2)], edge_to_gate[(0, 1)])
        self.assertLess(edge_to_gate[(2, 1)], edge_to_gate[(2, 3)])
        np.testing.assert_allclose(
            result.probabilities.sum(axis=1), 1.0, atol=1e-6
        )

    def test_confidence_calibration_softens_uncertain_edge_cuts(self):
        probabilities = np.asarray(
            [[0.99, 0.01], [0.58, 0.42], [0.42, 0.58], [0.01, 0.99]],
            dtype=np.float32,
        )
        pairs = [(i, i) for i in range(4)]
        pairs += [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)]
        edge_index = np.asarray(pairs, dtype=np.int64).T
        edge_weight = np.ones(len(pairs), dtype=np.float32)
        uncalibrated = posterior_guided_probability_diffusion(
            probabilities,
            edge_index,
            edge_weight,
            iterations=4,
            warmup_iterations=1,
            edge_strength=1.5,
            confidence_power=0.0,
        )
        calibrated = posterior_guided_probability_diffusion(
            probabilities,
            edge_index,
            edge_weight,
            iterations=4,
            warmup_iterations=1,
            edge_strength=1.5,
            confidence_power=1.0,
            confidence_floor=0.25,
        )
        self.assertTrue(np.all(calibrated.edge_gate >= uncalibrated.edge_gate - 1e-7))
        self.assertLess(float(calibrated.edge_reliability.min()), 1.0)
        self.assertTrue(np.all((calibrated.node_confidence >= 0.0)))
        self.assertTrue(np.all((calibrated.node_confidence <= 1.0)))

    def test_spatial_label_diffusion_removes_isolated_label(self):
        labels = np.asarray([0, 0, 1, 0, 0], dtype=np.int64)
        pairs = [(i, i) for i in range(5)]
        pairs += [(i, i + 1) for i in range(4)]
        pairs += [(i + 1, i) for i in range(4)]
        edge_index = np.asarray(pairs, dtype=np.int64).T
        edge_weight = np.ones(len(pairs), dtype=np.float32)
        refined, probabilities = spatial_label_diffusion(
            labels, edge_index, edge_weight, iterations=1
        )
        self.assertEqual(int(refined[2]), 0)
        self.assertEqual(probabilities.shape, (5, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
