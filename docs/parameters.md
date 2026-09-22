# Parameters

YAML files are complete run configurations. The values below describe `configs/dlpfc_151673.yaml`; external profiles differ where recorded in their individual files. Arguments supplied on the command line override the matching YAML values. `hgb-st --help` lists available overrides.

## Input and execution

| Key | DLPFC value | Meaning |
|---|---|---|
| `seed` | 42 | Random seed for preprocessing and data generation |
| `device` | `cpu` | PyTorch device (`cpu`, `cuda`, or automatic selection with `auto`) |
| `torch_num_threads` | 1 | PyTorch CPU threads; demos also limit BLAS threads |
| `output_dir` | `results/demo_dlpfc` | Output directory, created if absent |
| `pipeline.mode` | `hierarchical_expression` | Main mean-representation pipeline |
| `data.path` | bundled `.h5ad` | Input path, relative to the working directory for the CLI |
| `data.label_key` | `ground` | Reference annotation column; `null` disables evaluation labels |
| `data.max_spots` | `null` | Optional seeded random subsampling limit; disabled for reproduction |

Use `--config`, `--data`, `--output`, and `--n-clusters` for these common overrides. `--synthetic` generates a legacy smoke-test input and derives K from its generating labels; it also overrides the ball counts. The packaged-file demo is `python demos/run_demo.py --dataset synthetic` and uses its explicit six-domain configuration.

## Preprocessing and hierarchy

| Key | DLPFC value | Meaning and range |
|---|---|---|
| `preprocessing.n_components` | 40 | PCA dimensions, capped by the available matrix dimensions |
| `preprocessing.max_input_genes` | 3000 | Maximum input genes, selected by variance; `null` retains all |
| `preprocessing.normalize_counts` | `auto` | `true`, `false` or the heuristic described in input-format.md |
| `preprocessing.pca_whiten_power` | 1.0 | Component standard-deviation scaling exponent, from 0 to 1 |
| `preprocessing.spatial_neighbors` | 6 | Spatial neighbours used for feature diffusion |
| `preprocessing.diffusion_steps` | 2 | Non-negative number of feature-diffusion steps |
| `preprocessing.spatial_gene_fraction` | 0.0 (default) | Fraction of retained genes selected by Moran's I, from 0 to 1 |
| `preprocessing.moran_chunk_size` | 256 (default) | Number of genes processed at once for Moran scores |
| `hierarchy.target_counts` | `[300,150,75]` | Fine, middle and coarse ball counts, decreasing and at least K |
| `hierarchy.spatial_neighbors` | 8 | Connectivity neighbours for Ward clustering |
| `hierarchy.expression_weight` | 0.03 | Non-negative expression contribution to Ward merge features |
| `hierarchy.merge_thresholds` | `[0.85,0.9,0.95]` | Retained compatibility field; unused when target counts are supplied |
| `graph.n_neighbors` | 8 | Ball-graph neighbours |
| `graph.alpha` | 0.7 | Expression affinity weight in the ball graph, from 0 to 1 |

The graph is constructed for compatibility with the representation/refinement options. The mean-representation run with refinement disabled does not learn a graph encoder.

## Representation, clustering and probability propagation

| Key | DLPFC value | Meaning and range |
|---|---|---|
| `ball_representation.mode` | `mean` | Direct member-observation mean at each level; `gwep` is an optional earlier model |
| `ball_representation.input` | `features` | Mean mode uses the post-diffusion features; `pca` is an option for GWEP |
| `clustering.n_clusters` | 7 | Positive integer K; `auto` uses the number of reference labels and requires annotations |
| `clustering.seed` | 0 | K-means random seed; the implementation uses 30 initializations |
| `clustering.use_ball_size_weights` | `false` | Weight K-means observations by ball size when enabled |
| `clustering.spatial_feature_weight` | 0.0 | Coordinate contribution to clustering features; zero uses expression alone |
| `clustering.dec_iterations` | 0 | Optional centroid refinement; zero retains the K-means solution |
| `clustering.dec_learning_rate` | 0.01 | Positive learning rate when DEC is enabled |
| `clustering.dec_spatial_weight` | 0.05 | Graph penalty weight when DEC is enabled |
| `clustering.potts_iterations` | 0 | Optional spatial probability refinement, disabled in the paper profiles |
| `hierarchical_consensus.enabled` | `true` | Align and combine multilevel probabilities |
| `hierarchical_consensus.hierarchy_weight` | 0.025 | Coarse-level contribution to the fine posterior, from 0 to 1 |
| `propagation.n_candidates` | 5 | Candidate fine balls proposed by spatial proximity |
| `propagation.temperature` | 0.2 | Positive softmax temperature for expression similarity |
| `propagation.diffusion_iterations` | 6 | Number of spot-probability diffusion updates |
| `propagation.restart_probability` | 0.25 | Weight on the initial posterior at each update, from 0 to 1 |
| `propagation.diffusion_mode` | `isotropic` | Spatial random walk; `posterior_guided` enables the optional gated update |
| `boundary.mode` | `entropy` | Normalized posterior entropy; `graph_gradient` is an optional diagnostic |
| `visualization.enabled` | `false` | Generate the core diagnostic figures; the demo creates its own overview |
| `visualization.dpi` | 160 | Resolution for core raster figures |
| `visualization.use_umap` | `false` | Use UMAP instead of PCA for display, requiring the `umap` extra |

## Optional experimental switches

These switches are retained for compatibility with earlier experiments. They do not change the supplied paper profiles unless explicitly enabled. A numeric command-line option has no independent default: omitting it keeps the YAML value or the runtime fallback below.

| CLI option | Runtime fallback | Meaning |
|---|---|---|
| `--gwep-message-weight` | 0.5 | GWEP residual contribution, from 0 to 1 |
| `--gwep-neighbor-weight` | 0.5 | Within-parent neighbour-message contribution, from 0 to 1 |
| `--gwep-temperature` | 0.2 | Positive expression-attention temperature |
| `--gwep-centrality-power` | 1.0 | Exponent for within-parent graph support |
| `--gwep-child-size-power` | 1.0 | Exponent for child sizes during coarse pooling |
| `--diffusion-warmup-iterations` | 2 | Isotropic updates before posterior-guided diffusion |
| `--posterior-edge-strength` | 1.0 | Posterior-disagreement edge penalty strength |
| `--posterior-scale-quantile` | 0.9 | Quantile used to scale edge disagreement, from 0 to 1 |
| `--posterior-min-edge-gate` | 0.05 | Minimum retained edge factor, from 0 to 1 |
| `--posterior-confidence-power` | 0.0 | Confidence calibration exponent; zero disables calibration |
| `--posterior-confidence-quantile` | 0.9 | Quantile for confidence scaling, from 0 to 1 |
| `--posterior-confidence-floor` | 0.25 | Minimum confidence factor, from 0 to 1 |
| `--potts-strength` | 0.5 | Non-negative Potts smoothing weight |
| `--potts-temperature` | 1.0 | Positive Potts update temperature |
| `--boundary-probability-weight` | 1.0 | Probability-gradient contribution to graph-gradient diagnostic |
| `--boundary-cut-weight` | 0.0 | Label-cut contribution to graph-gradient diagnostic |
| `--boundary-expression-weight` | 0.0 | Expression-contrast contribution to graph-gradient diagnostic |

Other direct overrides are `--ball-representation`, `--representation-input`, `--diffusion-mode`, `--diffusion-iterations`, `--restart-probability`, `--max-input-genes`, `--spatial-gene-fraction`, `--pca-whiten-power`, `--potts-iterations` and `--boundary-mode`, as described above. Further diagnostic fields in archived `metrics.json` files may report inactive-option defaults; the YAML profile determines which branches were used.
