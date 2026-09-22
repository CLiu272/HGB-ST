# Release validation

Validation date: 2026-09-22.

The source distribution was built into a wheel with setuptools and installed into a separate directory. Runtime verification used that installed package from a different working directory. A fresh download of all dependencies was not performed.

The 14 existing numerical and pipeline tests passed. They cover input loading, sparse preprocessing, hierarchical label alignment, expression-based propagation, normalized diffusion, optional refinements and end-to-end output generation. One additional test confirmed that removing all reference labels leaves the fixed-K spot probabilities exactly unchanged, giving 15 passing tests in total.

| Example | Observations | Genes | ARI | NMI |
|---|---:|---:|---:|---:|
| Synthetic spatial bands | 600 | 120 | 0.8737725484 | 0.8817980388 |
| DLPFC 151673 | 3,611 | 3,000 | 0.6216210896 | 0.7295279811 |

The fresh DLPFC ARI and NMI equal the archived section's values. Both spatial plots were inspected. Every row of the example probability matrices is finite, non-negative and sums to one within `1e-5`.

The package includes configurations and metrics for 56 runs; 24 primary runs include spot-level predictions. It also includes 150 selected ablation records underlying the three-variant supplementary comparison. These archived experiments were not all rerun during packaging. The GitHub workflow is included but has not yet run on GitHub.

Before publication, reconcile the HBC/MBA table values described in `reproducibility.md` and add the actual repository URL to the manuscript. An unpublished local package is not a public availability statement.
