# Tested environment

The package was built as a wheel and installed into a separate workspace directory. The tests and demos imported that installed copy while running outside the repository directory. Numerical dependencies came from an existing Python environment; this was not a fresh dependency download or a test of every supported operating system.

The validation machine ran Windows on an Intel Family 6 Model 183 processor with Python 3.11.15. Both demos used CPU inference and one numerical-library thread. The installed PyTorch build included CUDA support (`2.6.0+cu124`), but CUDA was not used.

| Library | Tested version |
|---|---|
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| pandas | 2.3.3 |
| scikit-learn | 1.9.0 |
| h5py | 3.16.0 |
| PyTorch | 2.6.0+cu124, CPU execution |
| PyYAML | 6.0.3 |
| matplotlib | 3.11.1 |

Exact environment records and elapsed times accompany the reference demos. The DLPFC demo took about seven seconds on this machine after imports. This is an example runtime, not a cross-method timing benchmark. Peak memory was not profiled. Larger datasets require additional memory, and the code materializes selected expression features for PCA.

`requirements-tested.txt` pins the tested direct dependencies, using the portable PyTorch version `2.6.0` rather than a platform-specific CUDA suffix. It is a version record, not a complete cross-platform lock file. `pyproject.toml` declares broader compatible ranges. The GitHub Actions workflow exercises the CPU setup on Linux; no successful hosted run is claimed before it has actually executed.
