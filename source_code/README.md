# HGB-ST source code

`HGB_ST/` contains the numerical implementation:

- `preprocessing/`: expression loading, feature selection, PCA and spatial preprocessing.
- `granular_ball/`: hierarchy construction, ball representations and graphs.
- `models/`: clustering and hierarchical posterior fusion.
- `propagation/`: spot-to-ball assignments, posterior propagation and spatial refinement.
- `visualization/`: standard output plots.
- `train.py`: pipeline and command-line interface.
- `datasets/`: additional supported dataset readers.

From the distribution root:

```bash
python -m pip install ./source_code
python -m unittest discover -s source_code/tests -v
hgb-st --synthetic --output results/synthetic
```

The numerical implementation is unchanged by the directory reorganization. `HGB_ST/config.yaml` provides a software example configuration; manuscript-specific profiles are in `../paper_reproduction/configs/manuscript/`.

The `configs/synthetic.yaml` file is a small fixture used by the core tests. Runnable data examples and all paper-related drivers are in `../paper_reproduction/`.
