# Manuscript reproduction

## Contents

| Path | Purpose |
|---|---|
| `run.py` | List paper items and inspect or plan a recorded stage |
| `entries/` | One named entry for each current experiment or figure item |
| `experiment_map.csv` | Experiment-to-script lookup table |
| `catalog.json` | Stage names, commands, inputs and execution scope |
| `run_hgb.py` | Portable execution of 24 current HGB-ST seed-zero profiles |
| `run_example.py` | Bundled synthetic and DLPFC examples |
| `configs/` | Portable profiles, run index and example configurations |
| `workflows/` | Original experiment and plotting scripts with their required relative paths |
| `workflows/results/` | Selected saved predictions, configurations and numerical records |
| `scripts/verify_results.py` | Independent scoring and table checks using the retained records |
| `manuscript/` | Manuscript TeX used for the table checks |
| `data/` | Example inputs, provenance and external data instructions |
| `reference/examples/` | Expected example metrics |
| `environment/` | Numerical environment and baseline dependency information |

## Run a current HGB-ST profile

From the distribution root:

```bash
python paper_reproduction/run_hgb.py --list
python paper_reproduction/run_hgb.py --run DLPFC/151673 --check
python paper_reproduction/run_hgb.py --run HBC/Human_Breast_Cancer --data /path/to/Human_Breast_Cancer --output /path/to/new-results
```

The processed DLPFC151673 input is included. Other profiles require the corresponding external inputs. Configurations use the recorded integer domain count. Outputs are written to a new directory under `output/` unless overridden; existing nonempty run directories are not overwritten.

## Locate an experiment or figure

```bash
python paper_reproduction/run.py --list
python paper_reproduction/entries/E08.py
python paper_reproduction/run.py --item E08 --stage run_and_summarize_ablations
```

Inspecting an entry or stage does not train models. `--execute` requires `--project-root` pointing to a separate, fully provisioned research checkout, because the legacy scripts can write their recorded output paths and rely on original input caches, fonts and environments. Stage descriptions distinguish running a model, aggregating results, plotting and postprocessing.

The original relative paths within `workflows/` are preserved. The main HGB-ST runtime is located once, in `../source_code/`; the launcher adds it to `PYTHONPATH`. A frozen preprocessing helper used by the external baselines remains under `workflows/reproductions/`. This is a baseline dependency, not a second maintained runtime.

Some historical configurations retain their original machine paths. Use the portable profiles for new HGB-ST runs. Preparing a full baseline run requires the matching data and third-party environment; copying a saved prediction does not reproduce model training.

## Check numerical results

```bash
python paper_reproduction/scripts/verify_results.py
```

The check covers 440 comparison records, 150 selected ablation records, 24 canonical seed-zero records and 404 saved prediction vectors. It recomputes scores using stored reference labels and compares the summaries with Tables 1, 2 and S2. It does not independently validate the original biological annotations or raw data.

The 36 nonzero-seed HGB-ST comparison prediction vectors were not retained. Seeds measure algorithmic initialization variability, not biological replication. HBC, MBA and MOSTA profiles used annotation-guided development; the global hierarchy weight was also selected using development scores.

## Figure inputs and scope

Completed final figure copies are omitted unless a subsequent workflow uses them as input objects. Reused PDF panels and marker composites are retained where required. S5 regenerates two DLPFC rows and reuses three historical PDF rows; the exact historical transfer step for those older rows was not recorded. This distribution does not claim a complete from-scratch reconstruction of every historical figure.

The framework diagram and descriptive dataset statistics are listed as reference items where no historical programmatic generator was identified. Old table and marker branches, publication handoff files, installation caches, temporary logs and redundant final outputs have been excluded from this edition.
