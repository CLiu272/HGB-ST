# HGB-ST

This distribution has two working areas:

| Directory | Contents |
|---|---|
| `source_code/` | Installable HGB-ST implementation, dependencies and core tests |
| `paper_reproduction/` | Manuscript experiment entries, configurations, plotting workflows, example inputs and retained numerical results |

## Installation

Use Python 3.11 in a separate environment. From this directory:

```bash
python -m pip install ./source_code
```

Install the appropriate PyTorch build for your platform if needed. Recorded direct numerical dependency versions are in `source_code/requirements-tested.txt`. Additional baseline and plotting dependencies are described in `paper_reproduction/environment/README.md`.

## Examples and manuscript profiles

```bash
python paper_reproduction/run_example.py --dataset synthetic --check
python paper_reproduction/run_example.py --dataset dlpfc --check
python paper_reproduction/run_hgb.py --list
python paper_reproduction/run_hgb.py --run DLPFC/151673 --check
```

The examples include their processed inputs. The synthetic example checks the software path; it is not biological validation. Other manuscript datasets require their matching external inputs. Use `--data` and `--output` to select input and output locations.

## Find a paper experiment

```bash
python paper_reproduction/run.py --list
python paper_reproduction/entries/E01.py
python paper_reproduction/scripts/verify_results.py
python -m unittest discover -s source_code/tests -v
```

`paper_reproduction/experiment_map.csv` maps each current manuscript experiment or figure item to its script. The catalog contains 27 current items; historical-only manuscript branches are omitted. Shared batch scripts are reused across data sets, and each stage description states its actual execution scope.

The numerical verifier checks saved predictions, configurations, repeated-run summaries and manuscript tables. It does not retrain methods. Full legacy workflows require external data, third-party software and some original numerical caches. Their original directory structure and configurations are retained where needed; see `paper_reproduction/README.md`.

## Citation and terms

Software citation metadata is in `CITATION.cff`. Version 0.2.1 is archived on Zenodo at [10.5281/zenodo.25078365](https://doi.org/10.5281/zenodo.25078365). The archived snapshot corresponds to the [v0.2.1 tag](https://github.com/CLiu272/HGB-ST/tree/v0.2.1). The repository is https://github.com/CLiu272/HGB-ST.

MIT applies to the author-owned HGB-ST code. Data and third-party components retain their own terms; see `LICENSE`, `THIRD_PARTY_NOTICES.md` and `paper_reproduction/data/README.md`.
