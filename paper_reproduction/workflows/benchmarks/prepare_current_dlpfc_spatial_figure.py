"""Regenerate the DLPFC comparison map with the current HGB-ST prediction."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.publication_validation_20260814 import (  # noqa: E402
    prepare_histology_overlay_all_methods as histology,
)


PREDICTION = (
    ROOT
    / "results"
    / "dlpfc_shared_parameter_tuning_20260823"
    / "final_shared_config"
    / "151673"
    / "spot_clusters.csv"
)
FIGURE_ROOT = (
    ROOT
    / "HGB-ST Bioinformatics"
    / "paper"
    / "latex"
    / "figures"
    / "spatial_comparisons"
)
RESULT_ROOT = (
    ROOT / "results" / "dlpfc_shared_parameter_tuning_20260823"
    / "final_shared_config"
)


def read_current_prediction(path: Path, obs_names: np.ndarray) -> np.ndarray:
    table = pd.read_csv(path)
    required = {"spot", "hgb_st_cluster"}
    if not required.issubset(table.columns):
        raise ValueError(f"Current prediction lacks required columns: {path}")
    indexed = table.assign(spot=table["spot"].astype(str)).set_index("spot")
    ordered = indexed.reindex(obs_names.astype(str))["hgb_st_cluster"]
    if ordered.isna().any():
        raise ValueError(f"Current prediction misses {int(ordered.isna().sum())} spots")
    return ordered.to_numpy(dtype=int)


def main() -> None:
    original_loader = histology._load_method_predictions

    def load_predictions(dataset):
        panels: list[tuple[str, np.ndarray, float]] = []
        records: list[dict[str, object]] = []
        for method in histology.METHODS:
            if method != "HGB-ST":
                original_methods = histology.METHODS
                histology.METHODS = [method]
                try:
                    base_panels, base_records = original_loader(dataset)
                finally:
                    histology.METHODS = original_methods
                panels.extend(base_panels)
                records.extend(base_records)
                continue

            prediction = read_current_prediction(
                PREDICTION, np.asarray(dataset.data.obs_names)
            )
            displayed = histology.align_dlpfc(dataset.truth, prediction)
            ari = float(adjusted_rand_score(dataset.truth, prediction))
            panels.append((method, displayed, ari))
            records.append(
                {
                    "dataset": dataset.key,
                    "method": method,
                    "n_spots": len(dataset.truth),
                    "ground_truth_k": dataset.n_classes,
                    "predicted_k": int(np.unique(prediction).size),
                    "ARI": ari,
                    "prediction_file": PREDICTION.relative_to(ROOT).as_posix(),
                    "histology_used_as_model_input": False,
                    "hungarian_alignment_for_color_display_only": True,
                    "revision": "direct granular-ball means; Equation (5) without C",
                }
            )
        return panels, records

    histology.OUTPUT = FIGURE_ROOT
    histology._load_method_predictions = load_predictions
    histology._style()
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    dataset = histology._load_dlpfc()
    _, _, records = histology._create_dataset_figure(
        dataset,
        "dlpfc_151673_histology_all_methods",
        panel_letters=False,
    )
    pd.DataFrame(records).to_csv(
        RESULT_ROOT / "dlpfc_151673_current_spatial_figure_manifest.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
