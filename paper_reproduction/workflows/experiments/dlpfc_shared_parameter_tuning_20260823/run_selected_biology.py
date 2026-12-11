"""Recompute DLPFC 151673 marker--SVG evidence for the selected prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/dlpfc_shared_parameter_tuning_20260823/biological_validation"
PREDICTION = (
    ROOT / "results/dlpfc_shared_parameter_tuning_20260823/final_shared_config"
    / "151673/spot_clusters.csv"
)


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from benchmarks.publication_validation_20260814 import biological_validation as bio

    bio.DATASETS["DLPFC_151673"]["prediction"] = PREDICTION
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = bio.analyse_dataset("DLPFC_151673", OUTPUT, skip_enrichment=True)
    pd.DataFrame([summary]).to_csv(
        OUTPUT / "biological_validation_summary.csv", index=False
    )
    with (OUTPUT / "selected_prediction_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "prediction": PREDICTION.relative_to(ROOT).as_posix(),
                "parameter_profile": {
                    "preprocessing.n_components": 40,
                    "preprocessing.diffusion_steps": 2,
                },
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    main()
