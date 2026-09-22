"""Read the BALB/c spleen CODEX graph-input archive.

The archive contains three whole-spleen samples and preprocessed 30-marker
feature arrays.  For scalable external validation, each acquisition tile is
treated as an independent spatial field of view while retaining the global
sample coordinates.  The supplied anatomical ``Compartment`` annotation is
used only for choosing K and evaluating the frozen clustering result.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from HGB_ST.preprocessing import SpatialData


_METADATA_BASENAME = "CellData.csv"
_MISSING_LABELS = frozenset({"", "NA", "N/A", "NAN", "NONE", "NOANNOTATION"})
_SAMPLE_MAP = {"BALBc_1": "BALBc-1", "BALBc_2": "BALBc-2", "BALBc_3": "BALBc-3"}


@dataclass(frozen=True)
class CODEXSpleenTileSummary:
    sample_id: str
    metadata_sample_id: str
    tile_id: str
    n_cells: int
    n_labeled_cells: int
    n_compartments: int


def _find_entry(archive: ZipFile, basename: str) -> str:
    matches = [name for name in archive.namelist() if Path(name).name == basename]
    # Ignore notebook checkpoints when the canonical file is present.
    canonical = [name for name in matches if ".ipynb_checkpoints" not in name]
    matches = canonical or matches
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one canonical {basename!r}, found {len(matches)}"
        )
    return matches[0]


@lru_cache(maxsize=2)
def _metadata_cached(archive_path: str) -> pd.DataFrame:
    path = Path(archive_path).resolve()
    with ZipFile(path) as archive:
        entry = _find_entry(archive, _METADATA_BASENAME)
        with archive.open(entry) as handle:
            metadata = pd.read_csv(
                handle,
                usecols=[
                    "sample_Xtile_Ytile",
                    "SampleID",
                    "Compartment",
                    "Sample.X",
                    "Sample.Y",
                    "CellType",
                    "niche cluster ID",
                ],
                dtype={
                    "sample_Xtile_Ytile": str,
                    "SampleID": str,
                    "Compartment": str,
                    "CellType": str,
                },
                low_memory=False,
            )
    metadata["SampleID"] = metadata["SampleID"].str.strip()
    metadata["sample_Xtile_Ytile"] = metadata["sample_Xtile_Ytile"].str.strip()
    metadata["Compartment"] = metadata["Compartment"].fillna("").str.strip()
    metadata["is_labeled"] = ~metadata["Compartment"].str.upper().isin(_MISSING_LABELS)
    metadata["sample_row"] = metadata.groupby("SampleID", sort=False).cumcount()
    return metadata


def _metadata(archive_path: str | Path) -> pd.DataFrame:
    return _metadata_cached(str(Path(archive_path).resolve())).copy(deep=False)


@lru_cache(maxsize=6)
def _features_cached(archive_path: str, sample_id: str) -> np.ndarray:
    path = Path(archive_path).resolve()
    with ZipFile(path) as archive:
        entry = _find_entry(archive, f"{sample_id}_features.npy")
        features = np.load(BytesIO(archive.read(entry)), allow_pickle=False)
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"{sample_id}_features.npy must be two-dimensional")
    return features


def list_codex_spleen_tiles(archive_path: str | Path) -> list[CODEXSpleenTileSummary]:
    metadata = _metadata(archive_path)
    reverse = {value: key for key, value in _SAMPLE_MAP.items()}
    summaries: list[CODEXSpleenTileSummary] = []
    for (metadata_sample_id, tile_id), frame in metadata.groupby(
        ["SampleID", "sample_Xtile_Ytile"], sort=True
    ):
        labeled = frame.loc[frame["is_labeled"]]
        sample_id = reverse.get(str(metadata_sample_id))
        if sample_id is None:
            continue
        summaries.append(
            CODEXSpleenTileSummary(
                sample_id=sample_id,
                metadata_sample_id=str(metadata_sample_id),
                tile_id=str(tile_id),
                n_cells=int(len(frame)),
                n_labeled_cells=int(len(labeled)),
                n_compartments=int(labeled["Compartment"].nunique()),
            )
        )
    return summaries


def load_codex_spleen_tile(
    archive_path: str | Path,
    tile_id: str,
    *,
    drop_unannotated: bool = True,
) -> SpatialData:
    archive_path = Path(archive_path).resolve()
    tile_id = str(tile_id).strip()
    metadata = _metadata(archive_path)
    tile = metadata.loc[metadata["sample_Xtile_Ytile"] == tile_id].copy()
    if tile.empty:
        examples = ", ".join(item.tile_id for item in list_codex_spleen_tiles(archive_path)[:8])
        raise KeyError(f"Unknown CODEX spleen tile {tile_id!r}; examples: {examples}")

    metadata_sample_id = str(tile["SampleID"].iloc[0])
    sample_candidates = [key for key, value in _SAMPLE_MAP.items() if value == metadata_sample_id]
    if len(sample_candidates) != 1:
        raise KeyError(f"Unsupported CODEX spleen sample {metadata_sample_id!r}")
    sample_id = sample_candidates[0]
    sample_metadata = metadata.loc[metadata["SampleID"] == metadata_sample_id]
    features = _features_cached(str(archive_path), sample_id)
    if len(features) != len(sample_metadata):
        raise ValueError(
            f"Feature/metadata mismatch for {sample_id}: {len(features)} versus {len(sample_metadata)}"
        )

    selected = tile["sample_row"].to_numpy(dtype=np.int64)
    tile_features = features[selected]
    if drop_unannotated:
        keep = tile["is_labeled"].to_numpy(dtype=bool)
        tile = tile.loc[keep].copy()
        tile_features = tile_features[keep]
    if len(tile) < 3:
        raise ValueError(f"CODEX spleen tile {tile_id} has fewer than three selected cells")

    spatial = tile[["Sample.X", "Sample.Y"]].to_numpy(dtype=np.float32)
    if not np.isfinite(tile_features).all() or not np.isfinite(spatial).all():
        raise ValueError(f"CODEX spleen tile {tile_id} contains non-finite values")
    domain_names = tile["Compartment"].astype(str).to_numpy()
    categories = sorted(np.unique(domain_names).tolist())
    category_to_index = {name: index for index, name in enumerate(categories)}
    labels = np.asarray([category_to_index[name] for name in domain_names], dtype=np.int64)
    obs_names = np.asarray(
        [f"{tile_id}:cell_{int(row)}" for row in tile["sample_row"]], dtype=str
    )
    return SpatialData(
        expression=np.asarray(tile_features, dtype=np.float32),
        spatial=spatial,
        labels=labels,
        obs_names=obs_names,
        label_names=categories,
    )

