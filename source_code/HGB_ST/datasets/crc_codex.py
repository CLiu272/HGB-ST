"""Read the Schuerch colorectal-cancer CODEX graph-input archive.

The public table and the precomputed per-ROI feature arrays are stored in a
single ZIP archive.  This adapter keeps the archive read-only, loads metadata
once per Python process, and returns the same :class:`SpatialData` object used
by the standard HGB-ST pipeline.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Optional
from zipfile import ZipFile

import numpy as np
import pandas as pd

from HGB_ST.preprocessing import SpatialData


_METADATA_BASENAME = "CRC_clusters_neighborhoods_markers.csv"
_METADATA_COLUMNS = (
    "CellID",
    "File Name",
    "Region",
    "TMA_AB",
    "patients",
    "X:X",
    "Y:Y",
    "ClusterName",
    "neighborhood number final",
    "neighborhood name",
)
_MISSING_DOMAIN_NAMES = frozenset({"", "N/A", "NA", "NAN", "NONE"})
_NUCLEAR_DYE_TOKENS = ("HOECHST", "DRAQ5")
_NUCLEAR_DYE_POLICIES = frozenset({"include", "exclude_draq5", "exclude_all"})


@dataclass(frozen=True)
class CRCSampleSummary:
    sample_id: str
    region: str
    tma: str
    patient: str
    n_cells: int
    n_labeled_cells: int
    n_domains: int


def _find_entry(archive: ZipFile, basename: str) -> str:
    matches = [name for name in archive.namelist() if Path(name).name == basename]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {basename!r} in the archive, found {len(matches)}"
        )
    return matches[0]


@lru_cache(maxsize=4)
def _read_metadata_cached(archive_path: str) -> pd.DataFrame:
    path = Path(archive_path).resolve()
    with ZipFile(path) as archive:
        entry = _find_entry(archive, _METADATA_BASENAME)
        with archive.open(entry) as handle:
            metadata = pd.read_csv(
                handle,
                usecols=list(_METADATA_COLUMNS),
                dtype={
                    "CellID": str,
                    "File Name": str,
                    "Region": str,
                    "TMA_AB": str,
                    "patients": str,
                    "ClusterName": str,
                    "neighborhood number final": str,
                    "neighborhood name": str,
                },
                low_memory=False,
            )
    metadata["Region"] = metadata["Region"].str.strip()
    metadata["TMA_AB"] = metadata["TMA_AB"].str.strip().str.upper()
    metadata["sample_id"] = metadata["File Name"].str.strip()
    metadata["domain_name"] = metadata["neighborhood name"].fillna("").str.strip()
    metadata["is_labeled"] = ~metadata["domain_name"].str.upper().isin(
        _MISSING_DOMAIN_NAMES
    )
    return metadata


def _metadata(archive_path: str | Path) -> pd.DataFrame:
    # Return a shallow copy so callers cannot mutate the cached frame.
    return _read_metadata_cached(str(Path(archive_path).resolve())).copy(deep=False)


@lru_cache(maxsize=4)
def _read_feature_names_cached(archive_path: str) -> tuple[str, ...]:
    """Read marker names in the exact order used by the archived feature arrays."""
    path = Path(archive_path).resolve()
    with ZipFile(path) as archive:
        entry = _find_entry(archive, _METADATA_BASENAME)
        with archive.open(entry) as handle:
            header = handle.readline().decode("utf-8-sig")
    columns = next(csv.reader([header]))
    return tuple(column for column in columns if "Cyc" in column)


def crc_feature_names(
    archive_path: str | Path,
    *,
    exclude_nuclear_dyes: bool = False,
    nuclear_dye_policy: str = "include",
) -> tuple[str, ...]:
    names = _read_feature_names_cached(str(Path(archive_path).resolve()))
    policy = _resolve_nuclear_dye_policy(
        nuclear_dye_policy,
        exclude_nuclear_dyes=exclude_nuclear_dyes,
    )
    excluded_tokens = _excluded_nuclear_dye_tokens(policy)
    if excluded_tokens:
        names = tuple(
            name for name in names
            if not any(token in name.upper() for token in excluded_tokens)
        )
    return names


def crc_cell_type_names(archive_path: str | Path) -> tuple[str, ...]:
    """Return the deterministic phenotype ontology used for one-hot input."""
    metadata = _metadata(archive_path)
    return tuple(
        sorted(
            value
            for value in metadata["ClusterName"]
            .fillna("")
            .astype(str)
            .str.strip()
            .unique()
            if value and value.upper() not in _MISSING_DOMAIN_NAMES
        )
    )


def _resolve_nuclear_dye_policy(
    nuclear_dye_policy: str,
    *,
    exclude_nuclear_dyes: bool,
) -> str:
    """Resolve the new three-way policy while preserving the legacy flag."""
    policy = str(nuclear_dye_policy).strip().lower()
    if policy not in _NUCLEAR_DYE_POLICIES:
        valid = ", ".join(sorted(_NUCLEAR_DYE_POLICIES))
        raise ValueError(f"nuclear_dye_policy must be one of: {valid}")
    if exclude_nuclear_dyes:
        if policy != "include":
            raise ValueError(
                "Set either exclude_nuclear_dyes=true or nuclear_dye_policy, not both"
            )
        return "exclude_all"
    return policy


def _excluded_nuclear_dye_tokens(policy: str) -> tuple[str, ...]:
    if policy == "exclude_draq5":
        return ("DRAQ5",)
    if policy == "exclude_all":
        return _NUCLEAR_DYE_TOKENS
    return ()


def list_crc_samples(archive_path: str | Path) -> list[CRCSampleSummary]:
    """Return deterministic per-ROI sizes and available domain counts."""
    metadata = _metadata(archive_path)
    summaries: list[CRCSampleSummary] = []
    for sample_id, frame in metadata.groupby("sample_id", sort=True):
        labeled = frame.loc[frame["is_labeled"]]
        patient_values = frame["patients"].dropna().astype(str).unique()
        patient = patient_values[0] if len(patient_values) else "unknown"
        summaries.append(
            CRCSampleSummary(
                sample_id=str(sample_id),
                region=str(frame["Region"].iloc[0]),
                tma=str(frame["TMA_AB"].iloc[0]),
                patient=patient,
                n_cells=int(len(frame)),
                n_labeled_cells=int(len(labeled)),
                n_domains=int(labeled["domain_name"].nunique()),
            )
        )
    return summaries


def load_crc_codex_sample(
    archive_path: str | Path,
    sample_id: str,
    *,
    drop_unannotated: bool = True,
    max_cells: Optional[int] = None,
    seed: int = 0,
    feature_mode: str = "protein",
    exclude_nuclear_dyes: bool = False,
    nuclear_dye_policy: str = "include",
) -> SpatialData:
    """Load one ``regNNN_A/B`` ROI from the CRC ZIP archive.

    The feature array and metadata rows are expected to share the order used by
    the supplied preprocessing scripts.  A strict row-count check prevents a
    silent mismatch.  When requested, deterministic subsampling is applied
    only after removing unannotated cells.
    """
    archive_path = Path(archive_path).resolve()
    sample_id = str(sample_id).strip()
    metadata = _metadata(archive_path)
    sample = metadata.loc[metadata["sample_id"] == sample_id].copy()
    if sample.empty:
        available = ", ".join(frame.sample_id for frame in list_crc_samples(archive_path)[:8])
        raise KeyError(f"Unknown CRC sample {sample_id!r}; examples: {available}")

    feature_basename = f"{sample_id}_features.npy"
    with ZipFile(archive_path) as archive:
        feature_entry = _find_entry(archive, feature_basename)
        features = np.load(BytesIO(archive.read(feature_entry)), allow_pickle=False)
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"{feature_basename} must be two-dimensional")
    if len(features) != len(sample):
        raise ValueError(
            f"Feature/metadata mismatch for {sample_id}: "
            f"{len(features)} arrays versus {len(sample)} rows"
        )

    keep = np.ones(len(sample), dtype=bool)
    if drop_unannotated:
        keep &= sample["is_labeled"].to_numpy(dtype=bool)
    selected = np.flatnonzero(keep)
    if max_cells is not None and len(selected) > int(max_cells):
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(selected, size=int(max_cells), replace=False))
    if len(selected) < 3:
        raise ValueError(f"CRC sample {sample_id} has fewer than three selected cells")

    sample = sample.iloc[selected].reset_index(drop=True)
    features = features[selected]
    feature_mode = str(feature_mode).strip().lower()
    if feature_mode not in {"protein", "cell_type", "protein_plus_cell_type"}:
        raise ValueError(
            "feature_mode must be 'protein', 'cell_type', or 'protein_plus_cell_type'"
        )

    dye_policy = _resolve_nuclear_dye_policy(
        nuclear_dye_policy,
        exclude_nuclear_dyes=exclude_nuclear_dyes,
    )
    excluded_tokens = _excluded_nuclear_dye_tokens(dye_policy)
    if excluded_tokens:
        all_names = _read_feature_names_cached(str(archive_path))
        if len(all_names) != features.shape[1]:
            raise ValueError(
                f"CRC feature-name mismatch: {len(all_names)} names for "
                f"{features.shape[1]} archived columns"
            )
        keep_marker = np.asarray(
            [
                not any(token in name.upper() for token in excluded_tokens)
                for name in all_names
            ],
            dtype=bool,
        )
        features = features[:, keep_marker]

    if feature_mode in {"cell_type", "protein_plus_cell_type"}:
        all_cell_types = crc_cell_type_names(archive_path)
        cell_type_to_index = {name: index for index, name in enumerate(all_cell_types)}
        sample_cell_types = sample["ClusterName"].fillna("").astype(str).str.strip()
        one_hot = np.zeros((len(sample), len(all_cell_types)), dtype=np.float32)
        for row, name in enumerate(sample_cell_types):
            if name in cell_type_to_index:
                one_hot[row, cell_type_to_index[name]] = 1.0
        if feature_mode == "cell_type":
            features = one_hot
        else:
            features = np.concatenate([features, one_hot], axis=1)
    spatial = sample[["X:X", "Y:Y"]].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all() or not np.isfinite(spatial).all():
        raise ValueError(f"CRC sample {sample_id} contains non-finite values")

    domain_names = sample["domain_name"].astype(str).to_numpy()
    categories = sorted(np.unique(domain_names).tolist())
    category_to_index = {name: index for index, name in enumerate(categories)}
    labels = np.asarray([category_to_index[name] for name in domain_names], dtype=np.int64)
    obs_names = np.asarray(
        [f"{sample_id}:{cell_id}" for cell_id in sample["CellID"].astype(str)],
        dtype=str,
    )
    return SpatialData(
        expression=features,
        spatial=spatial,
        labels=labels,
        obs_names=obs_names,
        label_names=categories,
    )
