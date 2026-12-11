"""AnnData loading and expression/spatial preprocessing.

The lightweight HDF5 reader deliberately reads only ``X``, ``obsm/spatial`` and
the requested observation label.  Several public ST files contain very large
dense helper matrices in ``obsm``; loading those matrices is unnecessary for
HGB-ST and can use multiple gigabytes of memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


@dataclass
class SpatialData:
    expression: Any
    spatial: np.ndarray
    labels: Optional[np.ndarray] = None
    obs_names: Optional[np.ndarray] = None
    label_names: Optional[Sequence[str]] = None


@dataclass
class PreprocessedData:
    expression: np.ndarray
    features: np.ndarray
    raw_pca: np.ndarray
    pca_features: np.ndarray
    spatial: np.ndarray
    spatial_scaled: np.ndarray
    labels: Optional[np.ndarray]
    obs_names: np.ndarray
    spot_edge_index: np.ndarray
    spot_edge_weight: np.ndarray


def _as_dense_float32(x: Any) -> np.ndarray:
    if sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def _read_encoded_array(node: Union[h5py.Dataset, h5py.Group]) -> Any:
    if isinstance(node, h5py.Dataset):
        return node[:]
    keys = set(node.keys())
    if {"data", "indices", "indptr"}.issubset(keys):
        shape = tuple(node.attrs.get("shape", ()))
        if not shape:
            shape = (len(node["indptr"]) - 1, int(np.max(node["indices"][:])) + 1)
        encoding = str(node.attrs.get("encoding-type", "csr_matrix"))
        cls = sparse.csc_matrix if "csc" in encoding else sparse.csr_matrix
        matrix = cls(
            (node["data"][:], node["indices"][:], node["indptr"][:]), shape=shape
        )
        return matrix
    raise ValueError(f"Unsupported h5ad array encoding at {node.name}")


def _decode_strings(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values]
    )


def _read_obs_column(obs: h5py.Group, key: str) -> tuple[np.ndarray, Optional[list[str]]]:
    node = obs[key]
    if isinstance(node, h5py.Dataset):
        values = node[:]
        category_reference = node.attrs.get("categories")
        if category_reference is not None:
            categories = _decode_strings(obs.file[category_reference][:]).tolist()
            return np.asarray(values, dtype=np.int64), categories
        if values.dtype.kind in {"S", "O", "U"}:
            values = _decode_strings(values)
        return np.asarray(values), None
    if "codes" in node and "categories" in node:
        codes = np.asarray(node["codes"][:], dtype=np.int64)
        categories = _decode_strings(node["categories"][:]).tolist()
        return codes, categories
    raise ValueError(f"Unsupported observation encoding for {key!r}")


def _load_h5ad_lightweight(path: Path, label_key: Optional[str]) -> SpatialData:
    with h5py.File(str(path), "r") as handle:
        expression = _read_encoded_array(handle["X"])
        if sparse.issparse(expression):
            expression = expression.astype(np.float32)
        else:
            expression = _as_dense_float32(expression)
        if "obsm/spatial" not in handle:
            raise KeyError("AnnData object must contain adata.obsm['spatial']")
        spatial_xy = np.asarray(handle["obsm/spatial"][:], dtype=np.float32)
        obs = handle["obs"]
        if label_key is None:
            candidates = (
                "ground",
                "ground_truth",
                "GroundTruth",
                "domain",
                "cluster",
                "label",
            )
            label_key = next((name for name in candidates if name in obs), None)
        labels = None
        label_names = None
        if label_key is not None and label_key in obs:
            labels, label_names = _read_obs_column(obs, label_key)
        index_key = str(obs.attrs.get("_index", "_index"))
        if index_key in obs:
            obs_names = _decode_strings(obs[index_key][:])
        elif "_index" in obs:
            obs_names = _decode_strings(obs["_index"][:])
        else:
            obs_names = np.asarray([f"spot_{i}" for i in range(expression.shape[0])])
    return SpatialData(expression, spatial_xy, labels, obs_names, label_names)


def _encode_metadata_labels(values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    text = np.asarray(values).astype(str)
    categories, labels = np.unique(text, return_inverse=True)
    return labels.astype(np.int64), categories.tolist()


def _load_visium_directory(path: Path, label_key: Optional[str]) -> SpatialData:
    """Read a Space Ranger/Visium directory without requiring Scanpy.

    Expression remains sparse until preprocessing.  When a project-level
    ``metadata.tsv`` supplies scaled coordinates and annotations (as in
    STDatasets), those fields take precedence over the raw position table.
    """
    matrix_candidates = sorted(path.glob("filtered_feature_bc_matrix*.h5"))
    if not matrix_candidates:
        raise FileNotFoundError(
            f"No filtered_feature_bc_matrix*.h5 found in Visium directory: {path}"
        )
    matrix_path = matrix_candidates[0]
    with h5py.File(str(matrix_path), "r") as handle:
        matrix_group = handle["matrix"]
        shape = tuple(int(v) for v in matrix_group["shape"][:])
        genes_by_spots = sparse.csc_matrix(
            (
                matrix_group["data"][:],
                matrix_group["indices"][:],
                matrix_group["indptr"][:],
            ),
            shape=shape,
            dtype=np.float32,
        )
        expression = genes_by_spots.T.tocsr()
        obs_names = _decode_strings(matrix_group["barcodes"][:])

    metadata_path = path / "metadata.tsv"
    metadata: Optional[pd.DataFrame] = None
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path, sep="\t", index_col=0)
        metadata.index = metadata.index.astype(str)

    spatial_xy: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None
    label_names: Optional[list[str]] = None
    if metadata is not None:
        aligned = metadata.reindex(obs_names)
        if {"scaled_x", "scaled_y"}.issubset(aligned.columns):
            spatial_xy = aligned[["scaled_x", "scaled_y"]].to_numpy(dtype=np.float32)
        candidates = (
            "ground",
            "ground_truth",
            "GroundTruth",
            "fine_annot_type",
            "annot_type",
            "annotation",
            "domain",
            "cluster",
            "label",
        )
        selected_label = label_key or next(
            (name for name in candidates if name in aligned.columns), None
        )
        if selected_label is not None:
            if selected_label not in aligned.columns:
                raise KeyError(
                    f"Label column {selected_label!r} not found in {metadata_path}"
                )
            if aligned[selected_label].isna().any():
                missing = int(aligned[selected_label].isna().sum())
                raise ValueError(
                    f"{missing} matrix barcodes have no {selected_label!r} metadata"
                )
            labels, label_names = _encode_metadata_labels(
                aligned[selected_label].to_numpy()
            )

    if spatial_xy is None:
        position_candidates = (
            path / "spatial" / "tissue_positions.csv",
            path / "spatial" / "tissue_positions_list.csv",
        )
        positions_path = next((p for p in position_candidates if p.exists()), None)
        if positions_path is None:
            raise FileNotFoundError(f"No Visium tissue position file found under {path}")
        positions = pd.read_csv(positions_path, header=None)
        if str(positions.iloc[0, 0]).lower() in {"barcode", "barcodes"}:
            positions = pd.read_csv(positions_path)
            positions = positions.set_index(positions.columns[0])
            pixel_columns = [
                name
                for name in positions.columns
                if "pxl" in str(name).lower() or "pixel" in str(name).lower()
            ]
            if len(pixel_columns) < 2:
                raise ValueError(f"Could not identify pixel coordinates in {positions_path}")
            aligned_positions = positions.reindex(obs_names)
            spatial_xy = aligned_positions[pixel_columns[-2:]].to_numpy(dtype=np.float32)
        else:
            positions = positions.set_index(0)
            aligned_positions = positions.reindex(obs_names)
            spatial_xy = aligned_positions[[5, 4]].to_numpy(dtype=np.float32)

    if not np.isfinite(spatial_xy).all():
        raise ValueError("Some matrix barcodes have missing spatial coordinates")
    return SpatialData(expression, spatial_xy, labels, obs_names, label_names)


def _load_anndata_object(adata: Any, label_key: Optional[str]) -> SpatialData:
    if "spatial" not in adata.obsm:
        raise KeyError("AnnData object must contain adata.obsm['spatial']")
    if label_key is None:
        candidates = ("ground", "ground_truth", "GroundTruth", "domain", "cluster", "label")
        label_key = next((name for name in candidates if name in adata.obs.columns), None)
    labels = None
    label_names = None
    if label_key is not None and label_key in adata.obs.columns:
        series = adata.obs[label_key]
        if hasattr(series.dtype, "categories"):
            label_names = [str(v) for v in series.dtype.categories]
            labels = series.cat.codes.to_numpy()
        else:
            values = series.to_numpy()
            _, labels = np.unique(values.astype(str), return_inverse=True)
    return SpatialData(
        _as_dense_float32(adata.X),
        np.asarray(adata.obsm["spatial"], dtype=np.float32),
        labels,
        np.asarray(adata.obs_names.astype(str)),
        label_names,
    )


def load_spatial_data(
    source: Union[str, Path, Any],
    label_key: Optional[str] = None,
    max_spots: Optional[int] = None,
    seed: int = 0,
) -> SpatialData:
    """Load a path or AnnData-like object into a compact in-memory container."""
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Spatial data file not found: {path}")
        if path.is_dir():
            data = _load_visium_directory(path, label_key)
        else:
            data = _load_h5ad_lightweight(path, label_key)
    else:
        data = _load_anndata_object(source, label_key)

    if data.expression.shape[0] != data.spatial.shape[0]:
        raise ValueError("Expression and spatial matrices have different spot counts")
    if data.spatial.ndim != 2 or data.spatial.shape[1] < 2:
        raise ValueError("Spatial coordinates must have shape (n_spots, >=2)")
    data.spatial = data.spatial[:, :2]

    if max_spots is not None and data.expression.shape[0] > max_spots:
        rng = np.random.default_rng(seed)
        take = np.sort(rng.choice(data.expression.shape[0], max_spots, replace=False))
        data.expression = data.expression[take]
        data.spatial = data.spatial[take]
        data.obs_names = data.obs_names[take] if data.obs_names is not None else None
        data.labels = data.labels[take] if data.labels is not None else None
    return data


def _knn_edges(coordinates: np.ndarray, n_neighbors: int) -> tuple[np.ndarray, np.ndarray]:
    n_neighbors = max(1, min(int(n_neighbors), len(coordinates) - 1))
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(coordinates)
    distances, indices = nn.kneighbors(coordinates)
    source = np.repeat(np.arange(len(coordinates)), n_neighbors)
    target = indices[:, 1:].reshape(-1)
    distance = distances[:, 1:].reshape(-1)
    sigma = max(float(np.median(distance)), 1e-6)
    weights = np.exp(-0.5 * (distance / sigma) ** 2)

    pairs: dict[tuple[int, int], float] = {}
    for i, j, weight in zip(source, target, weights):
        pairs[(int(i), int(j))] = max(pairs.get((int(i), int(j)), 0.0), float(weight))
        pairs[(int(j), int(i))] = max(pairs.get((int(j), int(i)), 0.0), float(weight))
    for i in range(len(coordinates)):
        pairs[(i, i)] = 1.0
    edge_index = np.asarray(list(pairs.keys()), dtype=np.int64).T
    edge_weight = np.asarray(list(pairs.values()), dtype=np.float32)
    return edge_index, edge_weight


def _diffuse(features: np.ndarray, edge_index: np.ndarray, weights: np.ndarray) -> np.ndarray:
    row, col = edge_index
    adjacency = sparse.coo_matrix((weights, (row, col)), shape=(len(features), len(features))).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    transition = sparse.diags(1.0 / np.maximum(degree, 1e-8)) @ adjacency
    return np.asarray(transition @ features, dtype=np.float32)


def preprocess_data(
    data: SpatialData,
    n_components: int = 50,
    spatial_neighbors: int = 6,
    diffusion_steps: int = 1,
    normalize_counts: Union[bool, str] = "auto",
    max_input_genes: Optional[int] = 3000,
    seed: int = 0,
) -> PreprocessedData:
    """Normalize (when needed), PCA-reduce and gently spatially denoise expression."""
    if sparse.issparse(data.expression):
        matrix = data.expression.tocsr().astype(np.float32)
        data_max = float(matrix.data.max()) if matrix.nnz else 0.0
        data_mean = float(matrix.sum()) / max(1, matrix.shape[0] * matrix.shape[1])
    else:
        matrix = np.nan_to_num(_as_dense_float32(data.expression), copy=False)
        data_max = float(np.nanmax(matrix))
        data_mean = float(np.nanmean(matrix))
    should_normalize = bool(normalize_counts)
    if normalize_counts == "auto":
        should_normalize = data_max > 30.0 or data_mean > 3.0
    if should_normalize:
        if sparse.issparse(matrix):
            library = np.asarray(matrix.sum(axis=1)).reshape(-1)
            matrix = sparse.diags(1e4 / np.maximum(library, 1.0)) @ matrix
            matrix = matrix.tocsr().astype(np.float32)
            matrix.data = np.log1p(matrix.data)
        else:
            library = np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
            matrix = np.log1p(matrix / library * 1e4).astype(np.float32)

    if max_input_genes is not None and matrix.shape[1] > int(max_input_genes):
        if sparse.issparse(matrix):
            mean = np.asarray(matrix.mean(axis=0)).reshape(-1)
            second_moment = np.asarray(matrix.power(2).mean(axis=0)).reshape(-1)
            variance = np.maximum(second_moment - mean * mean, 0.0)
        else:
            variance = np.var(matrix, axis=0)
        keep = np.argpartition(variance, -int(max_input_genes))[-int(max_input_genes):]
        keep.sort()
        matrix = matrix[:, keep]

    expression = _as_dense_float32(matrix)

    components = max(2, min(int(n_components), expression.shape[0] - 1, expression.shape[1]))
    raw_pca = PCA(n_components=components, random_state=seed).fit_transform(expression).astype(np.float32)
    pca_features = StandardScaler().fit_transform(raw_pca).astype(np.float32)
    spatial_scaled = StandardScaler().fit_transform(data.spatial).astype(np.float32)
    edge_index, edge_weight = _knn_edges(spatial_scaled, spatial_neighbors)
    features = pca_features
    for _ in range(max(0, int(diffusion_steps))):
        features = _diffuse(features, edge_index, edge_weight)

    obs_names = data.obs_names
    if obs_names is None:
        obs_names = np.asarray([f"spot_{i}" for i in range(len(expression))])
    return PreprocessedData(
        expression=expression,
        features=np.asarray(features, dtype=np.float32),
        raw_pca=raw_pca,
        pca_features=pca_features,
        spatial=np.asarray(data.spatial, dtype=np.float32),
        spatial_scaled=spatial_scaled,
        labels=None if data.labels is None else np.asarray(data.labels),
        obs_names=np.asarray(obs_names),
        spot_edge_index=edge_index,
        spot_edge_weight=edge_weight,
    )
