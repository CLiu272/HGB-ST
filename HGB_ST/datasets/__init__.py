"""Dataset adapters for external spatial benchmarks."""

from .crc_codex import (
    CRCSampleSummary,
    crc_cell_type_names,
    crc_feature_names,
    list_crc_samples,
    load_crc_codex_sample,
)
from .codex_spleen import (
    CODEXSpleenTileSummary,
    list_codex_spleen_tiles,
    load_codex_spleen_tile,
)

__all__ = [
    "CRCSampleSummary",
    "crc_cell_type_names",
    "crc_feature_names",
    "list_crc_samples",
    "load_crc_codex_sample",
    "CODEXSpleenTileSummary",
    "list_codex_spleen_tiles",
    "load_codex_spleen_tile",
]
