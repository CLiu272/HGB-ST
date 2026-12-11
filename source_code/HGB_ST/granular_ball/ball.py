"""Granular-ball data structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class GranularBall:
    id: int
    level: int
    member_indices: np.ndarray
    parent: Optional[int] = None
    children: list[int] = field(default_factory=list)
    center_expression: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    center_position: np.ndarray = field(default_factory=lambda: np.empty(2, dtype=np.float32))
    radius: float = 0.0
    boundary_score: float = 0.0
    feature_vector: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    @property
    def size(self) -> int:
        return int(len(self.member_indices))

    def summary(self) -> dict:
        return {
            "id": self.id,
            "level": self.level,
            "size": self.size,
            "parent": self.parent,
            "children": list(self.children),
            "radius": float(self.radius),
            "boundary_score": float(self.boundary_score),
        }

