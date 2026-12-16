"""Modelos de dados compartilhados entre os módulos de detecção, auditoria e IA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Detection:
    """Representa uma ocorrência detectada em uma imagem de calçada."""

    category: str
    confidence: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) em pixels
    source_label: str = ""
    is_uncertain: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "source_label": self.source_label,
            "is_uncertain": bool(self.is_uncertain),
        }
