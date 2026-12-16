"""Testes unitários do detector OpenCV, anotação de imagens e utilitários geográficos."""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
import pytest

from src.detector import SidewalkDetector, annotate_image
from src.geo_utils import (
    geocode_address,
    occurrences_to_geojson,
    reverse_geocode,
    search_addresses,
    validate_coordinates,
)
from src.macvi import Detection
from src.map_builder import build_occurrences_map


def test_opencv_fallback_detects_synthetic_pavement_damage() -> None:
    # Cria uma calçada sintética cinza com um "buraco" escuro texturizado no centro
    img = np.full((480, 640, 3), 185, dtype=np.uint8)
    cv2.ellipse(img, (320, 330), (75, 45), 0, 0, 360, (35, 35, 35), -1)
    cv2.line(img, (250, 330), (390, 325), (15, 15, 15), 3)
    cv2.line(img, (290, 295), (345, 365), (15, 15, 15), 3)

    detector = SidewalkDetector(mode="opencv_fallback")
    outcome = detector.detect(img, conf_threshold=0.25, run_tta_flip=True)

    assert outcome.active_mode == "opencv_fallback"
    assert len(outcome.detections) >= 1
    assert any(d.category == "pavimento_danificado" for d in outcome.detections)

    annotated = annotate_image(img, outcome.detections)
    assert annotated.shape == img.shape
    assert not np.array_equal(annotated, img)


def test_geojson_export_and_map_builder() -> None:
    assert validate_coordinates(-23.55, -46.63) is True
    assert validate_coordinates(95.0, 0.0) is False

    sample_occ = [
        {
            "id": 1,
            "created_at": "2026-12-01T22:00:00+00:00",
            "latitude": -23.5614,
            "longitude": -46.6558,
            "address_note": "Av. Paulista",
            "model_mode": "custom_yolo",
            "macvi_status": "aprovado_auto",
            "macvi_trust_score": 0.91,
            "review_status": "auto_aprovado",
            "reviewer_notes": "",
            "detections": [
                Detection("pavimento_danificado", 0.9, (10, 20, 100, 120)).to_dict()
            ],
        }
    ]

    geojson = occurrences_to_geojson(sample_occ)
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 1
    assert geojson["features"][0]["geometry"]["coordinates"] == [-46.6558, -23.5614]

    fmap = build_occurrences_map(sample_occ, show_heatmap=True)
    rendered_html = fmap.get_root().render()
    assert "Av. Paulista" in rendered_html


class _FakeHttpResponse:
    def __init__(self, payload: Any) -> None:
        self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def test_geocode_and_reverse_geocode_with_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(req: Any, timeout: float = 5.0) -> _FakeHttpResponse:
        url = req.full_url
        if "/search?" in url:
            return _FakeHttpResponse(
                [
                    {
                        "lat": "-30.027475",
                        "lon": "-51.228275",
                        "display_name": "Mercado Público, Porto Alegre, RS, Brasil",
                        "address": {
                            "amenity": "Mercado Público",
                            "road": "Avenida Borges de Medeiros",
                            "house_number": "1",
                            "suburb": "Centro Histórico",
                            "city": "Porto Alegre",
                        },
                    }
                ]
            )
        return _FakeHttpResponse(
            {
                "display_name": "Avenida Ipiranga, Porto Alegre, RS, Brasil",
                "address": {
                    "road": "Avenida Ipiranga",
                    "suburb": "Menino Deus",
                    "city": "Porto Alegre",
                },
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    found = geocode_address("Mercado Público")
    assert found is not None
    assert found["latitude"] == -30.027475
    assert found["longitude"] == -51.228275
    assert "Mercado Público" in found["short_address"]
    assert "Centro Histórico" in found["short_address"]

    rev = reverse_geocode(-30.043912, -51.219420)
    assert rev == "Avenida Ipiranga, Menino Deus, Porto Alegre"

    def raise_net_error(req: Any, timeout: float = 5.0) -> Any:
        raise OSError("network down")

    monkeypatch.setattr("urllib.request.urlopen", raise_net_error)
    assert geocode_address("Av. Borges de Medeiros") is None
    assert reverse_geocode(-30.03, -51.22) is None


def test_search_addresses_deduplicates_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=5.0: _FakeHttpResponse(
            [
                {
                    "lat": "-30.033737",
                    "lon": "-51.227975",
                    "display_name": "Av. Borges de Medeiros, Centro Histórico, Porto Alegre",
                    "address": {
                        "road": "Avenida Borges de Medeiros",
                        "suburb": "Centro Histórico",
                        "city": "Porto Alegre",
                    },
                },
                {
                    "lat": "-30.036948",
                    "lon": "-51.228168",
                    "display_name": "Av. Borges de Medeiros, Centro Histórico, Porto Alegre",
                    "address": {
                        "road": "Avenida Borges de Medeiros",
                        "suburb": "Centro Histórico",
                        "city": "Porto Alegre",
                    },
                },
                {
                    "lat": "-30.045051",
                    "lon": "-51.228982",
                    "display_name": "Av. Borges de Medeiros, Praia de Belas, Porto Alegre",
                    "address": {
                        "road": "Avenida Borges de Medeiros",
                        "suburb": "Praia de Belas",
                        "city": "Porto Alegre",
                    },
                },
            ]
        ),
    )

    results = search_addresses("Borges de Medeiros", limit=5)
    assert len(results) == 2
    assert results[0]["short_address"] == "Avenida Borges de Medeiros, Centro Histórico, Porto Alegre"
    assert results[1]["short_address"] == "Avenida Borges de Medeiros, Praia de Belas, Porto Alegre"
    assert search_addresses("   ") == []
