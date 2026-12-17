"""Construção de mapas interativos com Folium para visualização dos problemas urbanos."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import html
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import folium
from folium.plugins import HeatMap, MarkerCluster

from src.config import (
    CATEGORIES,
    DEFAULT_MAP_CENTER,
    DEFAULT_MAP_ZOOM,
    UPLOADS_DIR,
)
from src.geo_utils import validate_coordinates

BRT_TZ = ZoneInfo("America/Sao_Paulo")

PUBLIC_POPUP_STATUS: dict[str, str] = {
    "auto_aprovado": "Confirmado",
    "aprovado": "Confirmado",
    "corrigido": "Confirmado",
    "pendente": "Em análise",
    "rejeitado": "Descartado",
    "sem_ocorrencias": "Sem problemas identificados",
}


def _primary_category(occurrence: dict[str, Any]) -> str | None:
    detections = occurrence.get("detections", [])
    valid = [
        d for d in detections if (d.get("corrected_category") or d.get("category")) != "nenhum"
    ]
    if not valid:
        return None
    best = max(valid, key=lambda d: float(d.get("confidence", 0.0)))
    return best.get("corrected_category") or best.get("category")


def _format_popup_date(iso_str: str | None) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(BRT_TZ).strftime("%d/%m/%Y")
    except ValueError:
        return str(iso_str)


def _thumbnail_data_uri(filename: str | None) -> str:
    """Gera miniatura JPEG leve em base64 para exibir no popup do mapa."""
    if not filename:
        return ""
    img_path = UPLOADS_DIR / filename
    if not img_path.exists():
        return ""
    img = cv2.imread(str(img_path))
    if img is None:
        return ""
    h, w = img.shape[:2]
    max_w = 220
    if w > max_w:
        scale = max_w / float(w)
        img = cv2.resize(img, (max_w, max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_occurrences_map(
    occurrences: list[dict[str, Any]],
    *,
    center: tuple[float, float] | None = None,
    zoom: int = DEFAULT_MAP_ZOOM,
    show_heatmap: bool = False,
    cluster_markers: bool = False,
) -> folium.Map:
    """Gera um mapa Folium (OpenStreetMap) com marcadores por categoria e situação."""
    geo_occurrences = [
        o for o in occurrences if validate_coordinates(o.get("latitude"), o.get("longitude"))
    ]

    if center is None:
        if geo_occurrences:
            avg_lat = sum(float(o["latitude"]) for o in geo_occurrences) / len(geo_occurrences)
            avg_lon = sum(float(o["longitude"]) for o in geo_occurrences) / len(geo_occurrences)
            center = (avg_lat, avg_lon)
        else:
            center = DEFAULT_MAP_CENTER

    fmap = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap")

    target_layer: Any = MarkerCluster(name="Problemas").add_to(fmap) if cluster_markers else fmap
    heat_points: list[list[float]] = []

    for occ in geo_occurrences:
        lat = float(occ["latitude"])
        lon = float(occ["longitude"])
        primary_cat = _primary_category(occ)
        spec = CATEGORIES.get(primary_cat or "")

        review_status = occ.get("review_status", "")
        if review_status == "rejeitado":
            marker_color = "lightgray"
            marker_icon = "times"
        elif review_status == "pendente":
            marker_color = "cadetblue"
            marker_icon = "clock-o"
        elif spec:
            marker_color = spec.folium_color
            marker_icon = spec.folium_icon
        else:
            marker_color = "green"
            marker_icon = "check"

        cat_items: list[str] = []
        seen_cats: set[str] = set()
        for det in occ.get("detections", []):
            eff_cat = det.get("corrected_category") or det.get("category")
            if not eff_cat or eff_cat == "nenhum" or eff_cat in seen_cats:
                continue
            seen_cats.add(eff_cat)
            cspec = CATEGORIES.get(eff_cat)
            label = cspec.label if cspec else eff_cat
            color = cspec.color_hex if cspec else "#1351B4"
            cat_items.append(
                f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:6px;'>"
                f"<span style='width:8px;height:8px;border-radius:50%;background:{color};display:inline-block;'></span>"
                f"<b>{html.escape(label)}</b></span>"
            )

        det_html = "".join(cat_items) if cat_items else "<span>Sem problemas identificados</span>"
        address = html.escape(occ.get("address_note") or "Porto Alegre, RS")
        status_label = html.escape(PUBLIC_POPUP_STATUS.get(review_status, "Em análise"))
        date_br = html.escape(_format_popup_date(occ.get("created_at")))

        thumb_uri = _thumbnail_data_uri(occ.get("annotated_filename") or occ.get("image_filename"))
        thumb_html = (
            f"<img src='{thumb_uri}' alt='Foto do problema' "
            f"style='width:100%;max-height:130px;object-fit:cover;border-radius:6px;margin-bottom:8px;' />"
            if thumb_uri
            else ""
        )

        popup_html = f"""
        <div style="font-family:Raleway,sans-serif;min-width:220px;max-width:260px;font-size:12.5px;color:#333333;line-height:1.45;">
            {thumb_html}
            <div style="margin-bottom:6px;">{det_html}</div>
            <div><b>Local:</b> {address}</div>
            <div><b>Situação:</b> {status_label}</div>
            <div style="color:#555555;font-size:11.5px;margin-top:4px;">Registrado em {date_br}</div>
        </div>
        """

        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{spec.label if spec else 'Registro'} — {status_label}",
            icon=folium.Icon(color=marker_color, icon=marker_icon, prefix="fa"),
        ).add_to(target_layer)

        if review_status != "rejeitado" and primary_cat is not None:
            weight = max(0.3, min(1.0, len(occ.get("detections", [])) * 0.45))
            heat_points.append([lat, lon, weight])

    if show_heatmap and heat_points:
        HeatMap(heat_points, radius=24, blur=18, min_opacity=0.35, name="Mapa de calor").add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def build_location_picker_map(latitude: float, longitude: float, zoom: int = 16) -> folium.Map:
    """Cria um mapa Folium (OpenStreetMap) para seleção/ajuste da localização."""
    fmap = folium.Map(location=[latitude, longitude], zoom_start=zoom, tiles="OpenStreetMap")
    folium.Marker(
        location=[latitude, longitude],
        tooltip="Local selecionado (clique no mapa para mover)",
        icon=folium.Icon(color="blue", icon="map-pin", prefix="fa"),
    ).add_to(fmap)
    return fmap
