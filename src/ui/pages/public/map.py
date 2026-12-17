"""Mapa público de acessibilidade em calçadas com filtros em pílulas e lista em cards."""

from __future__ import annotations

import html
import math
from typing import Any

import cv2
import streamlit as st
from streamlit_folium import st_folium

from src.config import CATEGORIES, CATEGORY_KEYS, UPLOADS_DIR
from src.map_builder import build_occurrences_map
from src.ui import copy, layout
from src.ui.components import (
    category_chips_html,
    get_database,
    render_empty_state,
    render_status_badge,
)

ITEMS_PER_PAGE = 10


def _effective_categories(occ: dict[str, Any]) -> list[str]:
    return [
        d.get("corrected_category") or d.get("category")
        for d in occ.get("detections", [])
        if (d.get("corrected_category") or d.get("category")) not in (None, "", "nenhum")
    ]


def _render_category_legend_inline() -> None:
    items = []
    for key in CATEGORY_KEYS:
        spec = CATEGORIES[key]
        items.append(
            f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:16px;font-size:0.875rem;color:#333333;">'
            f'<span class="ca-dot" style="background-color:{spec.color_hex};" aria-hidden="true"></span>'
            f'{html.escape(spec.label)}</span>'
        )
    st.html(f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:4px;">{"".join(items)}</div>')


def render() -> None:
    layout.breadcrumb(["Início", "Mapa"])
    layout.page_title(copy.MAP_PAGE_TITLE, copy.MAP_PAGE_SUBTITLE)

    db = get_database()

    # Barra de filtros em card branco
    with st.container(border=True):
        f_cat, f_status, f_toggles = st.columns([1.4, 1.3, 1.0], gap="medium")

        with f_cat:
            selected_cats = st.pills(
                "Categoria",
                options=CATEGORY_KEYS,
                default=CATEGORY_KEYS,
                selection_mode="multi",
                format_func=lambda k: CATEGORIES[k].label,
                key="map_filter_cats",
            )

        with f_status:
            status_options = list(copy.PUBLIC_STATUS_GROUPS.keys())
            selected_status_labels = st.pills(
                "Situação",
                options=status_options,
                default=["Confirmado", "Em análise"],
                selection_mode="multi",
                key="map_filter_statuses",
            )

        with f_toggles:
            show_heatmap = st.toggle("Mapa de calor", value=False, key="map_toggle_heatmap")
            cluster_markers = st.toggle("Agrupar pontos", value=True, key="map_toggle_cluster")

    selected_db_statuses: list[str] = []
    for label in selected_status_labels or []:
        selected_db_statuses.extend(copy.PUBLIC_STATUS_GROUPS.get(label, []))

    occurrences = db.list_occurrences(
        categories=list(selected_cats) if selected_cats else None,
        review_statuses=selected_db_statuses if selected_db_statuses else None,
        limit=500,
    )
    # Se o usuário desmarcou todas as situações, não exibe registros
    if not selected_status_labels:
        occurrences = []

    count_col, legend_col = st.columns([1.2, 2.0], vertical_alignment="center")
    with count_col:
        st.markdown(f"**{copy.map_counter_text(len(occurrences))}**")
    with legend_col:
        _render_category_legend_inline()

    if not occurrences:
        render_empty_state(copy.MAP_EMPTY_TITLE, copy.MAP_EMPTY_BODY, icon="◎")
        b_clear, b_report = st.columns(2)
        with b_clear:
            if st.button("Limpar filtros", use_container_width=True, key="map_clear_filters"):
                st.session_state["map_filter_cats"] = list(CATEGORY_KEYS)
                st.session_state["map_filter_statuses"] = ["Confirmado", "Em análise"]
                st.session_state["map_page_num"] = 1
                st.rerun()
        with b_report:
            pages = st.session_state.get("_pages") or {}
            if "report" in pages:
                st.page_link(pages["report"], label="Relatar um problema", use_container_width=True)
        return

    fmap = build_occurrences_map(
        occurrences,
        show_heatmap=show_heatmap,
        cluster_markers=cluster_markers,
    )
    st_folium(fmap, height=420, width=None, returned_objects=[], key="public_accessibility_map")

    st.write("")
    st.markdown("### Problemas registrados")

    total_pages = max(1, math.ceil(len(occurrences) / ITEMS_PER_PAGE))
    current_page = int(st.session_state.get("map_page_num", 1))
    current_page = min(max(current_page, 1), total_pages)
    start_idx = (current_page - 1) * ITEMS_PER_PAGE
    page_items = occurrences[start_idx : start_idx + ITEMS_PER_PAGE]

    for occ in page_items:
        protocol_code = copy.format_protocol(occ["id"], occ.get("created_at"))
        cats = _effective_categories(occ)
        date_br = copy.format_datetime_br(occ.get("created_at"))
        address = occ.get("address_note") or "Porto Alegre, RS"
        status_badge = render_status_badge(occ.get("review_status", ""))

        with st.container(border=True):
            c_thumb, c_info, c_action = st.columns([0.9, 3.0, 1.0], vertical_alignment="center")
            with c_thumb:
                img_name = occ.get("annotated_filename") or occ.get("image_filename")
                img_path = (UPLOADS_DIR / img_name) if img_name else None
                if img_path and img_path.exists():
                    bgr = cv2.imread(str(img_path))
                    if bgr is not None:
                        st.image(
                            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                            caption=f"Foto do relato {protocol_code}",
                            use_container_width=True,
                        )
                else:
                    st.html(
                        '<div style="background:#F8F8F8;border:1px solid #E6E6E6;border-radius:8px;'
                        'padding:24px 8px;text-align:center;font-size:0.8rem;color:#555555;">Sem foto</div>'
                    )

            with c_info:
                st.html(
                    f"""
                    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:4px;">
                        <span class="ca-mono" style="font-weight:700;color:#071D41;">{html.escape(protocol_code)}</span>
                        {status_badge}
                    </div>
                    {category_chips_html(cats)}
                    <div style="font-size:0.95rem;color:#333333;margin-top:4px;"><strong>Local:</strong> {html.escape(address)}</div>
                    <div style="font-size:0.85rem;color:#555555;margin-top:2px;">Registrado em {html.escape(date_br)}</div>
                    """
                )

            with c_action:
                if st.button("Acompanhar", key=f"map_track_{occ['id']}", use_container_width=True):
                    st.session_state["track_protocol_prefill"] = protocol_code
                    pages = st.session_state.get("_pages") or {}
                    if "track" in pages:
                        st.switch_page(pages["track"])

    if total_pages > 1:
        p_prev, p_info, p_next = st.columns([1, 2, 1], vertical_alignment="center")
        with p_prev:
            if st.button(
                "Anterior",
                disabled=current_page <= 1,
                use_container_width=True,
                key="map_prev_page",
            ):
                st.session_state["map_page_num"] = current_page - 1
                st.rerun()
        with p_info:
            st.html(
                f'<div style="text-align:center;font-size:0.9rem;color:#555555;">'
                f'Página <strong>{current_page}</strong> de <strong>{total_pages}</strong></div>'
            )
        with p_next:
            if st.button(
                "Próxima",
                disabled=current_page >= total_pages,
                use_container_width=True,
                key="map_next_page",
            ):
                st.session_state["map_page_num"] = current_page + 1
                st.rerun()
