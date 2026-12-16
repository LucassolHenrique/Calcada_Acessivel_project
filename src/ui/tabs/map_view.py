"""Aba 2 — Mapa interativo de problemas de acessibilidade urbana (Folium)."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import CATEGORIES, CATEGORY_KEYS, REVIEW_STATUS_LABELS
from src.database import OccurrenceDatabase
from src.map_builder import build_occurrences_map
from src.ui.components import render_section_header


def tab_map_view(db: OccurrenceDatabase) -> None:
    render_section_header(
        "GEOPROCESSAMENTO // FOLIUM",
        "Mapa de Problemas de Acessibilidade Urbana",
        "Visualize pontos críticos, agrupe marcadores ou ative o mapa de calor para priorização de manutenção.",
    )

    with st.container(border=True):
        f1, f2 = st.columns(2, gap="medium")
        selected_cats = f1.multiselect(
            "Filtrar categorias",
            options=CATEGORY_KEYS,
            default=CATEGORY_KEYS,
            format_func=lambda k: CATEGORIES[k].label,
        )
        status_options = list(REVIEW_STATUS_LABELS.keys())
        selected_statuses = f2.multiselect(
            "Status de validação",
            options=status_options,
            default=["auto_aprovado", "aprovado", "corrigido", "pendente"],
            format_func=lambda k: REVIEW_STATUS_LABELS[k],
        )
        f3, f4, _ = st.columns([1.2, 1.2, 2.6])
        show_heatmap = f3.checkbox("Mapa de calor", value=False)
        cluster_markers = f4.checkbox("Agrupar pinos", value=False)

    occurrences = db.list_occurrences(
        categories=selected_cats if selected_cats else None,
        review_statuses=selected_statuses if selected_statuses else None,
    )

    st.markdown(
        f"""
        <div class="legend-strip">
            <span class="mono" style="color: #F1F5F9; font-weight: 600;">EXIBINDO: {len(occurrences)} OCORRÊNCIA(S)</span>
            <span class="legend-item"><span class="status-dot" style="background: #E53935;"></span>Pavimento Danificado</span>
            <span class="legend-item"><span class="status-dot" style="background: #FB8C00;"></span>Desnível</span>
            <span class="legend-item"><span class="status-dot" style="background: #8E24AA;"></span>Obstáculo</span>
            <span class="legend-item"><span class="status-dot" style="background: #5F9EA0;"></span>Em revisão MACVI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fmap = build_occurrences_map(
        occurrences,
        show_heatmap=show_heatmap,
        cluster_markers=cluster_markers,
    )
    st_folium(fmap, height=520, width=None, key="urban_occurrences_map", returned_objects=[])

    if occurrences:
        rows = []
        for occ in occurrences:
            cats = sorted(
                {
                    CATEGORIES[c].label if c in CATEGORIES else c
                    for d in occ["detections"]
                    for c in [d.get("corrected_category") or d.get("category")]
                    if c != "nenhum"
                }
            )
            rows.append(
                {
                    "ID": occ["id"],
                    "Data (UTC)": occ["created_at"],
                    "Local": occ["address_note"] or "—",
                    "Categorias": ", ".join(cats) if cats else "Sem detecções",
                    "Detecções": len(occ["detections"]),
                    "Score MACVI": f"{occ['macvi_trust_score']:.0%}",
                    "Status": REVIEW_STATUS_LABELS.get(occ["review_status"], occ["review_status"]),
                    "Latitude": occ["latitude"],
                    "Longitude": occ["longitude"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info(
            "Nenhuma ocorrência corresponde aos filtros atuais. "
            "Envie uma foto na aba Analisar Calçada ou carregue dados demonstrativos em Painel & Dados."
        )
