"""Aplicação Streamlit — Monitoramento de Acessibilidade Urbana (ODS 11 + MACVI)."""

from __future__ import annotations

import streamlit as st

from src.config import CUSTOM_MODEL_PATH, ensure_directories
from src.gemini_advisor import has_env_api_key
from src.ui.components import get_database, inject_custom_css, render_hero_header
from src.ui.sidebar import render_sidebar
from src.ui.tabs import (
    tab_analyze_photo,
    tab_dashboard,
    tab_macvi_review_queue,
    tab_map_view,
)

ensure_directories()

st.set_page_config(
    page_title="Acessibilidade Urbana — Pipeline de Visão Computacional",
    layout="wide",
    initial_sidebar_state="auto",
)


def main() -> None:
    inject_custom_css()

    db = get_database()
    mode, macvi_cfg, gemini_cfg = render_sidebar()

    summary = db.get_summary_metrics()
    pending_count = summary["pending_review"]

    render_hero_header(
        has_custom_model=CUSTOM_MODEL_PATH.exists(),
        selected_mode=mode,
        gemini_ready=bool(gemini_cfg["api_key"] or has_env_api_key()),
        total_occurrences=summary["total_occurrences"],
        pending_review=pending_count,
    )

    macvi_tab_title = f"Fila MACVI ({pending_count})" if pending_count else "Fila MACVI"

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Analisar Calçada",
            "Mapa de Acessibilidade",
            macvi_tab_title,
            "Painel & Dados",
        ]
    )

    with tab1:
        tab_analyze_photo(db, mode, macvi_cfg, gemini_cfg)
    with tab2:
        tab_map_view(db)
    with tab3:
        tab_macvi_review_queue(db)
    with tab4:
        tab_dashboard(db)


if __name__ == "__main__":
    main()
