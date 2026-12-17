"""Página inicial do portal Calçada Acessível."""

from __future__ import annotations

import html

import streamlit as st

from src.ui import copy
from src.ui.components import (
    get_database,
    render_category_cards,
    render_stat_card,
)


def render() -> None:
    pages = st.session_state.get("_pages") or {}

    # HERO (visível na primeira dobra em 1366x768)
    st.html(
        f"""
        <section class="ca-hero" aria-label="Apresentação do portal">
            <h1 class="ca-hero-title">{html.escape(copy.HOME_HERO_TITLE)}</h1>
            <p class="ca-hero-subtitle">{html.escape(copy.HOME_HERO_SUBTITLE)}</p>
        </section>
        """
    )

    cta1, cta2, _ = st.columns([1.2, 1.0, 1.8], gap="small")
    with cta1:
        if st.button(copy.HOME_CTA_REPORT, type="primary", use_container_width=True, key="home_cta_report"):
            if "report" in pages:
                st.switch_page(pages["report"])
    with cta2:
        if st.button(copy.HOME_CTA_MAP, use_container_width=True, key="home_cta_map"):
            if "map" in pages:
                st.switch_page(pages["map"])

    st.write("")

    # NÚMEROS (3 stat cards)
    db = get_database()
    stats = db.get_summary_metrics()
    confirmed_count = int(stats["auto_approved"]) + max(
        0, int(stats["reviewed_count"]) - int(stats.get("rejected_count", 0))
    )

    n1, n2, n3 = st.columns(3, gap="medium")
    with n1:
        render_stat_card(
            stats["total_occurrences"],
            "Problemas registrados",
            "Relatos recebidos em Porto Alegre",
        )
    with n2:
        render_stat_card(
            confirmed_count,
            "Confirmados",
            "Validados automaticamente ou pela equipe",
        )
    with n3:
        render_stat_card(
            stats["pending_review"],
            "Aguardando revisão",
            "Em conferência pela equipe técnica",
        )

    # COMO FUNCIONA (3 passos)
    st.markdown(f"## {copy.HOME_HOW_TITLE}")
    s_cols = st.columns(3, gap="medium")
    for col, (num, title, desc) in zip(s_cols, copy.HOME_HOW_STEPS):
        with col:
            st.html(
                f"""
                <div class="ca-step-card">
                    <div class="ca-step-circle" aria-hidden="true">{html.escape(num)}</div>
                    <div class="ca-step-title">{html.escape(title)}</div>
                    <p class="ca-step-desc">{html.escape(desc)}</p>
                </div>
                """
            )

    # O QUE VOCÊ PODE RELATAR (3 cards de categoria)
    st.markdown(f"## {copy.HOME_CATEGORIES_TITLE}")
    render_category_cards()

    # CHAMADA FINAL
    st.html(
        f"""
        <section class="ca-cta-band">
            <h2>{html.escape(copy.HOME_FINAL_CTA_TITLE)}</h2>
            <p>{html.escape(copy.HOME_FINAL_CTA_SUBTITLE)}</p>
        </section>
        """
    )
    _, btn_col, _ = st.columns([1.4, 1.2, 1.4])
    with btn_col:
        if st.button(
            copy.HOME_FINAL_CTA_BUTTON,
            type="primary",
            use_container_width=True,
            key="home_final_cta",
        ):
            if "report" in pages:
                st.switch_page(pages["report"])
