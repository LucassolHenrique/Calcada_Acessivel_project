"""Roteador principal — Calçada Acessível (Porto Alegre)."""

from __future__ import annotations

import streamlit as st

from src.config import ensure_directories
from src.ui import auth, layout, theme
from src.ui.pages.admin import dashboard, login, review, settings
from src.ui.pages.public import about, home, map as map_page, report, track

ensure_directories()

st.set_page_config(
    page_title="Calçada Acessível",
    page_icon="assets/logo.svg",
    layout="wide",
    initial_sidebar_state="collapsed",
)

theme.inject_css()

home_page = st.Page(home.render, title="Início", url_path="inicio", default=True)
report_page = st.Page(report.render, title="Relatar problema", url_path="relatar")
map_view_page = st.Page(map_page.render, title="Mapa", url_path="mapa")
track_page = st.Page(track.render, title="Acompanhar", url_path="acompanhar")
about_page = st.Page(about.render, title="Sobre", url_path="sobre")

public_pages = [home_page, report_page, map_view_page, track_page, about_page]

if auth.is_admin():
    review_page = st.Page(review.render, title="Fila de revisão", url_path="admin-fila")
    dashboard_page = st.Page(dashboard.render, title="Painel & dados", url_path="admin-painel")
    settings_page = st.Page(settings.render, title="Configurações", url_path="admin-config")
    admin_pages = [review_page, dashboard_page, settings_page]
    page_registry = {
        "home": home_page,
        "report": report_page,
        "map": map_view_page,
        "track": track_page,
        "about": about_page,
        "admin_review": review_page,
        "admin_dashboard": dashboard_page,
        "admin_settings": settings_page,
    }
else:
    login_page = st.Page(login.render, title="Área restrita", url_path="admin")
    admin_pages = [login_page]
    page_registry = {
        "home": home_page,
        "report": report_page,
        "map": map_view_page,
        "track": track_page,
        "about": about_page,
        "admin_login": login_page,
    }

st.session_state["_pages"] = page_registry

nav = st.navigation(
    {"Portal": public_pages, "Área restrita": admin_pages},
    position="hidden",
)

layout.render_header(public_pages, admin_pages)
nav.run()
layout.render_footer()
