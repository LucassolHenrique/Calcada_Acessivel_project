"""Tokens de design e injeção de CSS do portal Calçada Acessível."""

from __future__ import annotations

import streamlit as st

from src.config import BASE_DIR

GOVBR_CSS_PATH = BASE_DIR / "assets" / "govbr.css"
LOGO_SVG_PATH = BASE_DIR / "assets" / "logo.svg"

# Espelho dos tokens definidos em assets/govbr.css (seção 4.1 do manual)
TOKENS: dict[str, str] = {
    "blue_primary": "#1351B4",
    "blue_primary_hover": "#0C326F",
    "blue_dark": "#071D41",
    "blue_light": "#DBE8FB",
    "gray_bg": "#F8F8F8",
    "gray_border": "#CCCCCC",
    "text": "#333333",
    "text_muted": "#555555",
    "white": "#FFFFFF",
    "success": "#168821",
    "warning": "#FFCD07",
    "danger": "#E52207",
    "info": "#155BCB",
}

HIGH_CONTRAST_CSS = """
[data-testid="stAppViewContainer"],
[data-testid="stMainBlockContainer"],
body {
  background-color: #000000 !important;
  color: #FFFFFF !important;
}
[data-testid="stMainBlockContainer"] h1,
[data-testid="stMainBlockContainer"] h2,
[data-testid="stMainBlockContainer"] h3,
[data-testid="stMainBlockContainer"] p,
[data-testid="stMainBlockContainer"] label,
.ca-page-title,
.ca-page-subtitle,
.ca-brand-title,
.ca-brand-subtitle,
.ca-breadcrumb-current,
.ca-stat-value,
.ca-stat-label,
.ca-stat-help,
.ca-step-title,
.ca-step-desc,
.ca-cat-title,
.ca-cat-desc,
.ca-empty-title,
.ca-empty-body,
.ca-timeline-title,
.ca-timeline-meta,
.ca-gemini-row {
  color: #FFFFFF !important;
}
a,
.ca-breadcrumb-item,
[data-testid="stPageLink-NavLink"],
.ca-footer-list a,
.ca-footer-link {
  color: #FFFF00 !important;
}
.ca-card,
.ca-hero,
.ca-stat-card,
.ca-step-card,
.ca-cat-card,
.ca-stepper,
.ca-cta-band,
.ca-empty,
.ca-gemini-card,
.ca-success-box,
.ca-warn-box,
.ca-chip,
.ca-info-box,
.ca-footer,
.ca-topbar,
.ca-admin-bar,
[data-testid="stMetric"],
[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: #000000 !important;
  background-image: none !important;
  color: #FFFFFF !important;
  border: 2px solid #FFFFFF !important;
  box-shadow: none !important;
}
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"] {
  background-color: #000000 !important;
  color: #FFFF00 !important;
  border: 2px solid #FFFF00 !important;
}
"""


def is_high_contrast() -> bool:
    """Retorna se o modo de alto contraste está ativo na sessão."""
    return bool(st.session_state.get("high_contrast", False))


def toggle_high_contrast() -> None:
    """Alterna o modo de alto contraste na sessão atual."""
    st.session_state["high_contrast"] = not is_high_contrast()


def inject_css() -> None:
    """Carrega e injeta assets/govbr.css via st.html (e alto contraste se ativo)."""
    css = GOVBR_CSS_PATH.read_text(encoding="utf-8")
    if is_high_contrast():
        css = f"{css}\n{HIGH_CONTRAST_CSS}"
    st.html(f"<style>\n{css}\n</style>")
