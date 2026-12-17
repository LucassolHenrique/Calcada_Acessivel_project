"""Layout global do portal: cabeçalho, rodapé, breadcrumb e título de página."""

from __future__ import annotations

import base64
import html
from typing import Any
from urllib.parse import urlparse

import streamlit as st

from src.ui import auth, theme

PRODUCT_NAME = "Calçada Acessível"
PRODUCT_CITY = "Porto Alegre · RS"
REPO_URL = "https://github.com/LucassolHenrique/projeto"
_NAV_REGISTRY_KEY = "_nav_pages"


def _page_url_key(page: Any) -> str:
    """Extrai a chave normalizada de url_path (incluindo página default no Streamlit 1.68)."""
    raw = getattr(page, "url_path", None)
    if raw:
        return str(raw).strip().lstrip("/")
    internal = getattr(page, "_url_path", None)
    if internal:
        return str(internal).strip().lstrip("/")
    return ""


def _is_default_page(page: Any) -> bool:
    return bool(getattr(page, "_default", False) or getattr(page, "default", False))


def register_pages(pages: list[Any]) -> None:
    """Registra páginas st.Page em session_state para lookup seguro por url_path."""
    registry: dict[str, Any] = {}
    for page in pages:
        key = _page_url_key(page)
        if key:
            registry[key] = page
        if _is_default_page(page) or getattr(page, "url_path", None) == "":
            registry[""] = page
    st.session_state[_NAV_REGISTRY_KEY] = registry


def get_page(url_path: str) -> Any | None:
    """Retorna o objeto st.Page registrado para url_path, se existir."""
    normalized = str(url_path or "").strip().lstrip("/")
    registry = st.session_state.get(_NAV_REGISTRY_KEY) or {}
    return registry.get(normalized)


def switch_page(
    url_path: str,
    *,
    query_params: dict[str, Any] | None = None,
) -> None:
    """Navega para uma página registrada por url_path com query_params opcionais."""
    normalized_qp: dict[str, str] | None = None
    if query_params is not None:
        normalized_qp = {
            str(key): str(val)
            for key, val in query_params.items()
            if val is not None
        }
    target = get_page(url_path)
    if target is not None:
        st.switch_page(target, query_params=normalized_qp)
        return
    normalized_path = str(url_path or "").strip().lstrip("/")
    st.switch_page(normalized_path, query_params=normalized_qp)


def _load_logo_svg() -> str:
    """Codifica assets/logo.svg em base64 para evitar sanitização de SVG inline."""
    if theme.LOGO_SVG_PATH.exists():
        b64 = base64.b64encode(theme.LOGO_SVG_PATH.read_bytes()).decode("ascii")
        return (
            f'<img class="ca-brand-logo" src="data:image/svg+xml;base64,{b64}" '
            'alt="Logotipo Calçada Acessível" width="40" height="40" />'
        )
    return ""


def _resolve_active_url_path(
    public_pages: list[Any],
    admin_pages: list[Any],
    current_page: Any | None,
) -> str:
    if current_page is not None:
        key = _page_url_key(current_page)
        if key or _is_default_page(current_page):
            return key

    try:
        raw_url = str(getattr(st.context, "url", "") or "")
    except Exception:
        raw_url = ""

    if raw_url:
        parsed_path = urlparse(raw_url).path.strip("/")
        if parsed_path:
            last_seg = parsed_path.split("/")[-1]
            if get_page(last_seg) is not None:
                return last_seg

    for page in [*public_pages, *admin_pages]:
        if _is_default_page(page):
            return _page_url_key(page)

    return _page_url_key(public_pages[0]) if public_pages else ""


def render_header(
    public_pages: list[Any],
    admin_pages: list[Any],
    current_page: Any | None = None,
) -> None:
    """Renderiza faixa superior institucional, marca e barra de navegação."""
    register_pages([*public_pages, *admin_pages])
    active_key = _resolve_active_url_path(public_pages, admin_pages, current_page)

    # Faixa superior azul-escuro (ODS 11 + Alto contraste)
    top_left, top_right = st.columns([8, 2], vertical_alignment="center")
    with top_left:
        st.html(
            """
            <div class="ca-topbar">
                <span class="ca-topbar-text">Projeto ODS 11 · Porto Alegre</span>
                <span class="ca-topbar-badge" aria-hidden="true">Acessibilidade urbana colaborativa</span>
            </div>
            """
        )
    with top_right:
        hc_label = "Contraste normal" if theme.is_high_contrast() else "Alto contraste"
        if st.button(hc_label, key="ca_toggle_high_contrast", use_container_width=True):
            theme.toggle_high_contrast()
            st.rerun()

    # Linha principal do cabeçalho: marca à esquerda, navegação à direita
    brand_col, nav_col = st.columns([3, 7], vertical_alignment="center")
    with brand_col:
        logo_img = _load_logo_svg()
        st.html(
            f"""
            <div class="ca-brand">
                {logo_img}
                <div>
                    <div class="ca-brand-title">{html.escape(PRODUCT_NAME)}</div>
                    <div class="ca-brand-subtitle">{html.escape(PRODUCT_CITY)}</div>
                </div>
            </div>
            """
        )

    with nav_col:
        nav_labels = {
            "Início": "Início",
            "Relatar problema": "Relatar",
            "Mapa": "Mapa",
            "Acompanhar": "Acompanhar",
            "Sobre": "Sobre",
        }
        link_cols = st.columns(len(public_pages) + 1, vertical_alignment="center")
        for idx, (col, page) in enumerate(zip(link_cols[:-1], public_pages)):
            with col:
                if idx == 0:
                    st.html('<span class="ca-nav-row-marker"></span>')
                if _page_url_key(page) == active_key:
                    st.html('<span class="ca-nav-active-marker"></span>')
                st.page_link(
                    page,
                    label=nav_labels.get(page.title, page.title),
                    use_container_width=True,
                )

        with link_cols[-1]:
            if auth.is_admin():
                if st.button("Sair", key="ca_header_logout", use_container_width=True):
                    auth.logout()
            elif admin_pages:
                if _page_url_key(admin_pages[0]) == active_key:
                    st.html('<span class="ca-nav-active-marker"></span>')
                st.page_link(admin_pages[0], label="Área restrita", use_container_width=True)

    # Se logado como admin, exibe barra secundária com as páginas restritas
    if auth.is_admin() and admin_pages:
        st.html('<div class="ca-admin-bar">Área restrita — Equipe técnica</div>')
        admin_cols = st.columns(len(admin_pages))
        for idx, (col, page) in enumerate(zip(admin_cols, admin_pages)):
            with col:
                if idx == 0:
                    st.html('<span class="ca-nav-row-marker"></span>')
                if _page_url_key(page) == active_key:
                    st.html('<span class="ca-nav-active-marker"></span>')
                st.page_link(page, label=page.title, use_container_width=True)

    st.html('<div class="ca-header-shell" style="padding: 0; margin-top: 4px;"></div>')


def breadcrumb(items: list[str]) -> None:
    """Renderiza trilha de navegação (ex.: Início › Relatar problema)."""
    if not items:
        return
    parts: list[str] = []
    for idx, label in enumerate(items):
        safe_label = html.escape(label)
        is_last = idx == len(items) - 1
        if is_last:
            parts.append(f'<span class="ca-breadcrumb-current" aria-current="page">{safe_label}</span>')
        else:
            parts.append(f'<span class="ca-breadcrumb-item">{safe_label}</span>')
            parts.append('<span class="ca-breadcrumb-sep" aria-hidden="true">›</span>')

    st.html(f'<nav class="ca-breadcrumb" aria-label="Caminho de navegação">{"".join(parts)}</nav>')


def page_title(title: str, subtitle: str | None = None) -> None:
    """Renderiza cabeçalho padronizado de página interna (um único H1 por página)."""
    subtitle_html = (
        f'<p class="ca-page-subtitle">{html.escape(subtitle)}</p>'
        if subtitle
        else ""
    )
    st.html(
        f"""
        <header class="ca-page-header">
            <h1 class="ca-page-title">{html.escape(title)}</h1>
            {subtitle_html}
        </header>
        """
    )


def render_footer() -> None:
    """Renderiza o rodapé institucional do portal."""
    st.html(
        f"""
        <footer class="ca-footer" role="contentinfo">
            <div class="ca-footer-grid">
                <div>
                    <div class="ca-footer-heading">Serviço</div>
                    <ul class="ca-footer-list">
                        <li><a href="/inicio" target="_self">Início</a></li>
                        <li><a href="/relatar" target="_self">Relatar problema</a></li>
                        <li><a href="/mapa" target="_self">Mapa de acessibilidade</a></li>
                        <li><a href="/acompanhar" target="_self">Acompanhar protocolo</a></li>
                        <li><a href="/sobre" target="_self">Sobre o projeto</a></li>
                    </ul>
                </div>
                <div>
                    <div class="ca-footer-heading">Sobre o projeto</div>
                    <p class="ca-footer-text">
                        Iniciativa voltada ao ODS 11 (Cidades e Comunidades Sustentáveis),
                        com foco nas metas 11.2 (mobilidade acessível) e 11.7 (espaços públicos seguros).
                    </p>
                    <p class="ca-footer-text">
                        <a class="ca-footer-link" href="{REPO_URL}" target="_blank" rel="noopener noreferrer">
                            Repositório do projeto
                        </a>
                    </p>
                </div>
                <div>
                    <div class="ca-footer-heading">Contato e emergência</div>
                    <p class="ca-footer-text">
                        Para registro oficial, ligue <strong>156</strong> — Prefeitura de Porto Alegre.
                    </p>
                    <p class="ca-footer-text">
                        Em situações de risco imediato à vida ou à circulação, acione a Defesa Civil (199) ou a EPTC (118).
                    </p>
                </div>
            </div>
            <div class="ca-footer-bottom">
                <span>Projeto acadêmico independente — não é um serviço oficial da Prefeitura de Porto Alegre.</span>
                <span>Tecnologia: visão computacional + revisão humana</span>
            </div>
        </footer>
        """
    )
