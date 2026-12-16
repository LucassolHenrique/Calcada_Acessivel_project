"""Aplicação Streamlit — Monitoramento de Acessibilidade Urbana (ODS 11 + MACVI)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
import time
import uuid
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import (
    CATEGORIES,
    CATEGORY_KEYS,
    CUSTOM_MODEL_PATH,
    DEFAULT_MAP_CENTER,
    MACVI_STATUS_LABELS,
    REVIEW_STATUS_LABELS,
    UPLOADS_DIR,
    MacviConfig,
    ensure_directories,
)
from src.database import OccurrenceDatabase
from src.detector import SidewalkDetector, annotate_image
from src.gemini_advisor import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_GEMINI_TIMEOUT_SECONDS,
    analyze_sidewalk_with_gemini,
    format_gemini_error,
    get_gemini_key_status,
    has_env_api_key,
)
from src.geo_utils import (
    extract_gps_from_image_bytes,
    occurrences_to_geojson,
    reverse_geocode,
    search_addresses,
    validate_coordinates,
)
from src.macvi import MacviMonitor, evaluate_image_quality
from src.map_builder import build_location_picker_map, build_occurrences_map

ensure_directories()

st.set_page_config(
    page_title="Acessibilidade Urbana — Pipeline de Visão Computacional",
    layout="wide",
    initial_sidebar_state="auto",
)


def inject_custom_css() -> None:
    """Injeta estilo técnico (dark slate + cyan accent) com container centralizado"""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg-canvas: #0B1120;
            --bg-surface: #111827;
            --bg-elevated: #172033;
            --border-subtle: rgba(148, 163, 184, 0.16);
            --border-accent: rgba(56, 189, 248, 0.35);
            --text-primary: #F1F5F9;
            --text-secondary: #94A3B8;
            --accent-cyan: #38BDF8;
            --accent-emerald: #10B981;
            --accent-amber: #F59E0B;
            --accent-rose: #F43F5E;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--text-primary);
        }

        code, pre, .mono {
            font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
        }

        /* Container principal centralizado com largura controlada */
        .main .block-container {
            max-width: 1240px;
            margin: 0 auto;
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }

        /* Cabeçalho técnico centralizado */
        .hero-header {
            text-align: center;
            padding: 1.5rem 1.75rem 1.35rem 1.75rem;
            margin-bottom: 1.25rem;
            background: linear-gradient(180deg, rgba(17, 24, 39, 0.92) 0%, rgba(15, 23, 42, 0.72) 100%);
            border: 1px solid var(--border-subtle);
            border-top: 2px solid var(--accent-cyan);
            border-radius: 10px;
        }

        .hero-eyebrow {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--accent-cyan);
            margin-bottom: 0.45rem;
        }

        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--text-primary);
            margin: 0 0 0.45rem 0;
            line-height: 1.2;
        }

        .hero-subtitle {
            font-size: 0.92rem;
            color: var(--text-secondary);
            max-width: 780px;
            margin: 0 auto 1rem auto;
            line-height: 1.5;
        }

        .status-strip {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 0.5rem;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.25rem 0.65rem;
            border-radius: 6px;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid var(--border-subtle);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: #CBD5E1;
        }

        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }

        .dot-cyan { background: var(--accent-cyan); }
        .dot-emerald { background: var(--accent-emerald); }
        .dot-amber { background: var(--accent-amber); }
        .dot-slate { background: #64748B; }

        /* Abas centralizadas e distribuídas de forma simétrica */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            display: flex !important;
            justify-content: center !important;
            width: 100% !important;
            gap: 0.5rem;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 0.25rem;
            margin-bottom: 1.25rem;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-list"] > div {
            justify-content: center !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            flex: 1 1 0;
            justify-content: center !important;
            background: transparent;
            border: 1px solid transparent;
            border-radius: 6px 6px 0 0;
            padding: 0.6rem 1rem;
            color: var(--text-secondary);
            font-size: 0.86rem;
            font-weight: 500;
            letter-spacing: 0.01em;
            transition: all 0.15s ease;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            color: var(--text-primary);
            background: rgba(56, 189, 248, 0.06);
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--accent-cyan);
            font-weight: 600;
            background: rgba(56, 189, 248, 0.08);
            border-color: var(--border-subtle);
            border-bottom: 2px solid var(--accent-cyan);
        }

        /* Títulos de seção padronizados */
        .section-header {
            margin: 0.25rem 0 0.85rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid var(--border-subtle);
        }

        .section-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--accent-cyan);
            margin-bottom: 0.15rem;
        }

        .section-title {
            font-size: 1.12rem;
            font-weight: 600;
            color: var(--text-primary);
            margin: 0;
        }

        .section-desc {
            font-size: 0.84rem;
            color: var(--text-secondary);
            margin-top: 0.2rem;
        }

        /* Cards de taxonomia de classes */
        .cat-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 0.85rem 1rem;
            height: 100%;
        }

        .cat-card-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.35rem;
        }

        .cat-card-title {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-weight: 600;
            font-size: 0.9rem;
            color: var(--text-primary);
        }

        .cat-code {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            color: var(--text-secondary);
            background: rgba(148, 163, 184, 0.1);
            padding: 0.12rem 0.42rem;
            border-radius: 4px;
        }

        .cat-desc {
            font-size: 0.8rem;
            color: var(--text-secondary);
            line-height: 1.4;
        }

        /* Cards de métricas */
        div[data-testid="stMetric"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }

        div[data-testid="stMetric"] label {
            font-size: 0.7rem !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--text-secondary) !important;
        }

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.45rem !important;
            color: var(--text-primary) !important;
        }

        /* Cartão do laudo Gemini */
        .gemini-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-left: 3px solid var(--accent-cyan);
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin: 0.75rem 0;
        }

        .gemini-card-row {
            margin-bottom: 0.55rem;
            font-size: 0.87rem;
            line-height: 1.5;
            color: #CBD5E1;
        }

        .gemini-card-row strong {
            color: var(--text-primary);
        }

        .risk-badge {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.18rem 0.55rem;
            border-radius: 4px;
            border: 1px solid transparent;
        }

        .risk-baixo { background: rgba(16, 185, 129, 0.14); color: #34D399; border-color: rgba(16, 185, 129, 0.35); }
        .risk-moderado { background: rgba(245, 158, 11, 0.14); color: #FBBF24; border-color: rgba(245, 158, 11, 0.35); }
        .risk-alto { background: rgba(249, 115, 22, 0.16); color: #FB923C; border-color: rgba(249, 115, 22, 0.38); }
        .risk-critico { background: rgba(244, 63, 94, 0.16); color: #FB7185; border-color: rgba(244, 63, 94, 0.4); }

        /* Legenda de pinos do mapa */
        .legend-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.85rem;
            padding: 0.6rem 0.9rem;
            margin: 0.5rem 0 0.85rem 0;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            font-size: 0.8rem;
            color: var(--text-secondary);
        }

        .legend-item {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
        }

        /* Sidebar técnica */
        section[data-testid="stSidebar"] {
            background-color: #0D1424;
            border-right: 1px solid var(--border-subtle);
        }

        .sidebar-brand {
            padding: 0.5rem 0 0.85rem 0;
            border-bottom: 1px solid var(--border-subtle);
            margin-bottom: 0.85rem;
        }

        .sidebar-brand-code {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--accent-cyan);
        }

        .sidebar-brand-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--text-primary);
            margin-top: 0.15rem;
        }

        .sidebar-section-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--accent-cyan);
            margin: 0.35rem 0 0.45rem 0;
        }

        /* Botões e inputs */
        .stButton > button, .stDownloadButton > button {
            border-radius: 7px;
            font-weight: 500;
            font-size: 0.86rem;
            border: 1px solid var(--border-subtle);
        }

        .stButton > button[kind="primary"] {
            background: #0284C7;
            border-color: #38BDF8;
            color: #F8FAFC;
        }

        .stButton > button[kind="primary"]:hover {
            background: #0369A1;
            border-color: #7DD3FC;
        }

        div[data-testid="stExpander"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
        }

        div[data-testid="stFileUploader"] {
            background: var(--bg-surface);
            border: 1px dashed rgba(56, 189, 248, 0.35);
            border-radius: 8px;
            padding: 0.5rem;
        }

        /* Iframes de mapa responsivos */
        iframe[title="streamlit_folium.st_folium"] {
            width: 100% !important;
            max-width: 100% !important;
            border-radius: 8px;
            border: 1px solid var(--border-subtle);
        }

        /* Oculta menu decorativo padrão mantendo header limpo */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }

        /* =========================================================
           Responsividade Mobile & Tablet (<= 768px e <= 480px)
           ========================================================= */
        @media (max-width: 768px) {
            .main .block-container {
                padding-top: 1rem !important;
                padding-bottom: 2rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
                max-width: 100% !important;
            }

            .hero-header {
                padding: 1.05rem 0.95rem 1rem 0.95rem;
                margin-bottom: 1rem;
            }

            .hero-eyebrow {
                font-size: 0.64rem;
                letter-spacing: 0.1em;
            }

            .hero-title {
                font-size: 1.32rem;
                line-height: 1.25;
            }

            .hero-subtitle {
                font-size: 0.82rem;
                margin-bottom: 0.75rem;
            }

            .status-strip {
                gap: 0.35rem;
            }

            .status-pill {
                font-size: 0.66rem;
                padding: 0.2rem 0.5rem;
            }

            /* Grade 2x2 limpa para as 4 abas em telas pequenas */
            div[data-testid="stTabs"] [data-baseweb="tab-list"] {
                flex-wrap: wrap !important;
                gap: 0.35rem !important;
                border-bottom: none !important;
                margin-bottom: 0.9rem !important;
            }

            div[data-testid="stTabs"] button[data-baseweb="tab"] {
                flex: 1 1 46% !important;
                min-width: 130px;
                min-height: 42px;
                padding: 0.5rem 0.65rem !important;
                font-size: 0.8rem !important;
                border-radius: 6px !important;
                border: 1px solid var(--border-subtle) !important;
                background: var(--bg-surface) !important;
            }

            div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
                border-color: var(--accent-cyan) !important;
                border-bottom: 2px solid var(--accent-cyan) !important;
                background: rgba(56, 189, 248, 0.12) !important;
            }

            /* Esconde a barra deslizante nativa do baseweb no modo 2x2 */
            div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
                display: none !important;
            }

            /* Cards, métricas e botões confortáveis para toque (44px) */
            .cat-card {
                padding: 0.75rem 0.85rem;
                margin-bottom: 0.35rem;
            }

            div[data-testid="stMetric"] {
                padding: 0.7rem 0.8rem;
            }

            div[data-testid="stMetric"] [data-testid="stMetricValue"] {
                font-size: 1.25rem !important;
            }

            .stButton > button, .stDownloadButton > button {
                min-height: 44px !important;
                font-size: 0.88rem !important;
            }

            .legend-strip {
                gap: 0.5rem 0.75rem;
                padding: 0.55rem 0.7rem;
                font-size: 0.74rem;
            }

            /* Evita que o mapa ocupe a tela inteira no celular e trave o scroll */
            iframe[title="streamlit_folium.st_folium"] {
                max-height: 320px !important;
            }

            .section-title {
                font-size: 1.02rem;
            }
        }

        @media (max-width: 480px) {
            .main .block-container {
                padding-left: 0.6rem !important;
                padding-right: 0.6rem !important;
            }

            .hero-title {
                font-size: 1.18rem;
            }

            div[data-testid="stTabs"] button[data-baseweb="tab"] {
                flex: 1 1 45% !important;
                font-size: 0.76rem !important;
                padding: 0.45rem 0.4rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_database() -> OccurrenceDatabase:
    return OccurrenceDatabase()


@st.cache_resource
def get_detector(mode: str, custom_model_exists: bool) -> SidewalkDetector:
    # `custom_model_exists` entra na chave de cache para recarregar caso `models/best.pt` seja adicionado
    _ = custom_model_exists
    return SidewalkDetector(mode=mode, custom_model_path=CUSTOM_MODEL_PATH)


@st.cache_data(ttl=300, show_spinner=False)
def cached_search_addresses(query: str) -> list[dict[str, Any]]:
    return search_addresses(query, limit=6)


@st.cache_resource
def get_browser_geolocation_component() -> Any:
    """Registra componente client-side que solicita GPS real ao navegador."""
    html_markup = """
    <div class="geo-wrap">
        <button id="geo-btn" type="button">Usar minha localização (GPS do navegador)</button>
        <div id="geo-status" class="geo-status"></div>
    </div>
    """
    css_styles = """
    .geo-wrap {
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
        margin: 0.15rem 0 0.45rem 0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    #geo-btn {
        width: 100%;
        min-height: 38px;
        padding: 0.45rem 0.75rem;
        border-radius: 8px;
        border: 1px solid rgba(56, 189, 248, 0.42);
        background: #111827;
        color: #E2E8F0;
        font-size: 0.875rem;
        font-weight: 500;
        cursor: pointer;
        transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
    }
    #geo-btn:hover:not(:disabled) {
        border-color: #38BDF8;
        background: rgba(56, 189, 248, 0.12);
        color: #F8FAFC;
    }
    #geo-btn:disabled {
        opacity: 0.65;
        cursor: wait;
    }
    .geo-status {
        font-size: 0.78rem;
        color: #94A3B8;
        min-height: 0.9rem;
    }
    """
    js_code = """
    export default function(component) {
        const { parentElement, setTriggerValue } = component;
        const btn = parentElement.querySelector('#geo-btn');
        const status = parentElement.querySelector('#geo-status');
        if (!btn || btn.dataset.bound === '1') {
            return;
        }
        btn.dataset.bound = '1';
        btn.addEventListener('click', () => {
            if (!navigator.geolocation) {
                const msg = 'Seu navegador não suporta geolocalização GPS.';
                status.textContent = msg;
                setTriggerValue('location', { error: msg, ts: Date.now() });
                return;
            }
            btn.disabled = true;
            status.textContent = 'Solicitando permissão de localização ao navegador...';
            navigator.geolocation.getCurrentPosition(
                (pos) => {
                    btn.disabled = false;
                    const lat = Number(pos.coords.latitude.toFixed(6));
                    const lon = Number(pos.coords.longitude.toFixed(6));
                    const accuracy = Math.round(pos.coords.accuracy || 0);
                    status.textContent = `GPS obtido (±${accuracy} m). Atualizando mapa...`;
                    setTriggerValue('location', { lat, lon, accuracy, ts: Date.now() });
                },
                (err) => {
                    btn.disabled = false;
                    let msg = 'Não foi possível obter a localização pelo navegador.';
                    if (err && err.code === 1) {
                        msg = 'Permissão de localização negada no navegador. Libere no ícone de cadeado da barra de endereço ou clique no mapa.';
                    } else if (err && err.code === 2) {
                        msg = 'Sinal de localização indisponível no dispositivo. Busque a rua acima ou clique no mapa.';
                    } else if (err && err.code === 3) {
                        msg = 'Tempo esgotado ao aguardar a localização do navegador.';
                    }
                    status.textContent = msg;
                    setTriggerValue('location', { error: msg, ts: Date.now() });
                },
                { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
            );
        });
    }
    """
    return st.components.v2.component(
        "acessibilidade_browser_geolocation",
        html=html_markup,
        css=css_styles,
        js=js_code,
    )


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def save_image_pair(
    original_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
) -> tuple[str, str]:
    token = uuid.uuid4().hex[:12]
    orig_name = f"{token}_orig.jpg"
    ann_name = f"{token}_annotated.jpg"
    cv2.imwrite(str(UPLOADS_DIR / orig_name), original_bgr)
    cv2.imwrite(str(UPLOADS_DIR / ann_name), annotated_bgr)
    return orig_name, ann_name


def render_section_header(kicker: str, title: str, description: str | None = None) -> None:
    desc_html = f'<div class="section-desc">{html.escape(description)}</div>' if description else ""
    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-kicker">{html.escape(kicker)}</div>
            <div class="section-title">{html.escape(title)}</div>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(
    *,
    has_custom_model: bool,
    selected_mode: str,
    gemini_ready: bool,
    total_occurrences: int,
    pending_review: int,
) -> None:
    engine_label = "YOLO CUSTOM (best.pt)" if has_custom_model and selected_mode in ("auto", "custom_yolo") else f"MOTOR: {selected_mode.upper()}"
    engine_dot = "dot-emerald" if has_custom_model else "dot-amber"
    gemini_label = "GEMINI: ATIVO" if gemini_ready else "GEMINI: OPCIONAL"
    gemini_dot = "dot-cyan" if gemini_ready else "dot-slate"
    queue_dot = "dot-amber" if pending_review > 0 else "dot-emerald"

    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-eyebrow">ODS 11 // VISÃO COMPUTACIONAL &amp; GEOPROCESSAMENTO URBANO</div>
            <h1 class="hero-title">Monitoramento de Acessibilidade em Calçadas</h1>
            <p class="hero-subtitle">
                Pipeline de detecção de barreiras urbanas com YOLO e OpenCV, auditoria de confiabilidade MACVI,
                segunda opinião multimodal via Google Gemini e persistência georreferenciada em SQLite / GeoJSON.
            </p>
            <div class="status-strip">
                <span class="status-pill"><span class="status-dot {engine_dot}"></span>{html.escape(engine_label)}</span>
                <span class="status-pill"><span class="status-dot dot-cyan"></span>MACVI: MONITORAMENTO ATIVO</span>
                <span class="status-pill"><span class="status-dot {gemini_dot}"></span>{gemini_label}</span>
                <span class="status-pill"><span class="status-dot dot-slate"></span>REGISTROS: {total_occurrences}</span>
                <span class="status-pill"><span class="status-dot {queue_dot}"></span>FILA REVISÃO: {pending_review}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_category_legend() -> None:
    cols = st.columns(len(CATEGORIES), gap="medium")
    for col, spec in zip(cols, CATEGORIES.values()):
        col.markdown(
            f"""
            <div class="cat-card" style="border-top: 2px solid {spec.color_hex};">
                <div class="cat-card-top">
                    <span class="cat-card-title">
                        <span class="status-dot" style="background: {spec.color_hex};"></span>
                        {html.escape(spec.label)}
                    </span>
                    <span class="cat-code">CLS-0{spec.id}</span>
                </div>
                <div class="cat-desc">{html.escape(spec.description)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_macvi_alerts(alerts: list[dict[str, Any]]) -> None:
    if not alerts:
        st.success("Nenhum alerta de incerteza ou inconsistência identificado pela camada MACVI.")
        return

    for alert in alerts:
        sev = alert.get("severity", "media")
        title = alert.get("title", "Alerta MACVI")
        detail = alert.get("detail", "")
        code = alert.get("code", "")
        msg = f"**[{code}] {title}** — {detail}"
        if sev == "alta":
            st.error(msg)
        elif sev == "media":
            st.warning(msg)
        else:
            st.info(msg)


def render_sidebar() -> tuple[str, MacviConfig, dict[str, Any]]:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-code">PAINEL DE CONTROLE // V1.0</div>
            <div class="sidebar-brand-title">Parâmetros do Pipeline</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    has_custom = CUSTOM_MODEL_PATH.exists()
    st.sidebar.markdown('<div class="sidebar-section-label">Motor de Inferência</div>', unsafe_allow_html=True)

    if has_custom:
        st.sidebar.success(f"Pesos customizados carregados: `{CUSTOM_MODEL_PATH.name}`")
    else:
        st.sidebar.info(
            "Pesos `models/best.pt` não encontrados. Operando em modo protótipo (YOLO base + OpenCV)."
        )

    selected_mode = "auto"

    st.sidebar.divider()
    st.sidebar.markdown('<div class="sidebar-section-label">Camada MACVI (Auditoria)</div>', unsafe_allow_html=True)

    min_conf = st.sidebar.slider(
        "Confiança mínima de detecção",
        min_value=0.10,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Detecções abaixo deste limiar são descartadas.",
    )
    high_conf = st.sidebar.slider(
        "Limiar de aprovação automática",
        min_value=0.40,
        max_value=0.95,
        value=0.65,
        step=0.05,
        help="Detecções entre a confiança mínima e este valor entram na zona de incerteza MACVI.",
    )
    iou_conflict = st.sidebar.slider(
        "IoU para conflito inter-classe",
        min_value=0.25,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help="Sobreposição mínima entre caixas de classes diferentes para disparar alerta de inconsistência.",
    )
    min_sharpness = st.sidebar.slider(
        "Nitidez mínima (Laplaciano)",
        min_value=10.0,
        max_value=150.0,
        value=55.0,
        step=5.0,
    )
    enable_tta = st.sidebar.checkbox(
        "Consistência sob espelhamento (TTA)",
        value=True,
        help="Reexecuta a inferência na imagem espelhada horizontalmente para detectar instabilidade.",
    )

    macvi_cfg = MacviConfig(
        min_detection_conf=min_conf,
        high_confidence_threshold=max(high_conf, min_conf + 0.05),
        iou_conflict_threshold=iou_conflict,
        min_sharpness_laplacian=min_sharpness,
        enable_tta_consistency=enable_tta,
    )

    st.sidebar.divider()
    st.sidebar.markdown('<div class="sidebar-section-label">Segunda IA // Google Gemini</div>', unsafe_allow_html=True)

    api_key_input = st.sidebar.text_input(
        "GEMINI_API_KEY (opcional)",
        type="password",
        placeholder="Informe sua chave ou use variável de ambiente",
    )
    cleaned_key = api_key_input.strip()
    key_status = get_gemini_key_status(cleaned_key)
    if key_status["configured"]:
        st.sidebar.success(key_status["message"])
        if key_status["format_warning"]:
            st.sidebar.warning(key_status["format_warning"])
    else:
        st.sidebar.warning(key_status["message"])

    gemini_model = st.sidebar.selectbox(
        "Modelo multimodal",
        options=AVAILABLE_GEMINI_MODELS,
        index=0,
    )
    auto_run_gemini = st.sidebar.checkbox(
        "Consultar Gemini automaticamente",
        value=False,
        disabled=not key_status["configured"],
        help="Quando ativo e com chave configurada, solicita laudo técnico logo após a análise local.",
    )
    gemini_cfg: dict[str, Any] = {
        "api_key": cleaned_key,
        "model": gemini_model,
        "auto_run": auto_run_gemini and key_status["configured"],
        "key_status": key_status,
    }

    st.sidebar.divider()
    st.sidebar.caption(
        "ODS 11 — Metas 11.2 e 11.7\n\n"
        "Stack: Python | Ultralytics YOLO | OpenCV | Google Gemini | Streamlit | SQLite | Folium | MACVI"
    )
    return selected_mode, macvi_cfg, gemini_cfg


def render_gemini_report_card(report: dict[str, Any]) -> None:
    """Exibe o laudo multimodal estruturado do Google Gemini e o protocolo 156."""
    risk = str(report.get("nivel_risco", "moderado")).lower()
    risk_class = risk if risk in {"baixo", "moderado", "alto", "critico"} else "moderado"
    risk_text = {
        "baixo": "BAIXO",
        "moderado": "MODERADO",
        "alto": "ALTO",
        "critico": "CRÍTICO",
    }.get(risk_class, risk.upper())

    grupos = report.get("grupos_mais_afetados") or []
    grupos_str = ", ".join(str(g) for g in grupos) if grupos else "Pedestres em geral"

    st.markdown(
        f"""
        <div class="gemini-card">
            <div class="gemini-card-row">
                <strong>Nível de risco:</strong>&nbsp;
                <span class="risk-badge risk-{risk_class}">{html.escape(risk_text)}</span>
            </div>
            <div class="gemini-card-row">
                <strong>Resumo executivo:</strong> {html.escape(str(report.get("resumo_executivo", "")))}
            </div>
            <div class="gemini-card-row">
                <strong>Grupos mais afetados:</strong> {html.escape(grupos_str)}
            </div>
            <div class="gemini-card-row">
                <strong>Validação MACVI / YOLO:</strong> {html.escape(str(report.get("validacao_macvi", "")))}
            </div>
            <div class="gemini-card-row" style="margin-bottom: 0;">
                <strong>Ação recomendada:</strong> {html.escape(str(report.get("acao_recomendada", "")))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Texto estruturado para Protocolo 156 (Prefeitura):**")
    st.code(report.get("texto_protocolo_prefeitura", ""), language=None, wrap_lines=True)


def tab_analyze_photo(
    db: OccurrenceDatabase,
    mode: str,
    macvi_cfg: MacviConfig,
    gemini_cfg: dict[str, Any],
) -> None:
    render_section_header(
        "ETAPA 01 // TAXONOMIA & INGESTÃO",
        "Análise de Fotografia de Calçada",
        "Padronização em 3 classes de acessibilidade urbana com extração automática de GPS EXIF e auditoria MACVI.",
    )
    render_category_legend()
    st.write("")

    with st.container(border=True):
        source_choice = st.radio(
            "Fonte da imagem",
            options=["Upload de arquivo (JPG / PNG / WEBP)", "Captura direta pela câmera"],
            horizontal=True,
        )

        uploaded_bytes: bytes | None = None
        if source_choice.startswith("Upload"):
            uploaded = st.file_uploader(
                "Selecione a fotografia da calçada",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                uploaded_bytes = uploaded.getvalue()
        else:
            camera_img = st.camera_input("Capturar imagem pela câmera")
            if camera_img is not None:
                uploaded_bytes = camera_img.getvalue()

    # Inicializa coordenadas e campos de localização na sessão
    if "picker_lat" not in st.session_state:
        st.session_state["picker_lat"] = DEFAULT_MAP_CENTER[0]
        st.session_state["picker_lon"] = DEFAULT_MAP_CENTER[1]
        st.session_state["last_exif_hash"] = None
    if "selected_address_label" not in st.session_state:
        st.session_state["selected_address_label"] = ""
    if "location_feedback" not in st.session_state:
        st.session_state["location_feedback"] = None
    if "search_suggestions" not in st.session_state:
        st.session_state["search_suggestions"] = []
    if "last_search_query" not in st.session_state:
        st.session_state["last_search_query"] = ""
    if "last_picked_suggestion" not in st.session_state:
        st.session_state["last_picked_suggestion"] = None
    if "last_browser_geo_ts" not in st.session_state:
        st.session_state["last_browser_geo_ts"] = None

    if uploaded_bytes is not None:
        img_hash = hashlib.sha256(uploaded_bytes).hexdigest()
        if st.session_state.get("last_exif_hash") != img_hash:
            exif_gps = extract_gps_from_image_bytes(uploaded_bytes)
            st.session_state["last_exif_hash"] = img_hash
            st.session_state["exif_detected"] = exif_gps is not None
            st.session_state.pop("last_analysis", None)
            if exif_gps is not None:
                st.session_state["picker_lat"], st.session_state["picker_lon"] = exif_gps
                resolved_addr = reverse_geocode(*exif_gps)
                if resolved_addr:
                    st.session_state["selected_address_label"] = resolved_addr
                    st.session_state["location_feedback"] = (
                        "success",
                        f"Localização da foto identificada: {resolved_addr}",
                    )
    else:
        st.session_state["last_exif_hash"] = None
        st.session_state["exif_detected"] = False
        st.session_state.pop("last_analysis", None)

    st.write("")
    col_loc, col_preview = st.columns([1.05, 1.35], gap="large")

    with col_loc:
        render_section_header(
            "GEORREFERENCIAMENTO",
            "1. Localização da Ocorrência",
            "Pesquise a rua para ver opções em Porto Alegre, use o GPS do navegador ou clique no mapa.",
        )
        if st.session_state.get("exif_detected"):
            st.success("Localização extraída automaticamente dos metadados GPS da foto.")

        col_in, col_btn = st.columns([3.2, 1.1], vertical_alignment="bottom")
        search_query = col_in.text_input(
            "Pesquisar rua, bairro ou ponto de referência",
            key="address_search_input",
            placeholder="Ex.: Av. Borges de Medeiros, Parque Farroupilha...",
        )
        search_clicked = col_btn.button("Buscar", use_container_width=True)

        cleaned_query = search_query.strip()
        if search_clicked and not cleaned_query:
            st.session_state["location_feedback"] = (
                "warning",
                "Digite o nome da rua, bairro ou ponto de referência antes de buscar.",
            )
        elif not cleaned_query and st.session_state["last_search_query"]:
            st.session_state["last_search_query"] = ""
            st.session_state["search_suggestions"] = []
            st.session_state["last_picked_suggestion"] = None
            st.session_state.pop("address_suggestion_select", None)
        elif cleaned_query and (
            search_clicked or cleaned_query != st.session_state["last_search_query"]
        ):
            results = cached_search_addresses(cleaned_query)
            st.session_state["last_search_query"] = cleaned_query
            st.session_state["search_suggestions"] = results
            st.session_state["last_picked_suggestion"] = None
            st.session_state.pop("address_suggestion_select", None)
            if results:
                st.session_state["location_feedback"] = (
                    "info",
                    f"{len(results)} opção(ões) encontrada(s). Selecione a rua na lista abaixo.",
                )
            else:
                st.session_state["location_feedback"] = (
                    "warning",
                    f"Nenhuma rua ou local encontrado para '{cleaned_query}'. Tente incluir o bairro ou clique no mapa.",
                )

        suggestions = st.session_state.get("search_suggestions") or []
        if suggestions:
            option_labels = ["— Selecione a rua / local na lista —"] + [
                item["short_address"] for item in suggestions
            ]
            picked_idx = st.selectbox(
                f"Ruas e locais encontrados ({len(suggestions)})",
                options=list(range(len(option_labels))),
                format_func=lambda i: option_labels[i],
                key="address_suggestion_select",
            )
            if picked_idx > 0 and picked_idx != st.session_state.get("last_picked_suggestion"):
                chosen = suggestions[picked_idx - 1]
                st.session_state["picker_lat"] = chosen["latitude"]
                st.session_state["picker_lon"] = chosen["longitude"]
                st.session_state["selected_address_label"] = chosen["short_address"]
                st.session_state["exif_detected"] = False
                st.session_state["last_picked_suggestion"] = picked_idx
                st.session_state["location_feedback"] = (
                    "success",
                    f"Local selecionado no mapa: {chosen['short_address']}",
                )
                st.rerun()

        geo_component = get_browser_geolocation_component()
        geo_result = geo_component(
            key="browser_geo_btn",
            on_location_change=lambda: None,
        )
        geo_payload = geo_result.get("location") if geo_result else None
        if isinstance(geo_payload, dict) and geo_payload.get("ts") != st.session_state.get(
            "last_browser_geo_ts"
        ):
            st.session_state["last_browser_geo_ts"] = geo_payload.get("ts")
            if "error" in geo_payload:
                st.session_state["location_feedback"] = (
                    "warning",
                    str(geo_payload["error"]),
                )
            else:
                try:
                    gps_lat = round(float(geo_payload["lat"]), 6)
                    gps_lon = round(float(geo_payload["lon"]), 6)
                    gps_acc = int(geo_payload.get("accuracy") or 0)
                except (KeyError, TypeError, ValueError):
                    gps_lat = None
                    gps_lon = None
                    gps_acc = 0

                if gps_lat is not None and gps_lon is not None and validate_coordinates(
                    gps_lat, gps_lon
                ):
                    st.session_state["picker_lat"] = gps_lat
                    st.session_state["picker_lon"] = gps_lon
                    st.session_state["exif_detected"] = False
                    st.session_state["search_suggestions"] = []
                    st.session_state["last_picked_suggestion"] = None
                    st.session_state.pop("address_suggestion_select", None)
                    resolved_addr = reverse_geocode(gps_lat, gps_lon) or "Localização atual (GPS)"
                    st.session_state["selected_address_label"] = resolved_addr
                    acc_txt = f" (±{gps_acc} m)" if gps_acc > 0 else ""
                    st.session_state["location_feedback"] = (
                        "success",
                        f"Localização GPS do navegador obtida{acc_txt}: {resolved_addr}",
                    )
                    st.rerun()

        feedback = st.session_state.get("location_feedback")
        if feedback:
            level, msg = feedback
            if level == "success":
                st.success(msg)
            elif level == "info":
                st.info(msg)
            else:
                st.warning(msg)

        lat_val = float(st.session_state["picker_lat"])
        lon_val = float(st.session_state["picker_lon"])
        picker_map = build_location_picker_map(lat_val, lon_val)
        picker_state = st_folium(
            picker_map,
            height=300,
            width=None,
            key="location_picker_map",
            returned_objects=["last_clicked"],
        )
        if picker_state and picker_state.get("last_clicked"):
            clicked = picker_state["last_clicked"]
            new_lat = round(float(clicked["lat"]), 6)
            new_lon = round(float(clicked["lng"]), 6)
            if abs(new_lat - lat_val) > 1e-6 or abs(new_lon - lon_val) > 1e-6:
                st.session_state["picker_lat"] = new_lat
                st.session_state["picker_lon"] = new_lon
                st.session_state["exif_detected"] = False
                clicked_addr = reverse_geocode(new_lat, new_lon)
                if clicked_addr:
                    st.session_state["selected_address_label"] = clicked_addr
                    st.session_state["location_feedback"] = (
                        "success",
                        f"Ponto ajustado no mapa: {clicked_addr}",
                    )
                else:
                    st.session_state["location_feedback"] = (
                        "info",
                        "Ponto ajustado diretamente no mapa.",
                    )
                st.rerun()

        address_note = st.session_state.get("selected_address_label") or cleaned_query
        st.caption(
            f"Local marcado no mapa: {address_note or 'Porto Alegre, RS'} (clique no mapa para ajustar)"
        )

    with col_preview:
        render_section_header(
            "INFERÊNCIA & AUDITORIA",
            "2. Detecção YOLO + Monitoramento MACVI",
            "Executa detecção de objetos, métricas de nitidez/brilho, validação TTA e pontuação de confiabilidade.",
        )
        if uploaded_bytes is None:
            st.info("Envie ou capture uma fotografia na seção acima para iniciar o pipeline de inferência.")
            return

        image_bgr = decode_uploaded_image(uploaded_bytes)
        if image_bgr is None:
            st.error("Não foi possível decodificar o arquivo de imagem enviado.")
            return

        if st.button("Executar análise de acessibilidade", type="primary", use_container_width=True):
            with st.spinner("Executando inferência e auditoria MACVI..."):
                detector = get_detector(mode, CUSTOM_MODEL_PATH.exists())
                outcome = detector.detect(
                    image_bgr,
                    conf_threshold=macvi_cfg.min_detection_conf,
                    run_tta_flip=macvi_cfg.enable_tta_consistency,
                )
                image_metrics = evaluate_image_quality(image_bgr)
                monitor = MacviMonitor(macvi_cfg)
                macvi_report = monitor.evaluate(
                    detections=outcome.detections,
                    image_shape=image_bgr.shape[:2],
                    image_metrics=image_metrics,
                    flipped_detections=outcome.flipped_detections,
                )
                annotated_bgr = annotate_image(image_bgr, outcome.detections)
                gemini_report_dict: dict[str, Any] | None = None
                gemini_error_msg: str | None = None
                gemini_meta: dict[str, Any] | None = None

                if gemini_cfg["auto_run"]:
                    if not gemini_cfg["key_status"]["configured"]:
                        gemini_error_msg = gemini_cfg["key_status"]["message"]
                    else:
                        t0 = time.perf_counter()
                        with st.spinner("Consultando segunda opinião multimodal no Google Gemini..."):
                            try:
                                g_res = analyze_sidewalk_with_gemini(
                                    image_bgr=image_bgr,
                                    detections=outcome.detections,
                                    macvi_report=macvi_report,
                                    address_note=address_note,
                                    latitude=st.session_state["picker_lat"],
                                    longitude=st.session_state["picker_lon"],
                                    api_key=gemini_cfg["api_key"] or None,
                                    model=gemini_cfg["model"],
                                    timeout_seconds=DEFAULT_GEMINI_TIMEOUT_SECONDS,
                                )
                                gemini_report_dict = g_res.model_dump()
                                gemini_meta = {
                                    "model": gemini_cfg["model"],
                                    "elapsed": time.perf_counter() - t0,
                                }
                            except Exception as exc:
                                gemini_error_msg = format_gemini_error(exc)

                st.session_state["last_analysis"] = {
                    "original_bgr": image_bgr,
                    "annotated_bgr": annotated_bgr,
                    "outcome": outcome,
                    "macvi_report": macvi_report,
                    "gemini_report": gemini_report_dict,
                    "gemini_error": gemini_error_msg,
                    "gemini_meta": gemini_meta,
                    "saved_id": None,
                }

        analysis = st.session_state.get("last_analysis")
        if not analysis:
            st.image(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                caption="Pré-visualização da imagem carregada",
                use_container_width=True,
            )
            return

        outcome = analysis["outcome"]
        macvi_report = analysis["macvi_report"]
        annotated_rgb = cv2.cvtColor(analysis["annotated_bgr"], cv2.COLOR_BGR2RGB)

        st.caption(outcome.mode_notice)
        st.image(
            annotated_rgb,
            caption=f"Saída anotada ({len(outcome.detections)} detecção(ões))",
            use_container_width=True,
        )

        # Métricas MACVI
        short_macvi_status = {
            "aprovado_auto": "Confiável",
            "revisao_humana": "Revisão MACVI",
            "sem_ocorrencias": "Sem Alertas",
        }.get(macvi_report.status, MACVI_STATUS_LABELS.get(macvi_report.status, macvi_report.status))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detecções", len(outcome.detections))
        m2.metric("Score MACVI", f"{macvi_report.trust_score:.0%}")
        m3.metric("Nitidez", f"{macvi_report.image_metrics.get('sharpness', 0):.0f}")
        m4.metric("Status", short_macvi_status)

        st.markdown(f"**Diagnóstico MACVI:** {macvi_report.summary}")
        render_macvi_alerts([a.to_dict() for a in macvi_report.alerts])

        if outcome.detections:
            det_rows = []
            for idx, det in enumerate(outcome.detections, start=1):
                spec = CATEGORIES.get(det.category)
                det_rows.append(
                    {
                        "#": idx,
                        "Categoria": spec.label if spec else det.category,
                        "Confiança": f"{det.confidence:.1%}",
                        "Sinalizado MACVI": "Sim" if det.is_uncertain else "Não",
                        "Origem": det.source_label or outcome.active_mode,
                    }
                )
            st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

        st.divider()
        render_section_header(
            "AUDITORIA MULTIMODAL",
            "Segunda Opinião & Protocolo 156 (Google Gemini)",
        )
        key_status = gemini_cfg["key_status"]

        if not key_status["configured"]:
            st.warning(
                "Sem GEMINI_API_KEY configurada — nenhuma requisição será enviada ao Google Gemini. "
                "Informe sua chave do Google AI Studio na barra lateral para habilitar o laudo técnico."
            )
        else:
            if key_status["format_warning"]:
                st.warning(key_status["format_warning"])

            btn_label = (
                "Gerar laudo técnico e Protocolo 156 com Gemini"
                if analysis.get("gemini_report") is None
                else "Atualizar laudo técnico com Gemini"
            )
            if st.button(btn_label, key="btn_run_gemini", use_container_width=True):
                t0 = time.perf_counter()
                timeout_s = DEFAULT_GEMINI_TIMEOUT_SECONDS
                with st.status(
                    f"Enviando requisição multimodal para {gemini_cfg['model']}...",
                    expanded=True,
                ) as status_box:
                    st.write("1. Verificando GEMINI_API_KEY e preparando imagem + contexto MACVI...")
                    timer_placeholder = st.empty()
                    progress_bar = st.progress(0.0)
                    try:
                        with ThreadPoolExecutor(max_workers=1) as executor:
                            future = executor.submit(
                                analyze_sidewalk_with_gemini,
                                image_bgr=analysis["original_bgr"],
                                detections=outcome.detections,
                                macvi_report=macvi_report,
                                address_note=address_note,
                                latitude=st.session_state["picker_lat"],
                                longitude=st.session_state["picker_lon"],
                                api_key=gemini_cfg["api_key"] or None,
                                model=gemini_cfg["model"],
                                timeout_seconds=timeout_s,
                            )
                            while not future.done():
                                elapsed_now = time.perf_counter() - t0
                                timer_placeholder.markdown(
                                    f"<div class='mono' style='font-size:0.86rem;color:#38BDF8;'>"
                                    f"Tempo decorrido: <strong>{elapsed_now:04.1f}s</strong> / {timeout_s:.0f}s "
                                    f"— aguardando resposta de {html.escape(gemini_cfg['model'])}..."
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                                progress_bar.progress(min(elapsed_now / timeout_s, 0.99))
                                time.sleep(0.15)
                            g_res = future.result()

                        elapsed = time.perf_counter() - t0
                        progress_bar.progress(1.0)
                        timer_placeholder.markdown(
                            f"<div class='mono' style='font-size:0.86rem;color:#34D399;'>"
                            f"Tempo total da requisição: <strong>{elapsed:.2f}s</strong>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        analysis["gemini_report"] = g_res.model_dump()
                        analysis["gemini_error"] = None
                        analysis["gemini_meta"] = {
                            "model": gemini_cfg["model"],
                            "elapsed": elapsed,
                        }
                        status_box.update(
                            label=f"Laudo técnico gerado com sucesso em {elapsed:.2f}s ({gemini_cfg['model']}).",
                            state="complete",
                            expanded=False,
                        )
                    except Exception as exc:
                        elapsed = time.perf_counter() - t0
                        progress_bar.empty()
                        timer_placeholder.markdown(
                            f"<div class='mono' style='font-size:0.86rem;color:#FB7185;'>"
                            f"Requisição encerrada com erro após <strong>{elapsed:.2f}s</strong>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        err_msg = format_gemini_error(exc)
                        analysis["gemini_error"] = f"{err_msg} (tempo decorrido: {elapsed:.2f}s)"
                        analysis["gemini_meta"] = None
                        status_box.update(
                            label=f"Falha na requisição ao Google Gemini após {elapsed:.2f}s.",
                            state="error",
                            expanded=False,
                        )

        if analysis.get("gemini_error"):
            st.error(analysis["gemini_error"])
        elif analysis.get("gemini_report"):
            meta = analysis.get("gemini_meta") or {}
            if meta:
                st.success(
                    f"Requisição ao Google Gemini concluída com sucesso "
                    f"(modelo: {meta.get('model', gemini_cfg['model'])} | tempo: {meta.get('elapsed', 0.0):.1f}s)."
                )
            render_gemini_report_card(analysis["gemini_report"])
        elif key_status["configured"]:
            st.info(
                f"{key_status['message']} Clique no botão acima para enviar a requisição "
                "e gerar o laudo técnico + Protocolo 156."
            )

        # Persistência no SQLite
        st.write("")
        if analysis["saved_id"] is None:
            if st.button("Registrar ocorrência no mapa e banco SQLite", type="primary", use_container_width=True):
                orig_file, ann_file = save_image_pair(
                    analysis["original_bgr"],
                    analysis["annotated_bgr"],
                )
                occ_id = db.save_occurrence(
                    image_filename=orig_file,
                    annotated_filename=ann_file,
                    latitude=st.session_state["picker_lat"],
                    longitude=st.session_state["picker_lon"],
                    address_note=address_note,
                    model_mode=outcome.active_mode,
                    macvi_status=macvi_report.status,
                    macvi_trust_score=macvi_report.trust_score,
                    macvi_alerts=[a.to_dict() for a in macvi_report.alerts],
                    image_metrics=macvi_report.image_metrics,
                    detections=[d.to_dict() for d in outcome.detections],
                    gemini_report=analysis.get("gemini_report"),
                )
                analysis["saved_id"] = occ_id
                if macvi_report.needs_human_review:
                    st.warning(
                        f"Ocorrência #{occ_id} persistida e encaminhada para a Fila MACVI (Revisão Humana)."
                    )
                else:
                    st.success(f"Ocorrência #{occ_id} registrada com sucesso no mapa urbano.")
        else:
            st.success(f"Ocorrência já persistida no SQLite sob o ID #{analysis['saved_id']}.")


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


def tab_macvi_review_queue(db: OccurrenceDatabase) -> None:
    render_section_header(
        "HUMAN-IN-THE-LOOP // MACVI",
        "Fila de Revisão Humana de Casos Incertos",
        "Predições em zona de incerteza, conflitos inter-classe por IoU, imagens degradadas ou instabilidade sob TTA.",
    )

    pending = db.list_occurrences(only_pending_review=True)
    if not pending:
        st.success("Fila de revisão limpa. Nenhuma ocorrência pendente no momento.")
        return

    st.info(f"{len(pending)} ocorrência(s) aguardando auditoria humana.")

    for occ in pending:
        occ_id = occ["id"]
        header = (
            f"Ocorrência #{occ_id}  |  Score MACVI: {occ['macvi_trust_score']:.0%}  |  "
            f"{occ['address_note'] or 'Sem endereço informado'}"
        )
        with st.expander(header, expanded=True):
            c_img, c_info = st.columns([1.0, 1.35], gap="large")

            with c_img:
                ann_file = occ.get("annotated_filename")
                img_path = (UPLOADS_DIR / ann_file) if ann_file else None
                if img_path and img_path.exists():
                    img_bgr = cv2.imread(str(img_path))
                    if img_bgr is not None:
                        st.image(
                            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                            caption=f"Imagem anotada (ID #{occ_id})",
                            use_container_width=True,
                        )
                else:
                    st.info("Registro demonstrativo sem arquivo de imagem anexado.")

                metrics = occ.get("image_metrics") or {}
                if metrics:
                    st.caption(
                        f"Métricas da imagem — Nitidez: {metrics.get('sharpness', 0):.1f} | "
                        f"Brilho: {metrics.get('brightness', 0):.1f} | "
                        f"Contraste: {metrics.get('contrast', 0):.1f}"
                    )

            with c_info:
                st.markdown("**Alertas registrados pela MACVI:**")
                render_macvi_alerts(occ.get("macvi_alerts", []))

                g_occ = occ.get("gemini_report")
                if g_occ:
                    st.info(
                        f"**Segunda opinião Gemini (Risco: {str(g_occ.get('nivel_risco', '')).upper()}):** "
                        f"{g_occ.get('validacao_macvi', '')}"
                    )

                st.markdown("**Detecções para conferência / correção:**")
                corrections: dict[int, str] = {}
                option_keys = CATEGORY_KEYS + ["nenhum"]
                option_labels = {k: CATEGORIES[k].label for k in CATEGORY_KEYS}
                option_labels["nenhum"] = "Remover (falso positivo)"

                for idx, det in enumerate(occ.get("detections", []), start=1):
                    det_id = det["id"]
                    default_cat = det.get("corrected_category") or det["category"]
                    default_idx = option_keys.index(default_cat) if default_cat in option_keys else 0
                    orig_label = (
                        CATEGORIES[det["category"]].label
                        if det["category"] in CATEGORIES
                        else det["category"]
                    )
                    chosen = st.selectbox(
                        f"Detecção #{idx} (original: {orig_label}, conf={det['confidence']:.0%})",
                        options=option_keys,
                        index=default_idx,
                        format_func=lambda k: option_labels[k],
                        key=f"rev_det_{occ_id}_{det_id}",
                    )
                    corrections[det_id] = chosen

                reviewer_notes = st.text_input(
                    "Observação técnica do avaliador",
                    placeholder="Ex.: Confirmado desnível de ~4 cm na placa de concreto.",
                    key=f"rev_note_{occ_id}",
                )

                b1, b2, b3 = st.columns(3)
                if b1.button("Aprovar como está", key=f"btn_ok_{occ_id}", type="primary", use_container_width=True):
                    db.submit_human_review(occ_id, decision="aprovado", reviewer_notes=reviewer_notes)
                    st.success(f"Ocorrência #{occ_id} aprovada.")
                    st.rerun()

                if b2.button("Salvar correções", key=f"btn_fix_{occ_id}", use_container_width=True):
                    db.submit_human_review(
                        occ_id,
                        decision="corrigido",
                        reviewer_notes=reviewer_notes,
                        category_corrections=corrections,
                    )
                    st.success(f"Correções da ocorrência #{occ_id} registradas.")
                    st.rerun()

                if b3.button("Rejeitar (Falso Positivo)", key=f"btn_rej_{occ_id}", use_container_width=True):
                    db.submit_human_review(occ_id, decision="rejeitado", reviewer_notes=reviewer_notes)
                    st.warning(f"Ocorrência #{occ_id} marcada como falso positivo.")
                    st.rerun()


def tab_dashboard(db: OccurrenceDatabase) -> None:
    render_section_header(
        "TELEMETRIA & EXPORTAÇÃO",
        "Painel de Monitoramento e Dados",
        "Indicadores consolidados do banco SQLite, distribuição por categoria e exportação para SIG / QGIS.",
    )

    stats = db.get_summary_metrics()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total", stats["total_occurrences"])
    c2.metric("Auto-aprovadas", stats["auto_approved"])
    c3.metric("Fila MACVI", stats["pending_review"])
    c4.metric("Revisadas", stats["reviewed_count"])
    c5.metric("Score Médio", f"{stats['avg_trust_score']:.0%}")

    st.write("")
    col_chart, col_actions = st.columns([1.45, 1.0], gap="large")

    with col_chart:
        with st.container(border=True):
            st.markdown("##### Distribuição de ocorrências válidas por categoria")
            cat_counts = {
                CATEGORIES[k].label: stats["by_category"].get(k, 0) for k in CATEGORY_KEYS
            }
            chart_df = pd.DataFrame(
                {"Categoria": list(cat_counts.keys()), "Quantidade": list(cat_counts.values())}
            ).set_index("Categoria")
            st.bar_chart(chart_df, color="#38BDF8")

    with col_actions:
        with st.container(border=True):
            st.markdown("##### Exportação de Dados (CSV & GeoJSON)")
            all_occ = db.list_occurrences(limit=2000)

            if all_occ:
                flat_rows = []
                for occ in all_occ:
                    cats = [
                        d.get("corrected_category") or d.get("category")
                        for d in occ["detections"]
                        if (d.get("corrected_category") or d.get("category")) != "nenhum"
                    ]
                    flat_rows.append(
                        {
                            "id": occ["id"],
                            "created_at": occ["created_at"],
                            "latitude": occ["latitude"],
                            "longitude": occ["longitude"],
                            "address_note": occ["address_note"],
                            "categories": ";".join(cats),
                            "detection_count": len(cats),
                            "model_mode": occ["model_mode"],
                            "macvi_status": occ["macvi_status"],
                            "macvi_trust_score": occ["macvi_trust_score"],
                            "review_status": occ["review_status"],
                            "reviewer_notes": occ["reviewer_notes"],
                        }
                    )
                csv_bytes = pd.DataFrame(flat_rows).to_csv(index=False).encode("utf-8")
                geojson_bytes = json.dumps(
                    occurrences_to_geojson(all_occ),
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8")

                st.download_button(
                    "Exportar CSV (.csv)",
                    data=csv_bytes,
                    file_name="ocorrencias_calcadas.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                st.download_button(
                    "Exportar GeoJSON (.geojson / QGIS)",
                    data=geojson_bytes,
                    file_name="ocorrencias_calcadas.geojson",
                    mime="application/geo+json",
                    use_container_width=True,
                )
            else:
                st.caption("Registre ou importe ocorrências para habilitar a exportação.")

            st.divider()
            st.markdown("##### Carga de Demonstração")
            st.caption("Insere 4 registros georreferenciados em Porto Alegre (RS) para testes do mapa e da fila MACVI.")
            if st.button("Carregar 4 exemplos em Porto Alegre", use_container_width=True):
                count = db.seed_demo_occurrences()
                st.success(f"{count} ocorrências demonstrativas inseridas no SQLite.")
                st.rerun()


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
