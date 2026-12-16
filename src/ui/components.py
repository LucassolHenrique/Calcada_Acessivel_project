"""Componentes visuais compartilhados, recursos em cache e helpers de imagem."""

from __future__ import annotations

import html
import uuid
from typing import Any

import cv2
import numpy as np
import streamlit as st

from src.config import BASE_DIR, CATEGORIES, CUSTOM_MODEL_PATH, UPLOADS_DIR
from src.database import OccurrenceDatabase
from src.detector import SidewalkDetector

STYLES_PATH = BASE_DIR / "assets" / "styles.css"


def inject_custom_css() -> None:
    """Injeta estilo técnico (dark slate + cyan accent) carregado de assets/styles.css."""
    css = STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)


@st.cache_resource
def get_database() -> OccurrenceDatabase:
    return OccurrenceDatabase()


@st.cache_resource
def get_detector(mode: str, custom_model_exists: bool) -> SidewalkDetector:
    # `custom_model_exists` entra na chave de cache para recarregar caso `models/best.pt` seja adicionado
    _ = custom_model_exists
    return SidewalkDetector(mode=mode, custom_model_path=CUSTOM_MODEL_PATH)


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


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
    engine_label = (
        "YOLO CUSTOM (best.pt)"
        if has_custom_model and selected_mode in ("auto", "custom_yolo")
        else f"MOTOR: {selected_mode.upper()}"
    )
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
